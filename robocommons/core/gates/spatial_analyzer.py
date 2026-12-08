"""Static scans of authored task code, shared by the gates in
:mod:`robocommons.core.gates.structural_gates`.

:func:`analyze_code` decides whether the code depends on poses or joint
states and, if so, whether it can put the scene in its goal state. It looks
anywhere in the source for these calls:

  • contact:          ``.is_colliding(``, ``is_on(``
  • centroid math:    ``centroid(``, ``np.linalg.norm(``
  • pose reads:       ``.get_position(``, ``.get_quaternion(``
  • joint state:      ``.get_state()``

A goal mechanism is a ``_set_goal_state`` method, or a reset entrypoint
(``_on_reset`` or the active framework's) that takes a ``stage`` argument.
Spatial code without one cannot be put in its solved pose, so validation
never tests its success check against a solved scene.

The ``scan_*`` functions flag literal pose vectors passed to placement
setters: outside the workspace, with a hardcoded Z, or into a measured
cavity without ``place_inside``.
"""
from __future__ import annotations

import ast
from contextlib import suppress
import re
from dataclasses import dataclass, field
from typing import List, Optional, Sequence, Tuple


# ─── Detection patterns ─────────────────────────────────────────────────────


_SPATIAL_PRIMITIVES_RE = [
    ("collision_check",       re.compile(r"\.is_colliding\s*\(")),
    ("on_surface",            re.compile(r"\bis_on\s*\(")),
    ("centroid_math",         re.compile(r"\bcentroid\s*\(")),
    ("position_read",         re.compile(r"\.get_position\s*\(")),
    ("quaternion_read",       re.compile(r"\.get_quaternion\s*\(")),
    ("norm_distance",         re.compile(r"np\.linalg\.norm\s*\(")),
    ("articulated_state",     re.compile(r"\.get_state\s*\(\s*\)")),
]


def _has_class_method(tree: ast.AST, method_name: str) -> bool:
    """True if any function named ``method_name`` is defined anywhere in the tree."""
    for node in ast.walk(tree):
        if isinstance(node, ast.FunctionDef) and node.name == method_name:
            return True
    return False


def _reset_entrypoints() -> tuple:
    """Reset method names that count as a goal mechanism: ``_on_reset`` and the
    active framework's reset entrypoint."""
    names = {"_on_reset"}
    with suppress(Exception):
        from robocommons.core.framework import lifecycle_entrypoints
        n = (lifecycle_entrypoints() or {}).get("reset_entrypoint")
        if n:
            names.add(str(n))
    return tuple(names)


def _declared_reset_entrypoint() -> str:
    """The active framework's reset entrypoint name, or "".

    The remedy text names this one, since the authoring model follows it and
    other frameworks do not call ``_on_reset``.
    """
    try:
        from robocommons.core.framework import lifecycle_entrypoints
        return str((lifecycle_entrypoints() or {}).get("reset_entrypoint") or "")
    except Exception:
        return ""


def _on_reset_accepts_stage_kwarg(tree: ast.AST) -> bool:
    """True if any accepted reset entrypoint has a ``stage`` parameter."""
    _names = _reset_entrypoints()
    for node in ast.walk(tree):
        if isinstance(node, ast.FunctionDef) and node.name in _names:
            args = node.args
            all_arg_names = {a.arg for a in args.args}
            all_arg_names.update(a.arg for a in args.kwonlyargs)
            if "stage" in all_arg_names:
                return True
    return False


# ─── Analysis result ────────────────────────────────────────────────────────


@dataclass(frozen=True)
class SpatialAnalysis:
    """Result of :func:`analyze_code`.

    When :attr:`is_structurally_complete` is False, the gates fail with
    :meth:`remedy` as the fix-it text.
    """

    has_spatial_primitive: bool
    """At least one spatial primitive appears in the code."""

    spatial_primitives_found: List[str] = field(default_factory=list)
    """Labels of the matched primitives, e.g. ``"position_read"``."""

    has_set_goal_state_method: bool = False
    """A function named ``_set_goal_state`` is defined."""

    has_stage_aware_on_reset: bool = False
    """A reset entrypoint has a ``stage`` parameter, e.g.
    ``def _on_reset(self, stage="initial")``."""

    @property
    def has_goal_mechanism(self) -> bool:
        return self.has_set_goal_state_method or self.has_stage_aware_on_reset

    @property
    def is_structurally_complete(self) -> bool:
        """True if the code has no spatial primitive or has a goal mechanism."""
        return (not self.has_spatial_primitive) or self.has_goal_mechanism

    def remedy(self) -> str:
        """Fix-it text for the gates' error messages; "" when complete."""
        if self.is_structurally_complete:
            return ""
        reset = _declared_reset_entrypoint()
        named = f" (``{reset}``)" if reset else ""
        return (
            f"Code uses spatial primitives ({sorted(set(self.spatial_primitives_found))}) "
            f"but its reset entrypoint{named} accepts no ``stage`` kwarg and no "
            f"``_set_goal_state(self)`` exists. The system cannot demonstrate "
            f"the goal pose, so Phase 5 success_check passes vacuously "
            f"and FINAL snapshots are identical to initial. Add a "
            f"``stage`` kwarg to that reset entrypoint which, when set to "
            f"``'goal'``, places props in the solved layout."
        )


# ─── Public entry point ─────────────────────────────────────────────────────


def analyze_code(code: str) -> SpatialAnalysis:
    """Scan task source for spatial primitives and goal mechanisms.

    Code that does not parse reports no spatial dependency; the validator's
    compile phase reports the syntax error.
    """
    if not code:
        return SpatialAnalysis(has_spatial_primitive=False)

    # 1. Regex scan for spatial primitives.
    primitives_found: List[str] = []
    for label, pat in _SPATIAL_PRIMITIVES_RE:
        if pat.search(code):
            primitives_found.append(label)
    has_spatial = bool(primitives_found)

    # 2. AST scan for goal-mechanism methods.
    try:
        tree = ast.parse(code)
    except SyntaxError:
        # The validator's compile phase reports syntax errors.
        return SpatialAnalysis(
            has_spatial_primitive=False,
            spatial_primitives_found=primitives_found,
        )

    has_legacy = _has_class_method(tree, "_set_goal_state")
    has_stage_aware = _on_reset_accepts_stage_kwarg(tree)

    return SpatialAnalysis(
        has_spatial_primitive=has_spatial,
        spatial_primitives_found=primitives_found,
        has_set_goal_state_method=has_legacy,
        has_stage_aware_on_reset=has_stage_aware,
    )


# ─── Literal poses outside the workspace ────────────────────────────────────
#
# A literal pose outside the workspace x/y range is a code bug; catch it before
# physics runs. Only literal vectors are flagged: computed poses are left to the
# runtime audit.


# Setters whose first positional or pos=/position=/pose= argument is a world pose.
_PLACEMENT_SETTERS = ("set_pose", "place_at_pose", "set_position")


def _placement_setters() -> tuple:
    """The active framework's placement setters, else ``_PLACEMENT_SETTERS``."""
    from robocommons.core.framework import active_framework
    fn = getattr(active_framework(), "placement_setters", None)
    if callable(fn):
        with suppress(Exception):
            return tuple(fn())
    return _PLACEMENT_SETTERS


def _literal_number(node: ast.AST) -> Optional[float]:
    """The value of a numeric literal node (unary minus allowed), else None."""
    if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)) \
            and not isinstance(node.value, bool):
        return float(node.value)
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.USub):
        inner = _literal_number(node.operand)
        return -inner if inner is not None else None
    return None


def _literal_xy(node: ast.AST) -> Optional[Tuple[float, float]]:
    """(x, y) if ``node`` is a list/tuple starting with two numeric literals, else None."""
    if not isinstance(node, (ast.List, ast.Tuple)):
        return None
    if len(node.elts) < 2:
        return None
    x = _literal_number(node.elts[0])
    y = _literal_number(node.elts[1])
    if x is None or y is None:
        return None
    return (x, y)


@dataclass(frozen=True)
class WorkspaceViolation:
    """One off-workspace literal placement finding."""

    line: int
    setter: str
    x: float
    y: float
    message: str


def scan_workspace_placements(
    code: str,
    *,
    x_range: Optional[Sequence[float]] = None,
    y_range: Optional[Sequence[float]] = None,
) -> List[WorkspaceViolation]:
    """AST-scan ``code`` for literal placement poses outside the workspace.

    Args:
        code: authored task source.
        x_range, y_range: 2-element ``(min, max)`` workspace bounds in meters
            (typically ``manifest.workspace.x_range``). A missing range is
            unbounded; with neither, the scan returns [].

    Returns:
        A list of :class:`WorkspaceViolation`, empty when clean. Only literal
        vectors passed to placement setters are checked; computed poses
        are ignored.
    """
    if not code:
        return []
    if (x_range is None or len(x_range) != 2) and (y_range is None or len(y_range) != 2):
        return []
    try:
        tree = ast.parse(code)
    except SyntaxError:
        return []  # the validator's compile phase reports syntax errors

    xr = (float(x_range[0]), float(x_range[1])) if x_range is not None and len(x_range) == 2 else None
    yr = (float(y_range[0]), float(y_range[1])) if y_range is not None and len(y_range) == 2 else None

    violations: List[WorkspaceViolation] = []
    for node in ast.walk(tree):
        if not isinstance(node, ast.Call):
            continue
        func = node.func
        if not isinstance(func, ast.Attribute) or func.attr not in _placement_setters():
            continue
        # First positional arg, or a pos=/position=/pose= kwarg, is the world pose.
        pose_arg: Optional[ast.AST] = node.args[0] if node.args else None
        for kw in node.keywords:
            if kw.arg in ("pos", "position", "pose"):
                pose_arg = kw.value
                break
        if pose_arg is None:
            continue
        xy = _literal_xy(pose_arg)
        if xy is None:
            continue
        x, y = xy
        out_x = xr is not None and not (xr[0] <= x <= xr[1])
        out_y = yr is not None and not (yr[0] <= y <= yr[1])
        if not (out_x or out_y):
            continue
        x_txt = f"x[{xr[0]:.2f},{xr[1]:.2f}]" if xr is not None else "x[unbounded]"
        y_txt = f"y[{yr[0]:.2f},{yr[1]:.2f}]" if yr is not None else "y[unbounded]"
        violations.append(WorkspaceViolation(
            line=getattr(node, "lineno", 0),
            setter=func.attr,
            x=x, y=y,
            message=(
                f"{func.attr}(...) pose [{x:.3f},{y:.3f}] at L{getattr(node, 'lineno', 0)} "
                f"outside workspace {x_txt} {y_txt}. Place props using bbox/"
                f"half-extent-relative offsets from a workspace anchor, never "
                f"absolute literals outside the reachable bounds."
            ),
        ))
    return violations


# ─── Literal Z heights ──────────────────────────────────────────────────────
#
# The correct Z is measured (surface top + seat offset), so any literal Z
# passed to a placement setter is flagged. Computed Z expressions pass.


@dataclass(frozen=True)
class LiteralZViolation:
    """One hardcoded drop-Z placement finding."""

    line: int
    setter: str
    z: float
    message: str


def scan_literal_z_placements(code: str) -> List[LiteralZViolation]:
    """AST-scan ``code`` for a literal Z (third pose element) passed to a
    placement setter, i.e. a hardcoded drop height.

    Returns [] when there is none. A computed Z passes.

    Sees ``List``/``Tuple`` poses only, not
    ``np.array([x, y, 0.85])``. Hand-written reference tasks put a measured
    table height inside ``np.array`` as a literal, and this gate would block
    them. Add the ``np.array`` case once they stop doing that, or after adding
    an allowlist of measured constants.
    """
    if not code:
        return []
    try:
        tree = ast.parse(code)
    except SyntaxError:
        return []  # the validator's compile phase reports syntax errors
    out: List[LiteralZViolation] = []
    for node in ast.walk(tree):
        if not isinstance(node, ast.Call):
            continue
        func = node.func
        if not isinstance(func, ast.Attribute) or func.attr not in _placement_setters():
            continue
        pose_arg: Optional[ast.AST] = node.args[0] if node.args else None
        for kw in node.keywords:
            if kw.arg in ("pos", "position", "pose"):
                pose_arg = kw.value
                break
        if not isinstance(pose_arg, (ast.List, ast.Tuple)) or len(pose_arg.elts) < 3:
            continue
        z = _literal_number(pose_arg.elts[2])
        if z is None:
            continue
        ln = getattr(node, "lineno", 0)
        out.append(LiteralZViolation(
            line=ln,
            setter=func.attr,
            z=z,
            message=(
                f"{func.attr}(...) hardcodes Z={z:.3f} at L{ln}. Z must be SEATED "
                f"on the measured surface — call prop.place_on(surface) / "
                f"prop.place_inside(container) / prop.stack_on(below); if you must "
                f"use {func.attr}, compute Z = surface.get_affordance('top_surface')"
                f"[2] + prop._seat_offset_z(), never a literal."
            ),
        ))
    return out


# ─── Literal poses into a measured cavity ───────────────────────────────────
#
# Putting an item inside a measured cavity (microwave, drawer) must use
# ``item.place_inside(container)``; a hand-computed interior pose can miss the
# cavity. To limit false positives the gate runs only for containment tasks
# with a cavity asset, stays silent if ``place_inside`` appears anywhere, and
# flags only literal pose vectors.


@dataclass(frozen=True)
class ContainmentViolation:
    """One hand-computed container-relative placement finding."""

    line: int
    setter: str
    message: str


def scan_container_relative_placements(code: str) -> List[ContainmentViolation]:
    """AST-scan ``code`` for literal placement poses where a ``place_inside``
    call was expected.

    Call it only for a task that puts an item into an asset with a measured
    cavity (see :func:`run_g4_containment_gate`). Returns [] when
    ``place_inside`` appears anywhere in the code, or when every placement is
    computed.
    """
    if not code:
        return []
    try:
        tree = ast.parse(code)
    except SyntaxError:
        return []  # the validator's compile phase reports syntax errors
    # One place_inside call anywhere clears the whole file.
    for node in ast.walk(tree):
        if isinstance(node, ast.Call):
            fn = node.func
            if (isinstance(fn, ast.Attribute) and fn.attr == "place_inside") or (
                isinstance(fn, ast.Name) and fn.id == "place_inside"
            ):
                return []

    violations: List[ContainmentViolation] = []
    for node in ast.walk(tree):
        if not isinstance(node, ast.Call):
            continue
        func = node.func
        if not isinstance(func, ast.Attribute) or func.attr not in _placement_setters():
            continue
        pose_arg: Optional[ast.AST] = node.args[0] if node.args else None
        for kw in node.keywords:
            if kw.arg in ("pos", "position", "pose"):
                pose_arg = kw.value
                break
        if pose_arg is None:
            continue
        # Literal vectors only, as in scan_workspace_placements.
        if _literal_xy(pose_arg) is None:
            continue
        violations.append(ContainmentViolation(
            line=getattr(node, "lineno", 0),
            setter=func.attr,
            message=(
                f"{func.attr}(...) with a hand-computed literal pose at "
                f"L{getattr(node, 'lineno', 0)}: the container asset has a "
                f"MEASURED interior cavity. Use item.place_inside(<container>) "
                f"instead of a literal position so placement tracks the "
                f"asset's measured cavity + live pose; verify with "
                f"item.is_inside(<container>)."
            ),
        ))
    return violations


__all__ = [
    "SpatialAnalysis",
    "analyze_code",
    "WorkspaceViolation",
    "scan_workspace_placements",
    "ContainmentViolation",
    "scan_container_relative_placements",
]
