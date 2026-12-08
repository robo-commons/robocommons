"""Helpers for classifying runtime probe results: settle and instability
diagnostics, asset-registry lookups, workspace and goal summaries."""
from __future__ import annotations

from contextlib import suppress
import logging
import re
from typing import TYPE_CHECKING, Any, Dict, Optional

if TYPE_CHECKING:
    from robocommons.validation.geometric_audit import GeometricAuditResult

logger = logging.getLogger("robocommons.validation.pipeline")  # same logger as pipeline.py


def _robot_pose_error(probe, schema):
    """An error if the declared robot_config/robot_pose differs from the measured mount, else ""."""
    metadata = (schema or {}).get("metadata") or {}
    config = metadata.get("robot_config")
    if config is not None:
        import numpy as np
        from robocommons.core.framework import active_framework, validate_domain_options
        try:
            validate_domain_options({"robot_config": config})
            requested = active_framework().validate_robot_config(config)
            exported = probe.get("episode_export") or {}
            if exported.get("robot_base_size_measured") is not True:
                return "Fixed robot_config requires a verified measured native mount"
            observed = exported.get("robot_base_size")
            if (observed is None or np.shape(observed) != (3,)
                    or not np.allclose(observed, requested["base_size"], atol=1e-6, rtol=0)):
                return f"Fixed robot_config differs from measured native mount: {requested}, observed {observed}"
        except (TypeError, ValueError, AttributeError) as exc:
            return f"Fixed robot_config could not be verified: {exc}"
    declared = metadata.get("robot_pose")
    if declared is None:
        return ""
    import math
    import numpy as np
    from robocommons.domains.manifest.schema import RobotPoseSpec

    try:
        mount = RobotPoseSpec.model_validate(declared)
        robot = probe.get("robot") or {}
        if robot.get("applicable") is False or robot.get("unverified_base"):
            return "Declared robot_pose requires a measured native robot"
        observed = np.asarray(robot.get("mount_pose"), dtype=float)
        if observed.shape != (7,) or not np.all(np.isfinite(observed)):
            return "Declared robot_pose requires a measured native mount position and quaternion"
        half_yaw = math.radians(mount.yaw_deg) / 2
        expected = np.array([math.cos(half_yaw), 0., 0., math.sin(half_yaw)])
        quat = observed[3:]
        position_matches = np.allclose(observed[:3], mount.position, atol=1e-5, rtol=0)
        rotation_matches = min(np.linalg.norm(quat - expected), np.linalg.norm(quat + expected)) <= 1e-5
        if not position_matches or not rotation_matches:
            return f"Fixed robot_pose differs from native measurement: declared {mount.model_dump()}, observed {observed.tolist()}"
    except (TypeError, ValueError, AttributeError) as exc:
        return f"Fixed robot_pose could not be verified: {exc}"
    return ""


# The active framework's settle-exception name (default: RoboEval's).
def _settle_marker() -> str:
    with suppress(Exception):
        from robocommons.core.framework import active_framework
        fn = getattr(active_framework(), "settle_exception_name", None)
        if callable(fn):
            name = fn()
            if name:
                return str(name)
    return "SettleNonConvergent"

def _is_settle_non_convergence(probe: Dict[str, Any]) -> bool:
    """True if the probe's reset failed because settling did not converge.

    Uses prop_diagnostics if present, else looks for the settle exception name
    in the error text (only repr(exc) crosses the sandbox boundary).
    """
    if probe.get("prop_diagnostics"):
        return True
    # A child that crashed before its payload has its traceback only in stderr.
    blob = (f"{probe.get('error') or ''}\n{probe.get('trace') or ''}\n"
            f"{probe.get('stderr') or ''}")
    return _settle_marker() in blob

def _build_settle_directive(probe: Dict[str, Any]) -> str:
    """A fix directive naming the prop that did not settle.

    Uses the optional ``prop_diagnostics`` when present, else the exception
    text (which already names the worst prop). Never empty.
    """
    diags = probe.get("prop_diagnostics") or ()
    if diags:
        # The worst prop has the highest qvel_norm.
        try:
            worst = max(diags, key=lambda d: d.get("qvel_norm", 0.0))
        except (TypeError, ValueError):
            worst = None
        lines = []
        if worst:
            name = worst.get("name", "?")
            qv = worst.get("qvel_norm", 0.0)
            pos = worst.get("pos")
            z = pos[2] if isinstance(pos, (list, tuple)) and len(pos) >= 3 else "?"
            lines.append(
                f"prop {name!r} never settled (qvel_norm={qv:.4g} at z={z}); "
                f"check its placement/resting height — it is likely spawned "
                f"intersecting another body or floating above its support "
                f"surface, so physics keeps it in motion."
            )
        unstable = [
            f"{d.get('name','?')}(qvel={d.get('qvel_norm',0.0):.3g}, pos={d.get('pos')})"
            for d in diags if not d.get("settling", True)
        ]
        if unstable:
            lines.append("All non-settling props: " + ", ".join(unstable))
        fq = probe.get("final_qvel")
        if fq:
            lines.append(f"final_qvel={fq}")
        if lines:
            return "\n".join(lines)
    # Fallback: the exception text already names the worst prop and its qvel/pos.
    raw = probe.get("error") or probe.get("trace") or "settle non-convergence"
    if str(raw).startswith("PlacementSamplingError"):
        return (
            f"Placement sampling failed during env.reset(): {raw}. The "
            f"framework's sampler found no collision-free pose for every "
            f"object in its region. Give the objects more room (larger or "
            f"separate regions, fewer or smaller objects in one region)."
        )
    return (
        f"Physics settle did not converge during env.reset(): {raw}. "
        f"A prop never came to rest — it is likely placed intersecting "
        f"another body or floating above its support surface. Fix the "
        f"resting height / placement so it spawns stably on its support."
    )

# ── Physics-instability classification ───────────────────────────────────────
# A NaN/Inf in the MuJoCo solver (mjWARN_BADQACC) is a scene problem, not a code
# bug, but it surfaces as a generic error. These markers route it to a placement
# fix instead of a code fix.
_PHYSICS_INSTABILITY_MARKERS = (
    "mjwarn_badqacc",
    "badqacc",
    "nan, inf or huge value",
    "nan, inf",
    "physics state is invalid",
    "physicserror",
    "simulation is unstable",
)

def _is_physics_instability(probe: Dict[str, Any]) -> bool:
    """True if the probe failed on a MuJoCo NaN/Inf instability rather than a code error."""
    # A child that crashed before its payload has its traceback only in stderr.
    blob = (f"{probe.get('error') or ''}\n{probe.get('trace') or ''}\n"
            f"{probe.get('stderr') or ''}").lower()
    return any(m in blob for m in _PHYSICS_INSTABILITY_MARKERS)

def _build_physics_instability_directive(probe: Dict[str, Any]) -> str:
    """A fix directive for a numerically unstable scene: fix placement, not task logic."""
    raw = probe.get("error") or probe.get("trace") or "mjWARN_BADQACC"
    return (
        f"PHYSICS INSTABILITY (NOT a code bug): the MuJoCo solver produced a "
        f"NaN/Inf acceleration during env.reset()/settle — {raw}. "
        f"Do NOT rewrite _success() or task logic. The scene is physically "
        f"unstable: bodies are spawned interpenetrating, or a tall/articulated "
        f"asset is tipping when other objects settle against it. FIX THE SCENE "
        f"in _on_reset(): (1) increase spacing between objects (use a larger "
        f"`gap`), (2) do NOT place movable objects directly under/against an "
        f"articulated asset's moving parts, (3) place objects with settle=False "
        f"then call self.settle_environment() once at the end, (4) keep counts "
        f"modest so bodies have room to come to rest."
    )

def _registry_known_classes() -> frozenset:
    """All class names in the asset registry; empty on any error.

    Classes outside this set are scene-native fixtures that task code cannot
    construct or fetch.
    """
    try:
        from robocommons.assets import registry as ar_mod
        reg = ar_mod.get_registry()
        return frozenset((getattr(reg, "_assets", {}) or {}).keys())
    except Exception:
        return frozenset()

def _resolve_preset_provided_classes() -> frozenset:
    """Classes the preset spawns, which tasks must fetch rather than construct.

    An asset counts when its registry ``instantiation_pattern`` is a preset
    fetch (``self._preset.get_props(...)``). Empty on any error.
    """
    try:
        from robocommons.assets import registry as ar_mod
        reg = ar_mod.get_registry()
    except Exception:
        return frozenset()
    out: set = set()
    for name, info in (getattr(reg, "_assets", {}) or {}).items():
        try:
            pat = str(info.api.instantiation_pattern or "").lower()
        except Exception:
            pat = ""
        if "get_props" in pat or "_preset" in pat:
            out.add(name)
    return frozenset(out)

def _resolve_constructed_classes() -> frozenset:
    """Classes a task constructs (``Class(self._mojo)``) rather than fetches from the preset.

    Fetching one via ``self._preset.get_props(...)[0]`` raises IndexError,
    since the preset never spawns it. Read from the registry's
    ``instantiation_pattern``. Empty on any error.
    """
    try:
        from robocommons.assets import registry as ar_mod
        reg = ar_mod.get_registry()
    except Exception:
        return frozenset()
    out: set = set()
    for name, info in (getattr(reg, "_assets", {}) or {}).items():
        try:
            pat = str(info.api.instantiation_pattern or "").lower()
        except Exception:
            pat = ""
        if not pat:
            continue
        # A constructor call takes the mojo handle. "self._mojo" is RoboEval's
        # registry pattern; other frameworks' patterns simply do not match.
        if "get_props" not in pat and "_preset" not in pat and "self._mojo" in pat:
            out.add(name)
    return frozenset(out)

def _resolve_registered_prop_classes() -> dict:
    """{class_name: imported class} for every registered asset; {} on any error.

    The real class lets the unknown_prop_method guard check methods across the MRO.
    """
    try:
        from robocommons.assets import registry as ar_mod
        from robocommons.assets.resolve import resolve_prop_class
        reg = ar_mod.get_registry()
        out: dict = {}
        for name in (getattr(reg, "_assets", {}) or {}):
            try:
                cls, _mod = resolve_prop_class(name)
            except Exception:
                cls = None
            if cls is not None:
                out[name] = cls
        return out
    except Exception:
        return {}

def _resolve_registered_import_modules() -> dict:
    """{class_name: import_path} for every registered asset; {} on any error.

    Lets the import-mismatch guard flag a registered class imported from the
    wrong module.
    """
    try:
        from robocommons.assets import registry as ar_mod
        reg = ar_mod.get_registry()
    except Exception:
        return {}
    out: dict = {}
    for name, info in (getattr(reg, "_assets", {}) or {}).items():
        ip = getattr(info, "import_path", None)
        if ip:
            out[name] = str(ip)
    return out

# Default; the active descriptor adds its own via project_namespaces().
_PROJECT_NAMESPACES = ("robocommons",)

def _active_project_namespaces() -> tuple:
    """Project (non-third-party) top-level packages: the descriptor's plus robocommons."""
    with suppress(Exception):
        from robocommons.core.framework import active_framework
        fn = getattr(active_framework(), "project_namespaces", None)
        ns = fn() if callable(fn) else None
        if ns:
            return tuple(set(ns) | {"robocommons"})
    return _PROJECT_NAMESPACES

def _dependency_import_failure(probe: dict) -> Optional[str]:
    """The missing module when the probe failed on an environment dependency, else None.

    Counts a ``ModuleNotFoundError`` for a third-party package, or for a whole
    project package missing from the sandbox. A missing project submodule or
    ``cannot import name`` is a code error and returns None.
    """
    # A child that crashed before its payload has its traceback only in stderr.
    blob = (f"{probe.get('error') or ''}\n{probe.get('trace') or ''}\n"
            f"{probe.get('stderr') or ''}")
    if "ModuleNotFoundError" not in blob:
        return None
    m = re.search(r"No module named ['\"]([\w.]+)['\"]", blob)
    if not m:
        return None
    top = m.group(1).split(".")[0]
    if top in _active_project_namespaces():
        if m.group(1) == top:
            # The package itself is missing from the sandbox; no code fix can help.
            return m.group(1)
        return None  # a missing project submodule is a code error
    return m.group(1)

def _workspace_from_schema(schema) -> Optional[tuple]:
    """The schema's ``((x_lo, x_hi), (y_lo, y_hi))`` workspace, or None (unbounded).

    A missing axis becomes ``(-1e9, 1e9)``.
    """
    with suppress(Exception):
        from robocommons.validation.geometric_audit import lookup_workspace_from_schema
        _xr, _yr = lookup_workspace_from_schema(schema or {})
        if _xr is not None or _yr is not None:
            return (tuple(_xr) if _xr is not None else (-1e9, 1e9),
                    tuple(_yr) if _yr is not None else (-1e9, 1e9))
    return None

def _goal_audit_summary(audit: "GeometricAuditResult", n_props: int) -> str:
    """One-line goal-scene summary: % of props in bounds, stable and collision-free.

    All 100% when there are no props.
    """
    if n_props <= 0:
        return "in_bounds=100% stable=100% collision_free=100% (n=0)"
    in_bounds = max(0, n_props - len(audit.workspace_violations))
    stable = max(0, n_props - len(audit.settled_violations))
    # Separation violations name PAIRS; count distinct props mentioned.
    collided = set()
    for v in audit.separation_violations:
        head = v.split(":", 1)[0]
        for token in head.replace("×", " ").split():
            collided.add(token.strip())
    collision_free = max(0, n_props - len(collided))
    pct = lambda k: int(round(100.0 * k / n_props))
    return (
        f"in_bounds={pct(in_bounds)}% stable={pct(stable)}% "
        f"collision_free={pct(collision_free)}% (n={n_props})"
    )

def _g3_should_hard_fail(task_plan_schema: Optional[Dict[str, Any]]) -> bool:
    """True when a failed ``run_g3_phase5_gate`` should fail phase 5 rather than only warn.

    That gate fails when the code uses spatial primitives but no goal hook
    fired. It is fatal only for a TaskPlan v2 schema whose
    goal_state.strategy is on_reset_stage or set_goal_state and that has at
    least one predicate with a spatial_class other than "none".
    """
    if not isinstance(task_plan_schema, dict):
        return False
    if task_plan_schema.get("schema_version") != "2":
        return False
    goal_state = task_plan_schema.get("goal_state") or {}
    strategy = goal_state.get("strategy") if isinstance(goal_state, dict) else None
    if strategy not in ("on_reset_stage", "set_goal_state"):
        return False
    preds = task_plan_schema.get("predicates") or []
    if not isinstance(preds, list):
        return False
    for p in preds:
        if not isinstance(p, dict):
            continue
        sc = p.get("spatial_class")
        if sc and str(sc).lower() != "none":
            return True
    return False
