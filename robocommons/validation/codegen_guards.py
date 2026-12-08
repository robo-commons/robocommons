"""Static AST guards for mistakes generated task code keeps repeating.

Each guard reports a GuardFinding (rule, line, col, message, suggested_fix) so
the fixer can target the exact spot. A guard belongs here when the mistake
recurs across runs and is detectable without running the code. Each scan logs
one ``[codegen_guards]`` telemetry line with per-rule outcomes.

Public API:
  scan_for_anti_patterns(code, ...) -> list[GuardFinding]
  format_findings_for_fix_prompt(findings) -> str
  GuardFinding(rule, line, col, message, suggested_fix)

Sections, in order:

- Running the scan: ``GuardFinding``, ``scan_for_anti_patterns``, the
  fix-prompt formatter and ``GUARD_RULES``, the name of every rule.
- Wrong API calls: pose subscripts, numeric gaps, ``.dimensions``, and
  methods that do not exist.
- Building the scene: preset props fetched or constructed wrongly,
  wrong-module asset imports, abstract prop construction, silent broad excepts.
- Success checks that cannot be trusted: a consumed metric-recorder return,
  no truthy return, a declared predicate with no measured read.
- Imports the sandbox cannot resolve: generator-internal imports (also
  ``scan_generator_imports``) and unresolvable import roots.
- Guards that need no caller data: ``_VISITORS``, last because it names the
  guard classes above.
"""
from __future__ import annotations

import ast
from contextlib import suppress
import dataclasses
import sys
from typing import List


# ── Running the scan ─────────────────────────────────────────────────────────


@dataclasses.dataclass(frozen=True)
class GuardFinding:
    """One AST-detected anti-pattern in the candidate code."""

    rule: str
    line: int
    col: int
    message: str
    suggested_fix: str


from robocommons.core.session.telemetry import emit_raw as _emit


from robocommons.validation.success_traceability import _success_call_graph, success_entrypoint


def scan_for_anti_patterns(
    code: str, *, task_name: str = "", emit_telemetry: bool = True,
    preset_provided=frozenset(), registered_modules=None,
    constructed=frozenset(), resolved_classes=None,
    declared_kinds=frozenset(),
) -> List[GuardFinding]:
    """Run every AST guard against ``code`` and return all findings.

    Returns [] if ``code`` does not parse. Logs one telemetry line per scan.
    The data-driven guards run only when given their input: ``preset_provided``
    (classes the preset spawns), ``constructed`` (classes the task constructs),
    ``registered_modules`` ({class: canonical module}), ``resolved_classes``
    ({class name: runtime class}) and ``declared_kinds`` (plan predicate kinds).
    """
    try:
        tree = ast.parse(code)
    except SyntaxError:
        if emit_telemetry:
            _emit(
                f"[codegen_guards] task={task_name} status=skipped_unparseable findings=0"
            )
        return []

    findings: list[GuardFinding] = []
    per_rule_counts: dict = {}
    visitors = [v() for v in _VISITORS]
    # unresolvable_import_root: always on; registered_modules only adds accepted roots.
    visitors.append(_UnresolvableImportRootVisitor(registered_modules or ()))
    if preset_provided:
        visitors.append(_PresetPropReinstantiationVisitor(preset_provided))
    if constructed:
        visitors.append(_PresetFetchOfConstructedVisitor(constructed))
    if registered_modules:
        visitors.append(_RegisteredImportMismatchVisitor(registered_modules))
    if resolved_classes:
        visitors.append(_UnknownPropMethodVisitor(resolved_classes))
    if declared_kinds:
        visitors.append(_DeclaredPredicateUnmeasuredVisitor(declared_kinds))
    for v in visitors:
        v.visit(tree)
        for f in v.findings:
            findings.append(f)
            per_rule_counts[f.rule] = per_rule_counts.get(f.rule, 0) + 1

    if emit_telemetry:
        if findings:
            rule_summary = ",".join(
                f"{r}={c}" for r, c in sorted(per_rule_counts.items())
            )
            _emit(
                f"[codegen_guards] task={task_name} findings={len(findings)} "
                f"rules={rule_summary}"
            )
        else:
            _emit(
                f"[codegen_guards] task={task_name} findings=0 status=clean"
            )
    return findings


def format_findings_for_fix_prompt(findings: List[GuardFinding]) -> str:
    """Render findings as a ``<codegen_guard_findings>`` block for the fix prompt; '' if none."""
    if not findings:
        return ""
    lines = ["<codegen_guard_findings>"]
    for f in findings:
        lines.append(
            f"  - rule={f.rule} line={f.line} col={f.col}\n"
            f"    message: {f.message}\n"
            f"    suggested_fix: {f.suggested_fix}"
        )
    lines.append("</codegen_guard_findings>")
    return "\n".join(lines)


__all__ = [
    "GuardFinding",
    "scan_for_anti_patterns",
    "format_findings_for_fix_prompt",
]


# Every rule name.
GUARD_RULES = (
    "pose_subscript_tuple_assumption",
    "placement_gap_must_be_token_string",
    "dimensions_not_runtime_attribute",
    "hallucinated_api_method",
    "metric_recorder_return_consumed",
    "preset_fetch_of_constructed",
    "preset_prop_reinstantiation",
    "registered_asset_wrong_module_import",
    "bare_prop_construction",
    "success_no_truthy_return",
    "silent_broad_except",
    "unresolvable_import_root",
    "generator_runtime_import",
    "unknown_prop_method",
    "declared_predicate_unmeasured",
)


# ── Wrong API calls ──────────────────────────────────────────────────────────


# ---------------------------------------------------------------------------
# pose_subscript_tuple_assumption: get_pose()[N]. get_pose() returns a
# 7-vector [x,y,z,qw,qx,qy,qz], not a (pos, quat) tuple; the intent is almost
# always get_position().
# ---------------------------------------------------------------------------

_POSE_TUPLE_METHODS = {"get_pose"}


class _PoseSubscriptVisitor(ast.NodeVisitor):
    """Find ``<expr>.get_pose()[N]`` for any literal N."""

    def __init__(self) -> None:
        self.findings: list[GuardFinding] = []

    def visit_Subscript(self, node: ast.Subscript) -> None:
        call = node.value
        if isinstance(call, ast.Call):
            attr = call.func
            if isinstance(attr, ast.Attribute) and attr.attr in _POSE_TUPLE_METHODS:
                self.findings.append(
                    GuardFinding(
                        rule="pose_subscript_tuple_assumption",
                        line=node.lineno,
                        col=node.col_offset,
                        message=(
                            f"{attr.attr}() returns a 1-D ndarray of shape (7,) "
                            f"[x,y,z,qw,qx,qy,qz] — NOT a (pos, quat) tuple. "
                            f"Subscript [N] returns a scalar (x at N=0, qw at N=3), "
                            f"not a position vector."
                        ),
                        suggested_fix=(
                            "Use .get_position() (returns shape (3,) ndarray) for "
                            "the world position; or unpack the 7-vec explicitly: "
                            "p = obj.get_pose(); xyz = p[:3]; quat = p[3:]."
                        ),
                    )
                )
        self.generic_visit(node)


# ---------------------------------------------------------------------------
# placement_gap_must_be_token_string: a non-string `gap`. gap is a token such as
# 'touching' or 'safe', not a distance in metres.
# ---------------------------------------------------------------------------

# Verb names stay literal; only the token vocabulary comes from the framework.
_PLACEMENT_FUNCS_WITH_GAP = {"place_on", "stack_on", "place_beside", "drop_from"}


# Fallback gap tokens, in a fixed order so the remedy text is stable.
_GAP_TOKEN_FALLBACK = (
    "touching", "gripper_clearance", "one_footprint", "two_footprints", "safe",
)


def _gap_token_vocab() -> tuple:
    """The active framework's gap tokens; the fallback (in its order) if the set matches or lookup fails."""
    with suppress(Exception):
        from robocommons.core.framework import active_framework
        toks = active_framework().gap_tokens()
        if toks and set(toks) != set(_GAP_TOKEN_FALLBACK):
            return tuple(sorted(toks))
    return _GAP_TOKEN_FALLBACK


def _fw_name_raw() -> str:
    """The active framework's lowercase name for messages; 'roboeval' on failure."""
    try:
        from robocommons.core.framework import framework_name
        return framework_name()
    except Exception:
        return "roboeval"


class _GapTokenVisitor(ast.NodeVisitor):
    """Find placement primitive calls with non-string ``gap`` argument."""

    def __init__(self) -> None:
        self.findings: list[GuardFinding] = []

    def visit_Call(self, node: ast.Call) -> None:
        if isinstance(node.func, ast.Attribute) and node.func.attr in _PLACEMENT_FUNCS_WITH_GAP:
            for kw in node.keywords or []:
                if kw.arg != "gap":
                    continue
                if isinstance(kw.value, ast.Constant) and isinstance(kw.value.value, str):
                    continue
                self.findings.append(
                    GuardFinding(
                        rule="placement_gap_must_be_token_string",
                        line=node.lineno,
                        col=node.col_offset,
                        message=(
                            f"{node.func.attr}(gap=...) expects a TOKEN string, "
                            f"not a numeric or computed value."
                        ),
                        suggested_fix=(
                            "Pass one of: "
                            + " | ".join(f"'{t}'" for t in _gap_token_vocab())
                            + "."
                        ),
                    )
                )
        self.generic_visit(node)


# ---------------------------------------------------------------------------
# dimensions_not_runtime_attribute: <prop>.dimensions[...]. dimensions is
# registry metadata, not a runtime attribute.
# ---------------------------------------------------------------------------


class _DimensionsAccessVisitor(ast.NodeVisitor):
    """Find ``<expr>.dimensions[...]`` — Prop instances don't have ``.dimensions``."""

    def __init__(self) -> None:
        self.findings: list[GuardFinding] = []

    def visit_Subscript(self, node: ast.Subscript) -> None:
        inner = node.value
        if isinstance(inner, ast.Attribute) and inner.attr == "dimensions":
            # Only self chains; module-level config dicts may have .dimensions.
            receiver = inner.value
            is_self_chain = isinstance(receiver, ast.Attribute) or (
                isinstance(receiver, ast.Name) and receiver.id == "self"
            )
            if is_self_chain:
                self.findings.append(
                    GuardFinding(
                        rule="dimensions_not_runtime_attribute",
                        line=node.lineno,
                        col=node.col_offset,
                        message=(
                            "Prop instances do NOT expose `.dimensions` at runtime "
                            "— this is registry metadata only."
                        ),
                        suggested_fix=(
                            "Read instance properties directly: e.g. "
                            "prop.footprint_radius, prop.half_extent, prop.surface_z."
                        ),
                    )
                )
        self.generic_visit(node)


# ---------------------------------------------------------------------------
# hallucinated_api_method: calls to methods that do not exist (name -> fix).
# Caught statically because an all([...]) short-circuit can hide them until render.
# ---------------------------------------------------------------------------

_HALLUCINATED_METHODS = {
    "contains_xy": (
        "bbox has no contains_xy(). Use the world AABB: bbox.update(); "
        "bb_max = np.array(bbox.max).reshape(-1,3).max(axis=0); "
        "bb_min = np.array(bbox.min).reshape(-1,3).min(axis=0); then "
        "compare pos[0]/pos[1] against bb_min/bb_max."
    ),
}


class _HallucinatedMethodVisitor(ast.NodeVisitor):
    """Find calls to methods that do not exist anywhere in the active framework."""

    def __init__(self) -> None:
        self.findings: list[GuardFinding] = []

    def visit_Call(self, node: ast.Call) -> None:
        if (
            isinstance(node.func, ast.Attribute)
            and node.func.attr in _HALLUCINATED_METHODS
        ):
            self.findings.append(
                GuardFinding(
                    rule="hallucinated_api_method",
                    line=node.lineno,
                    col=node.col_offset,
                    message=(
                        f".{node.func.attr}() does not exist in {_fw_name_raw()} "
                        f"— this call raises AttributeError at runtime."
                    ),
                    suggested_fix=_HALLUCINATED_METHODS[node.func.attr],
                )
            )
        self.generic_visit(node)


class _UnknownPropMethodVisitor(ast.NodeVisitor):
    """Flag ``self.<handle>.m(...)`` when the handle's resolved runtime class has no ``m``.

    Handles are bound from ``self.<handle> = Cls(...)`` or a list comprehension
    of it, for classes in ``resolved_classes``. Classes with ``__getattr__`` are
    skipped; constructor kwargs are not checked. The fix lists the public methods.
    """

    def __init__(self, resolved_classes) -> None:
        self.findings: list[GuardFinding] = []
        self._classes = dict(resolved_classes)
        self._handles: dict = {}

    def _class_of(self, node):
        # Cls(...) or [Cls(...) for ...] -> the resolved class, else None.
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name):
            return self._classes.get(node.func.id)
        if isinstance(node, ast.ListComp):
            return self._class_of(node.elt)
        return None

    def visit(self, tree) -> None:  # two-pass: bind, then check
        for node in ast.walk(tree):
            if isinstance(node, ast.Assign) and len(node.targets) == 1:
                t = node.targets[0]
                if (isinstance(t, ast.Attribute)
                        and isinstance(t.value, ast.Name)
                        and t.value.id == "self"):
                    cls = self._class_of(node.value)
                    if cls is not None and not hasattr(cls, "__getattr__"):
                        self._handles[t.attr] = cls
        for node in ast.walk(tree):
            if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute):
                base = node.func.value
                if isinstance(base, ast.Subscript):
                    base = base.value
                if (isinstance(base, ast.Attribute)
                        and isinstance(base.value, ast.Name)
                        and base.value.id == "self"
                        and base.attr in self._handles):
                    cls = self._handles[base.attr]
                    m = node.func.attr
                    if not m.startswith("_") and not hasattr(cls, m):
                        menu = ", ".join(sorted(
                            a for a in dir(cls)
                            if not a.startswith("_") and callable(getattr(cls, a, None))
                        )[:24])
                        self.findings.append(GuardFinding(
                            rule="unknown_prop_method",
                            line=node.lineno,
                            col=node.col_offset,
                            message=(
                                f"self.{base.attr}.{m}() — {cls.__name__} has no "
                                f"method '{m}' (AttributeError at runtime)."
                            ),
                            suggested_fix=(
                                f"{cls.__name__}'s actual public methods: {menu}. "
                                f"Use one of these, or a different asset class "
                                f"whose capability provides '{m}'."
                            ),
                        ))


# ── Building the scene ───────────────────────────────────────────────────────


# ---------------------------------------------------------------------------
# preset_prop_reinstantiation / preset_fetch_of_constructed. Surfaces,
# fixtures and the robot rig are spawned by the preset and must be fetched
# (``self._preset.get_props(C)[0]``); constructing one adds a second
# overlapping body that can blow up the solver. The class sets come from the
# caller (registry instantiation patterns); empty = inert.
# ---------------------------------------------------------------------------


class _PresetFetchOfConstructedVisitor(ast.NodeVisitor):
    """Flag ``self._preset.get_props(C)`` for a class the task must construct.

    The preset never spawns it, so the fetch returns [] and ``[0]`` raises
    IndexError. ``constructed`` comes from the caller; empty = inert."""

    def __init__(self, constructed=frozenset()) -> None:
        self.findings: list[GuardFinding] = []
        self._constructed = frozenset(constructed or ())

    def visit_Call(self, node: ast.Call) -> None:
        f = node.func
        if (
            isinstance(f, ast.Attribute)
            and f.attr == "get_props"
            and node.args
            and isinstance(node.args[0], ast.Name)
            and node.args[0].id in self._constructed
        ):
            cls = node.args[0].id
            self.findings.append(
                GuardFinding(
                    rule="preset_fetch_of_constructed",
                    line=node.lineno,
                    col=node.col_offset,
                    message=(
                        f"self._preset.get_props({cls}) fetches a CONSTRUCTED "
                        f"asset — the preset never spawns {cls}, so this returns "
                        f"an empty list and the following index raises IndexError "
                        f"at instantiate."
                    ),
                    suggested_fix=(
                        f"Construct it instead: {cls}(self._mojo) (per instance). "
                        f"Only preset-provided props (a surface/fixture/robot rig) "
                        f"are fetched via get_props."
                    ),
                )
            )
        self.generic_visit(node)


class _PresetPropReinstantiationVisitor(ast.NodeVisitor):
    """Flag a direct constructor call on any caller-supplied preset-provided class."""

    def __init__(self, preset_provided=frozenset()) -> None:
        self.findings: list[GuardFinding] = []
        self._preset_provided = frozenset(preset_provided or ())

    def visit_Call(self, node: ast.Call) -> None:
        f = node.func
        if isinstance(f, ast.Name) and f.id in self._preset_provided:
            self.findings.append(
                GuardFinding(
                    rule="preset_prop_reinstantiation",
                    line=node.lineno,
                    col=node.col_offset,
                    message=(
                        f"{f.id}(...) constructs a SECOND {f.id} — this prop is "
                        f"provided by the preset (its registered instantiation is a "
                        f"preset fetch) and must be FETCHED, not built. Constructing "
                        f"it spawns a duplicate overlapping body (objects can wedge "
                        f"between the two and destabilize the physics solver)."
                    ),
                    suggested_fix=(
                        f"obj = self._preset.get_props({f.id})[0]  "
                        f"# fetch the preset-provided prop; never call {f.id}(self._mojo)"
                    ),
                )
            )
        self.generic_visit(node)


# ---------------------------------------------------------------------------
# registered_asset_wrong_module_import: a registered asset class imported from
# the wrong module. A same-named class from a sibling module
# (``from ...living_room import Lamp as DeskLamp``) binds a stock class, so
# kinematics and the fixture pin never engage. The
# {class_name: canonical_module} map comes from the caller; empty = inert.
# ---------------------------------------------------------------------------


class _RegisteredImportMismatchVisitor(ast.NodeVisitor):
    """Flag ``from <module> import <Sym> [as <Alias>]`` where the bound name is a
    registered asset class but <module> differs from its canonical module."""

    def __init__(self, registered_modules=None) -> None:
        self.findings: list[GuardFinding] = []
        # {class_name: canonical_module_path}
        self._registered = dict(registered_modules or {})

    def visit_ImportFrom(self, node: ast.ImportFrom) -> None:
        module = node.module or ""
        for alias in node.names or []:
            bound = alias.asname or alias.name
            canonical = self._registered.get(bound)
            if canonical and module != canonical:
                self.findings.append(
                    GuardFinding(
                        rule="registered_asset_wrong_module_import",
                        line=node.lineno,
                        col=node.col_offset,
                        message=(
                            f"`{bound}` is a registered asset class whose canonical "
                            f"module is `{canonical}`, but it is imported from "
                            f"`{module}`. This binds the WRONG (likely stock / "
                            f"non-articulated) class — auto-discovered kinematics and "
                            f"the fixture-pin will not engage."
                        ),
                        suggested_fix=(
                            f"Import EXACTLY: from {canonical} import {bound}"
                        ),
                    )
                )
        self.generic_visit(node)


def _abstract_prop_names() -> tuple:
    """The active framework's abstract prop base names; ``('Prop',)`` if undeclared or on error."""
    with suppress(Exception):
        from robocommons.core.framework import active_framework
        fn = getattr(active_framework(), "abstract_prop_names", None)
        names = fn() if fn else None
        if names:
            return tuple(names)
    return ("Prop",)


class _BarePropConstructionVisitor(ast.NodeVisitor):
    """Flag a call to an abstract prop base such as ``Prop(...)``, which raises TypeError.

    Exact names only, so ``CollidableProp(...)`` and ``isinstance(x, Prop)`` pass.
    """

    def __init__(self) -> None:
        self.findings: list[GuardFinding] = []
        self._abstract = set(_abstract_prop_names())

    def visit_Call(self, node: ast.Call) -> None:
        f = node.func
        name = (
            f.id if isinstance(f, ast.Name)
            else f.attr if isinstance(f, ast.Attribute)
            else None
        )
        if name in self._abstract:
            fw = _fw_name_raw()
            self.findings.append(
                GuardFinding(
                    rule="bare_prop_construction",
                    line=node.lineno,
                    col=node.col_offset,
                    message=(
                        f"bare {name}(...) is an abstract base in the '{fw}' "
                        "framework — it raises TypeError when constructed in "
                        "task code."
                    ),
                    suggested_fix=(
                        f"Construct props via a CONCRETE {fw} asset class (the "
                        "registered domain asset) or the env's prop-creation "
                        f"helper — never bare {name}(...)."
                    ),
                )
            )
        self.generic_visit(node)


# ---------------------------------------------------------------------------
# silent_broad_except: a broad except whose body is only pass/continue. It hides
# the real construction error, so the validator sees only a downstream symptom.
# Handlers that log, re-raise or recover are not flagged.
# ---------------------------------------------------------------------------


class _SilentBroadExceptVisitor(ast.NodeVisitor):
    """Flag a broad ``except`` whose body silently swallows the error."""

    def __init__(self) -> None:
        self.findings: list[GuardFinding] = []

    @staticmethod
    def _is_broad(handler: ast.ExceptHandler) -> bool:
        t = handler.type
        if t is None:
            return True  # bare `except:`
        if isinstance(t, ast.Name) and t.id in {"Exception", "BaseException"}:
            return True
        return False

    @staticmethod
    def _is_silent(body: list) -> bool:
        if len(body) != 1:
            return False
        only = body[0]
        if isinstance(only, ast.Pass):
            return True
        if isinstance(only, ast.Continue):
            return True
        return False

    def visit_ExceptHandler(self, node: ast.ExceptHandler) -> None:
        if self._is_broad(node) and self._is_silent(node.body):
            self.findings.append(
                GuardFinding(
                    rule="silent_broad_except",
                    line=node.lineno,
                    col=node.col_offset,
                    message=(
                        "a broad except that silently swallows (pass/continue) "
                        "hides the real construction error — the validator then "
                        "diagnoses a downstream symptom instead of the cause. "
                        "This is the defensive 'try N API guesses' anti-pattern."
                    ),
                    suggested_fix=(
                        "Remove the swallow and call the ONE correct API "
                        "(from <asset_facts>/<framework_api>). If a fallback is "
                        "genuinely needed, catch the SPECIFIC exception and "
                        "re-raise or log — never `except Exception: pass`."
                    ),
                )
            )
        self.generic_visit(node)


# ── Success checks that cannot be trusted ────────────────────────────────────


# ---------------------------------------------------------------------------
# metric_recorder_return_consumed: _metric_stage returns None, so using its
# value (in all([...]), a return, and/or) makes _success() always False.
# ---------------------------------------------------------------------------


class _MetricStageValueVisitor(ast.NodeVisitor):
    """Flag _metric_stage calls whose None return value is consumed.

    Only _metric_stage: _metric_finalize returns the metrics dict and
    _metric_init is configuration."""

    _RECORDERS = {"_metric_stage"}

    def __init__(self) -> None:
        self.findings: list[GuardFinding] = []
        self._stmt_exprs: set = set()

    def visit_Expr(self, node: ast.Expr) -> None:
        # a bare statement call is the correct form.
        if isinstance(node.value, ast.Call):
            self._stmt_exprs.add(id(node.value))
        self.generic_visit(node)

    def visit_Call(self, node: ast.Call) -> None:
        if (
            isinstance(node.func, ast.Attribute)
            and node.func.attr in self._RECORDERS
            and id(node) not in self._stmt_exprs
        ):
            self.findings.append(
                GuardFinding(
                    rule="metric_recorder_return_consumed",
                    line=node.lineno,
                    col=node.col_offset,
                    message=(
                        f".{node.func.attr}() returns None — consuming "
                        f"its return value makes the enclosing "
                        f"expression unconditionally falsy "
                        f"(_success() can never be True)."
                    ),
                    suggested_fix=(
                        "Record as a bare statement, then return the "
                        "conditions separately: "
                        "self._metric_stage(i, cond)  # statement; "
                        "return all(conditions)"
                    ),
                )
            )
        self.generic_visit(node)


# ---------------------------------------------------------------------------
# success_no_truthy_return: the validator calls ``bool(env._success())``, so a
# _success() that falls off the end or only returns falsy constants always fails.
# ---------------------------------------------------------------------------


def _success_returns_can_be_truthy(fn: ast.FunctionDef) -> bool:
    """True if ``fn`` has at least one return whose value can evaluate True.

    A return is truth-capable unless its value is absent (``return``) or a
    constant that is falsy (``return False`` / ``None`` / ``0`` / ``""``).
    Returns inside nested functions/lambdas don't count toward ``fn``."""
    found = False
    nested_returns: set = set()
    for node in ast.walk(fn):
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.Lambda)) and node is not fn:
            for inner in ast.walk(node):
                if isinstance(inner, ast.Return):
                    nested_returns.add(id(inner))
    for node in ast.walk(fn):
        if isinstance(node, ast.Return) and id(node) not in nested_returns:
            v = node.value
            if v is None:
                continue  # bare `return`
            if isinstance(v, ast.Constant) and not bool(v.value):
                continue  # `return False` / None / 0 / ""
            found = True
    return found


class _SuccessNoTruthyReturnVisitor(ast.NodeVisitor):
    """Flag a success entrypoint that can never return a truthy value."""

    def __init__(self) -> None:
        self.findings: list[GuardFinding] = []

    def visit_FunctionDef(self, node: ast.FunctionDef) -> None:
        entry = success_entrypoint()
        if node.name == entry and not _success_returns_can_be_truthy(node):
            self.__dict__.setdefault("findings", [])
            self.findings.append(
                GuardFinding(
                    rule="success_no_truthy_return",
                    line=node.lineno,
                    col=node.col_offset,
                    message=(
                        f"{entry}() never returns a value that can be True — its "
                        "only returns are falsy constants or it falls off the end "
                        "(returning None). The validator's phase-5 probe calls "
                        f"bool(env.{entry}()) directly, so this fails "
                        "predicate_false_at_goal no matter how correct the goal "
                        "scene is."
                    ),
                    suggested_fix=(
                        f"End {entry}() with a return of the overall condition — "
                        "e.g. `return all(conditions)` or `return on_table and "
                        "in_line and labels_ordered`. Keep _metric_stage(i, cond) "
                        "calls as bare statements ABOVE the return for staged "
                        "telemetry."
                    ),
                )
            )
        self.generic_visit(node)


# ---------------------------------------------------------------------------
# declared_predicate_unmeasured: a declared predicate kind with no measured read,
# so its conjunct can never be False. Checks that a read is called, not its
# value: some reads return True when they cannot measure (is_released with no
# robot).
# ---------------------------------------------------------------------------

# Reads for _RAW_CHECK_PREFIXES ops that have no _RAW_CHECKS entry.
_SPECIAL_BRANCH_READS = {"set_state": "is_at_state", "released": "is_released"}


def _kind_to_measured_reads() -> dict:
    """Predicate kind -> the placement_ops reads that judge it, derived from compiler_tables."""
    from robocommons.core.compiler.compiler_tables import _RAW_CHECK_PREFIXES, _RAW_CHECKS
    out: dict = {}
    for kind, prefixes in _RAW_CHECK_PREFIXES.items():
        ops = [p.rstrip(":") for p in prefixes]
        reads = {_RAW_CHECKS.get(o) or _SPECIAL_BRANCH_READS.get(o) for o in ops}
        reads.discard(None)
        if reads:
            out[kind] = reads
    return out


def _advertised_native_predicates() -> set:
    """``is_*``/``are_*`` names in the framework's ``predicate_vocabulary()``; empty on error."""
    try:
        from robocommons.core.framework import active_framework
        vocab = active_framework().predicate_vocabulary() or ()
    except Exception:
        return set()
    return {n for n in vocab if str(n).startswith(("is_", "are_"))}


class _DeclaredPredicateUnmeasuredVisitor(ast.NodeVisitor):
    """Flag a declared predicate kind the success call graph never reads.

    Runs only for kinds the plan declares. Calling a predicate the framework
    advertises (``is_*``/``are_*`` from ``predicate_vocabulary()``, e.g.
    ``is_gripper_holding_object``) exempts the judge; helpers such as
    ``centroid`` do not.

    The native exemption covers the whole class, not one kind; one
    native call clears every kind. Add a kind -> native read map to
    FrameworkDescriptor if a framework needs a per-kind verdict.
    """

    def __init__(self, declared_kinds) -> None:
        self.findings: list[GuardFinding] = []
        self._reads = {k: v for k, v in _kind_to_measured_reads().items()
                       if k in declared_kinds}
        self._native = _advertised_native_predicates()

    def visit_ClassDef(self, node: ast.ClassDef) -> None:
        if not self._reads:
            return
        reach = _success_call_graph(node)
        if not reach:
            return
        methods = {n.name: n for n in node.body
                   if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef))}
        called = set()
        native_called = set()
        for m in reach:
            for n in ast.walk(methods[m]):
                if isinstance(n, ast.Call):
                    f = n.func
                    called.add(f.id if isinstance(f, ast.Name)
                               else f.attr if isinstance(f, ast.Attribute) else "")
                    if isinstance(f, ast.Attribute):
                        native_called.add(f.attr)
        # Only native method calls exempt; a bare is_on(...) cannot cover a
        # missing is_inside(...).
        if self._native & native_called:
            return  # judged through the framework's own advertised predicates
        from robocommons.core.framework import active_framework
        from robocommons.core.compiler.native_bindings import verified_orientation_reads
        verified = verified_orientation_reads(node, active_framework(), reach)
        entry = success_entrypoint()
        for kind, reads in sorted(self._reads.items()):
            if reads & called or kind in verified:
                continue
            want = "/".join(sorted(reads))
            self.findings.append(GuardFinding(
                rule="declared_predicate_unmeasured",
                line=node.lineno,
                col=node.col_offset,
                message=(
                    f"the plan declares a {kind!r} predicate but nothing "
                    f"reachable from {entry}() calls {want}. The declared "
                    f"relation is unverified; a different measured relation "
                    f"cannot substitute for it."
                ),
                suggested_fix=(
                    f"Use a native framework measurement or a verified task-local "
                    f"implementation of {kind!r} inside the check the {entry}() "
                    f"conjunction consumes. Use measured contacts, poses or joints; "
                    f"preserve the declared relation without generator imports. "
                    f"Do not treat an absent robot or gripper handle as proof "
                    f"that the relation is true. Static recognition still requires "
                    f"physical validation."
                ),
            ))


# ── Imports the sandbox cannot resolve ───────────────────────────────────────


class _GeneratorRuntimeImportVisitor(ast.NodeVisitor):
    """Flag task-code imports of RoboCommons modules outside ``robocommons.core``.

    Also checks importlib.import_module / __import__ calls with a literal name."""

    def __init__(self) -> None:
        self.findings: list[GuardFinding] = []

    def _check(self, module, node) -> None:
        if not isinstance(module, str):
            return
        root, _, rest = module.partition(".")
        if root.casefold() != "robocommons":
            return
        if root == "robocommons" and (rest == "core" or rest.startswith("core.")):
            return  # runtime layer, allowed
        self.findings.append(GuardFinding(
            rule="generator_runtime_import", line=node.lineno, col=node.col_offset,
            message=f"Generated task imports RoboCommons authoring module {module!r}; "
                    "task code may import only the robocommons.core runtime layer.",
            suggested_fix=(
                "Prefer the host framework's native APIs; where the host has no "
                "equivalent (e.g. measured is_on/is_inside, IK feasibility) use "
                "robocommons.core utilities. Never import orchestration, adapters or "
                "other authoring machinery, edit host source, or vendor RoboCommons."
            ),
        ))

    def visit(self, tree) -> None:
        nodes = list(ast.walk(tree))
        modules, loaders = {}, {"__import__"}
        for node in nodes:
            if isinstance(node, ast.Import):
                for alias in node.names:
                    self._check(alias.name, node)
                    root = alias.name.split(".")[0]
                    if root in {"importlib", "builtins"} and (not alias.asname or alias.name == root):
                        modules[alias.asname or root] = (
                            "import_module" if root == "importlib" else "__import__")
            elif isinstance(node, ast.ImportFrom) and not node.level:
                self._check(node.module, node)
                method = {"importlib": "import_module", "builtins": "__import__"}.get(node.module)
                loaders.update(alias.asname or alias.name for alias in node.names if alias.name == method)
        # Literal imports and syntactic aliases only; computed names
        # and transitive host dependencies need an isolated native consumer check.
        for node in nodes:
            if not isinstance(node, ast.Call):
                continue
            func = node.func
            if not (isinstance(func, ast.Name) and func.id in loaders or
                    isinstance(func, ast.Attribute) and isinstance(func.value, ast.Name)
                    and modules.get(func.value.id) == func.attr):
                continue
            name = node.args[0] if node.args else next(
                (kw.value for kw in node.keywords if kw.arg == "name"), None)
            if isinstance(name, ast.Constant):
                self._check(name.value, node)


def scan_generator_imports(code: str) -> List[GuardFinding]:
    """Run only the ``generator_runtime_import`` check; [] if ``code`` does not parse."""
    try:
        tree = ast.parse(code)
    except SyntaxError:
        return []
    visitor = _GeneratorRuntimeImportVisitor()
    visitor.visit(tree)
    return visitor.findings


# unresolvable_import_root: a top-level import whose root module does not
# resolve here or on the sandbox path would raise ModuleNotFoundError in the
# sandbox; catch it before spawn.
_INTERPRETER_SYS_PATH_CACHE: dict[str, list[str]] = {}


def _interpreter_sys_path(python_exe: str) -> list[str]:
    """Query ``sys.path`` of an external sandbox Python once per interpreter path."""
    import json
    import os
    import subprocess

    key = os.path.abspath(python_exe)
    if key in _INTERPRETER_SYS_PATH_CACHE:
        return _INTERPRETER_SYS_PATH_CACHE[key]
    paths: list[str] = []
    try:
        if os.path.isfile(python_exe):
            proc = subprocess.run(
                [
                    python_exe,
                    "-c",
                    "import json,os,sys;"
                    "ed=[os.path.dirname(v) for m in list(sys.modules.values()) "
                    "for v in (getattr(m,'MAPPING',None) or {}).values() if isinstance(v,str)];"
                    "print(json.dumps(list(dict.fromkeys([*sys.path,*ed]))))",
                ],
                capture_output=True, text=True, timeout=10,
            )
            if proc.returncode == 0 and proc.stdout.strip():
                raw = json.loads(proc.stdout.strip().splitlines()[-1])
                if isinstance(raw, list):
                    paths = [str(p) for p in raw if p]
    except Exception:
        paths = []
    _INTERPRETER_SYS_PATH_CACHE[key] = paths
    return paths


def _sandbox_extra_paths() -> list:
    """The roots core/sandbox.py and the active sandbox Python add to module search."""
    try:
        import os
        import sys
        from pathlib import Path as _P
        import robocommons as _g
        from robocommons.core.env import genv
        from robocommons.core.framework import active_framework

        pkg_root = _P(_g.__file__).resolve().parent
        paths = [str(pkg_root.parent), str(pkg_root)]
        desc = active_framework()
        fw = desc.sandbox_pythonpath()
        if fw:
            paths.append(str(fw))
        declared = getattr(desc, "runtime_python", None)
        sandbox_py = (
            genv("SANDBOX_PYTHON")
            or genv("MCP_PYTHON")
            or (declared() if callable(declared) else None)
            or sys.executable
        )
        if sandbox_py and os.path.abspath(str(sandbox_py)) != os.path.abspath(sys.executable):
            for p in _interpreter_sys_path(str(sandbox_py)):
                if p not in paths:
                    paths.append(p)
        return paths
    except Exception:
        return []


def _root_resolves(root: str, _cache: dict = {}) -> bool:
    # Only True is cached; key by (tuple(extra_paths), root) so framework/interpreter
    # switches never inherit another environment's installed roots.
    extra_paths = _sandbox_extra_paths()
    cache_key = (tuple(extra_paths), root)
    if cache_key in _cache:
        return True
    try:
        import importlib.machinery
        import importlib.util
        ok = importlib.util.find_spec(root) is not None
        if not ok and extra_paths:
            ok = importlib.machinery.PathFinder.find_spec(
                root, extra_paths) is not None
    except Exception:
        ok = True  # fail-open: never block on an introspection oddity
    if ok:
        _cache[cache_key] = True
    return ok


class _UnresolvableImportRootVisitor(ast.NodeVisitor):
    def __init__(self, registered_modules=()) -> None:
        self.findings: list[GuardFinding] = []
        # {class: module_path} or an iterable of module paths.
        _mods = registered_modules or ()
        if hasattr(_mods, "values"):
            _mods = _mods.values()
        self._menu = sorted({str(m).split(".")[0] for m in _mods if m})

    def _check(self, root: str, node) -> None:
        if root.casefold() == "robocommons":
            return  # _GeneratorRuntimeImportVisitor checks these.
        if not root or root in self._menu:
            # A registered framework root resolves in the sandbox even if this
            # process cannot import it.
            return
        if _root_resolves(root):
            return
        menu = (f" This lane's registered framework roots: {self._menu}."
                if self._menu else "")
        self.findings.append(GuardFinding(
            rule="unresolvable_import_root",
            line=node.lineno,
            col=node.col_offset,
            message=(
                f"import '{root}' does not resolve in the active lane's "
                f"interpreter ({sys.executable}) — guaranteed "
                f"ModuleNotFoundError at sandbox boot (cross-framework leak)."
            ),
            suggested_fix=(
                "You are authoring for the ACTIVE framework lane only — "
                "another framework's helper modules cannot import here. "
                "Use native framework modules and installed dependencies, or "
                f"ship a task-local implementation without generator imports.{menu}"
            ),
        ))

    def visit(self, tree) -> None:
        # Top-level imports only; guarded, TYPE_CHECKING and function-local
        # imports are legitimately lazy.
        for node in getattr(tree, "body", []):
            if isinstance(node, ast.Import):
                for a in node.names:
                    self._check(a.name.split(".")[0], node)
            elif isinstance(node, ast.ImportFrom):
                if not getattr(node, "level", 0) and node.module:
                    self._check(node.module.split(".")[0], node)


# ── Guards that need no caller data ──────────────────────────────────────────


# Visitors that need no external data (run unconditionally).
_VISITORS: tuple = (
    _PoseSubscriptVisitor,
    _GapTokenVisitor,
    _DimensionsAccessVisitor,
    _HallucinatedMethodVisitor,
    _MetricStageValueVisitor,
    _BarePropConstructionVisitor,
    _SuccessNoTruthyReturnVisitor,
    _SilentBroadExceptVisitor,
    _GeneratorRuntimeImportVisitor,
)
