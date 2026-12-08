"""Static gates on authored task code. Each returns a :class:`GateResult`.

- :func:`run_g2_codegen_gate`: the authoring stage runs it on fresh code.
  Rejects spatial checks with no goal mechanism, duplicate definitions,
  wrong lifecycle signatures, fixed-seed RNGs and dropped plan assets.
- :func:`run_g3_workspace_gate`, :func:`run_g3b_literal_z_gate` and
  :func:`run_g4_containment_gate`: the validator's compile phase runs them,
  before any physics. Each flags literal placement poses: outside the
  workspace, with a hardcoded Z, or into a measured cavity without
  ``place_inside``.
- :func:`run_g3_phase5_gate`: the validator's success-check phase
  (``_check_phase5_success_check``) runs it after the goal-state probe.
  Fails spatial code whose goal-state hook never fired.
- :func:`run_g5_commit_gate`: refuses to commit a spatial task whose final
  snapshot did not render.

Detection lives in :mod:`robocommons.core.gates.spatial_analyzer`; these
functions decide what a finding means. ``remedy`` text goes back to the
authoring model as fix instructions.
"""
from __future__ import annotations

import ast
from dataclasses import dataclass, field
from typing import Optional, Sequence

from robocommons.core.gates.spatial_analyzer import (
    analyze_code,
    scan_container_relative_placements,
    scan_literal_z_placements,
    scan_workspace_placements,
)


# ─── Result type ────────────────────────────────────────────────────────────


@dataclass(frozen=True)
class GateResult:
    """One gate's verdict. ``ok=False`` means the caller rejects the code,
    fails the phase or refuses the commit."""

    gate: str
    """Gate label, e.g. ``"G2_codegen"``, ``"G3_workspace"``,
    ``"G4_containment"``."""

    ok: bool
    """True if the gate passed."""

    reason: str = ""
    """When ``ok=False``, a short machine-readable reason."""

    remedy: str = ""
    """When ``ok=False``, fix-it text shown to the user and the authoring
    model."""

    metadata: dict = field(default_factory=dict)
    """Telemetry, such as the matched spatial primitives."""


# ─── Authored-code gate ─────────────────────────────────────────────────────


def run_g2_codegen_gate(code: str, plan=None) -> GateResult:
    """Check freshly authored task code before validation spends any compute.

    Fails spatial code with no goal mechanism (see :func:`analyze_code`),
    then runs :func:`_g2_convention_failure`: duplicate definitions, the
    success entrypoint's signature and fixed-seed ``default_rng`` calls.
    ``plan`` is the TaskPlan, or its dict, the code was written against. It
    adds the reset-signature check and the plan-asset coverage check.
    """
    sa = analyze_code(code)
    if not sa.is_structurally_complete:
        return GateResult(
            gate="G2_codegen", ok=False,
            reason="missing_goal_mechanism_for_spatial_predicates",
            remedy=sa.remedy(),
            metadata={
                "has_spatial": True,
                "primitives": list(sa.spatial_primitives_found),
                "has_set_goal_state": sa.has_set_goal_state_method,
                "has_stage_aware_on_reset": sa.has_stage_aware_on_reset,
            },
        )
    fail = _g2_convention_failure(code, plan)
    if fail is not None:
        return fail
    return GateResult(
        gate="G2_codegen", ok=True,
        metadata={
            "has_spatial": sa.has_spatial_primitive,
            "primitives": list(sa.spatial_primitives_found),
        },
    )


# ─── Convention checks for run_g2_codegen_gate ──────────────────────────────
# Check the authored class against the active framework's lifecycle names and
# the plan's assets.


def _required_args_beyond_self(fn) -> list:
    """Required parameters beyond ``self`` that would make ``env.m()`` raise TypeError.

    ``"<missing self>"`` marks a def with no positional slot at all.
    """
    a = fn.args
    pos = list(getattr(a, "posonlyargs", []) or []) + list(a.args)
    n_def = len(a.defaults or [])
    required = pos[: len(pos) - n_def] if n_def else pos
    extras = [p.arg for p in required[1:]]
    if not pos and a.vararg is None:
        extras.append("<missing self>")
    extras += [k.arg for k, d in zip(a.kwonlyargs, a.kw_defaults) if d is None]
    return extras


def _accepts_stage_kwarg(fn) -> bool:
    """True if ``fn`` accepts ``stage=...`` (a ``stage`` parameter or ``**kwargs``)."""
    a = fn.args
    named = [p.arg for p in list(getattr(a, "posonlyargs", []) or [])
             + list(a.args) + list(a.kwonlyargs)]
    return "stage" in named or a.kwarg is not None


def _plan_goal_strategy(plan) -> str:
    """``goal_state.strategy`` from a TaskPlan or its dict form; '' if absent."""
    try:
        gs = plan.get("goal_state") if isinstance(plan, dict) else getattr(plan, "goal_state", None)
        if isinstance(gs, dict):
            return str(gs.get("strategy") or "")
        return str(getattr(gs, "strategy", "") or "")
    except Exception:
        return ""


def _plan_schema_dict(plan) -> Optional[dict]:
    """The plan as the schema dict the validation pipeline's helpers read."""
    if isinstance(plan, dict):
        return plan
    try:
        d = plan.to_dict()
        return d if isinstance(d, dict) else None
    except Exception:
        return None


def _missing_plan_assets(code: str, plan) -> list:
    """Plan-declared asset classes the emitted code never brings in.

    Delegates to ``_missing_declared_asset_classes`` from ``validation.pipeline``
    and exempts the plan's ``surface_anchor``. Returns [] on any error.
    """
    schema = _plan_schema_dict(plan)
    if not isinstance(schema, dict):
        return []
    try:
        from robocommons.core.framework import active_framework
        if callable(getattr(active_framework(), "asset_inventory", None)):
            return []
        from robocommons.validation.pipeline import _missing_declared_asset_classes
        missing = _missing_declared_asset_classes(code, schema)
        # The surface_anchor asset is used through _ROBOCOMMONS_WORKSPACE_BINDING, not a call.
        _anch = (plan_surface_anchor(plan) or "").lower()
        return [c for c in missing if c.lower() != _anch]
    except Exception:
        return []


def plan_surface_anchor(plan) -> Optional[str]:
    """The plan's declared locative surface_anchor, or None.

    Read from metadata.init_decls params or predicate params (dict or dataclass
    shaped). The missing-asset check exempts the anchor, which the task reaches
    through ``_ROBOCOMMONS_WORKSPACE_BINDING`` rather than a call.
    """
    _md = (plan.get("metadata") if isinstance(plan, dict)
           else getattr(plan, "metadata", None)) if plan is not None else None
    _decls = list(((_md or {}).get("init_decls") or ()))
    _preds = (plan.get("predicates") if isinstance(plan, dict)
              else getattr(plan, "predicates", None)) or () if plan is not None else ()
    for _p in _preds:
        pp = (_p.get("params") if isinstance(_p, dict)
                else getattr(_p, "params", None)) or {}
        _decls.append({"params": pp})
    for _d in _decls:
        _pp = (_d.get("params") if isinstance(_d, dict) else None) or {}
        if _pp.get("surface_anchor"):
            return str(_pp["surface_anchor"])
    return None


def _constant_rng_sites(tree) -> list:
    """Every ``default_rng(<int literal>)`` in a class method, as ``(method, literal, lineno)``.

    Matches ``default_rng`` and ``np.random.default_rng``, positional or
    ``seed=``; non-literal arguments never match. Results are in source order.
    """
    out = []
    for node in ast.walk(tree):
        if not isinstance(node, ast.ClassDef):
            continue
        for item in node.body:
            if not isinstance(item, (ast.FunctionDef, ast.AsyncFunctionDef)):
                continue
            for call in ast.walk(item):
                if not isinstance(call, ast.Call):
                    continue
                fn = call.func
                name = (fn.id if isinstance(fn, ast.Name)
                        else fn.attr if isinstance(fn, ast.Attribute)
                        else "")
                if name != "default_rng":
                    continue
                arg = (call.args[0] if call.args else next(
                    (kw.value for kw in call.keywords if kw.arg == "seed"),
                    None))
                if arg is None:
                    continue
                if (isinstance(arg, ast.Constant)
                        and isinstance(arg.value, int)
                        and not isinstance(arg.value, bool)):
                    out.append((item.name, arg.value,
                                int(getattr(call, "lineno", 0))))
    # ast.walk is breadth-first, so sort into real source order.
    return sorted(out, key=lambda s: s[2])


def _g2_convention_failure(code: str, plan) -> Optional[GateResult]:
    """The first convention failure, or None if all pass.

    Checks: no duplicate definitions; the success entrypoint takes no
    arguments beyond ``self``; the reset entrypoint accepts ``stage`` when the
    plan uses 'on_reset_stage'; no literal-seeded default_rng in task methods;
    every plan asset is used. Signature checks skip methods that do not exist.
    """
    try:
        tree = ast.parse(code)
    except SyntaxError:
        return None  # the validator's compile phase reports syntax errors
    try:
        from robocommons.core.framework import lifecycle_entrypoints
        names = lifecycle_entrypoints()
    except Exception:
        names = {}
    succ = names.get("success_entrypoint") or "_success"
    rst = names.get("reset_entrypoint") or "_on_reset"
    # Anchor fidelity is not checked here; code_author's binding block and the
    # eval-side workspace_body assert own it.
    # Last def wins, as in Python; any duplicate within the same class is reported as a defect.
    methods: dict = {}
    shadowed: list = []
    for node in ast.walk(tree):
        if isinstance(node, ast.ClassDef):
            cls_methods: set = set()
            for item in node.body:
                if isinstance(item, (ast.FunctionDef, ast.AsyncFunctionDef)):
                    if item.name in cls_methods:
                        shadowed.append(item.name)
                    cls_methods.add(item.name)
                    methods[item.name] = item
    # Same rule for top-level names (e.g. a companion class spliced twice).
    top: dict = {}
    for item in tree.body:
        if isinstance(item, (ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)):
            if item.name in top:
                shadowed.append(item.name)
            top[item.name] = item
    if shadowed:
        return GateResult(
            gate="G2_codegen", ok=False, reason="duplicate_method_definition",
            remedy=(
                f"the emitted module defines "
                f"{', '.join(sorted(set(shadowed)))} more than once — the later "
                f"definition silently replaces the earlier one, so the earlier "
                f"body is dead code and anything that captured the earlier "
                f"object (a registry, a pickle) now disagrees with the name. "
                f"Emit each definition exactly once."
            ),
            metadata={"duplicates": sorted(set(shadowed))})
    fn = methods.get(succ)
    if fn is not None:
        extras = _required_args_beyond_self(fn)
        if extras:
            return GateResult(
                gate="G2_codegen", ok=False,
                reason="success_entrypoint_bad_arity",
                remedy=(
                    f"{succ}() is invoked by the harness with NO arguments — "
                    f"the declared signature is exactly `def {succ}(self)`. "
                    f"Remove the extra required parameter(s) "
                    f"({', '.join(extras)}) and read all state from `self`."
                ),
                metadata={"entrypoint": succ,
                          "extra_required_args": list(extras)},
            )
    if _plan_goal_strategy(plan) == "on_reset_stage":
        fn = methods.get(rst)
        if fn is not None and not _accepts_stage_kwarg(fn):
            return GateResult(
                gate="G2_codegen", ok=False,
                reason="reset_entrypoint_missing_stage_kwarg",
                remedy=(
                    f"goal_state.strategy is 'on_reset_stage', so the goal "
                    f"probe calls {rst}(stage='goal') — declare the kwarg: "
                    f"`def {rst}(self, stage='initial')` (or accept "
                    f"**kwargs)."
                ),
                metadata={"entrypoint": rst},
            )
    # A literal-seeded default_rng in a task method makes every episode draw
    # the same sample; the compiler never emits one.
    _crng = _constant_rng_sites(tree)
    if _crng:
        _fn, _seed, _ = _crng[0]
        _all = ", ".join(f"{m}():{lit}" for m, lit, _ln in _crng)
        return GateResult(
            gate="G2_codegen", ok=False,
            reason="constant_rng_in_task_method",
            # The suggested fix must run whether the task is the env (np_random
            # on self) or wraps one (self._env).
            remedy=(
                f"integer-literal default_rng at {len(_crng)} site(s) — "
                f"{_all}. Every episode then replays the SAME draw, shadowing "
                f"the framework's per-episode randomization. Fix EVERY site "
                f"listed, not just the first. One-line fix on any lane: "
                f"rng = getattr(self, 'np_random', None) or "
                f"getattr(getattr(self, '_env', None), 'np_random', None) or "
                f"default_rng({_seed})  (the framework's live per-episode "
                f"generator when present, your seed only as fallback)."
            ),
            metadata={"function": _fn, "literal_seed": _seed,
                      "sites": [{"function": m, "literal_seed": lit,
                                 "lineno": ln} for m, lit, ln in _crng]},
        )
    missing = _missing_plan_assets(code, plan)
    if missing:
        return GateResult(
            gate="G2_codegen", ok=False,
            reason="plan_asset_dropped",
            remedy=(
                f"plan-declared asset(s) never referenced in the emitted "
                f"code: {missing} — every declared asset must be brought "
                f"into the task: CONSTRUCTED, FETCHED from the framework "
                f"scene/preset, or BOUND by name to a composed-scene body "
                f"(measured tier)."
            ),
            metadata={"missing_assets": list(missing)},
        )
    return None


# ─── Goal-hook gate for the success-check phase ─────────────────────────────


def run_g3_phase5_gate(
    code: str,
    *,
    goal_hook_fired: bool,
    success_at_goal: Optional[bool] = None,
) -> GateResult:
    """Fail spatial code whose goal-state hook did not fire in the goal probe.

    Run after the probe in ``_check_phase5_success_check``. Without the hook
    the success check never sees a solved scene.

    Args:
        goal_hook_fired: True if the probe invoked a goal mechanism
            (``_on_reset(stage="goal")`` or ``_set_goal_state``).
        success_at_goal: ``_success()`` at the goal state, if the hook fired.
            Recorded in metadata only.
    """
    sa = analyze_code(code)
    if not sa.has_spatial_primitive:
        # No spatial deps → no need for a goal hook.
        return GateResult(
            gate="G3_phase5", ok=True,
            metadata={"has_spatial": False},
        )
    if goal_hook_fired:
        # The success check was tested on a goal scene; its result decides.
        return GateResult(
            gate="G3_phase5", ok=True,
            metadata={"has_spatial": True, "goal_hook_fired": True,
                      "success_at_goal": success_at_goal},
        )
    # Spatial code, no hook: the success check was never tested.
    return GateResult(
        gate="G3_phase5", ok=False,
        reason="no_goal_state_mechanism_for_spatial_predicates",
        remedy=sa.remedy(),
        metadata={
            "has_spatial": True,
            "goal_hook_fired": False,
            "primitives": list(sa.spatial_primitives_found),
        },
    )


# ─── Commit gate ────────────────────────────────────────────────────────────


def run_g5_commit_gate(
    code: str,
    *,
    render_ok: bool,
) -> GateResult:
    """Refuse to commit a spatial task whose final snapshot did not render.

    Without that render, the task's goal image shows the initial pose.
    """
    sa = analyze_code(code)
    if not sa.has_spatial_primitive:
        return GateResult(
            gate="G5_commit", ok=True,
            metadata={"has_spatial": False, "render_ok": render_ok},
        )
    if render_ok:
        return GateResult(
            gate="G5_commit", ok=True,
            metadata={"has_spatial": True, "render_ok": True},
        )
    return GateResult(
        gate="G5_commit", ok=False,
        reason="render_failed_for_spatial_task",
        remedy=(
            "Code has spatial predicates but FINAL snapshot render failed. "
            "Committing would produce a lineage entry where the 'goal' "
            "visualization is actually the initial pose. " + sa.remedy()
        ),
        metadata={
            "has_spatial": True,
            "render_ok": False,
            "primitives": list(sa.spatial_primitives_found),
        },
    )


# ─── Literal poses outside the workspace ────────────────────────────────────


def run_g3_workspace_gate(
    code: str,
    *,
    x_range: Optional[Sequence[float]] = None,
    y_range: Optional[Sequence[float]] = None,
) -> GateResult:
    """Fail literal placement poses outside the workspace x/y bounds (meters).

    Runs before physics, so an off-workspace literal such as
    ``set_pose([2.128, 1.528, ...])`` gets an error with its line number
    instead of an opaque settle or reset failure. Passes when no bounds are
    given. On failure, ``remedy`` lists every finding, one per line.
    """
    findings = scan_workspace_placements(code, x_range=x_range, y_range=y_range)
    if not findings:
        return GateResult(
            gate="G3_workspace", ok=True,
            metadata={"checked": x_range is not None or y_range is not None},
        )
    return GateResult(
        gate="G3_workspace", ok=False,
        reason="literal_placement_outside_workspace",
        remedy="\n".join(f.message for f in findings),
        metadata={
            "x_range": list(x_range) if x_range else None,
            "y_range": list(y_range) if y_range else None,
            "violations": [
                {"line": f.line, "setter": f.setter, "x": f.x, "y": f.y}
                for f in findings
            ],
        },
    )


# ─── Literal Z heights ──────────────────────────────────────────────────────


def run_g3b_literal_z_gate(code: str) -> GateResult:
    """Fail a literal Z (third pose element) passed to a placement setter.

    Z should come from the measured surface: ``place_on``, ``place_inside``,
    ``stack_on``, or
    ``surface.get_affordance('top_surface')[2] + prop._seat_offset_z()``. A
    literal Z is wrong for other assets and presets. A computed Z passes.
    """
    findings = scan_literal_z_placements(code)
    if not findings:
        return GateResult(gate="G3b_literal_z", ok=True)
    return GateResult(
        gate="G3b_literal_z", ok=False,
        reason="hardcoded_drop_z",
        remedy="\n".join(f.message for f in findings),
        metadata={
            "violations": [
                {"line": f.line, "setter": f.setter, "z": f.z} for f in findings
            ],
        },
    )


# ─── Literal poses into a measured cavity ───────────────────────────────────


def run_g4_containment_gate(
    code: str,
    *,
    has_cavity_asset: bool,
    intent_is_containment: bool,
) -> GateResult:
    """Fail a literal placement pose where ``item.place_inside(container)``
    belongs.

    Applies only when ``has_cavity_asset`` (an asset whose behavioral model
    has a measured ``free_space`` cavity) and ``intent_is_containment`` (the
    task puts an item inside it) are both true. ``place_inside`` reads the
    measured cavity and the container's live pose; a hand-computed pose can
    miss the cavity. To keep false positives low it passes when
    ``place_inside`` appears anywhere in the code, and flags only literal
    vectors.
    """
    if not (has_cavity_asset and intent_is_containment):
        return GateResult(
            gate="G4_containment", ok=True,
            metadata={
                "has_cavity_asset": has_cavity_asset,
                "intent_is_containment": intent_is_containment,
                "applicable": False,
            },
        )
    findings = scan_container_relative_placements(code)
    if not findings:
        return GateResult(
            gate="G4_containment", ok=True,
            metadata={"applicable": True, "uses_place_inside": "place_inside" in code},
        )
    return GateResult(
        gate="G4_containment", ok=False,
        reason="hand_computed_placement_into_measured_cavity",
        remedy="\n".join(f.message for f in findings),
        metadata={
            "applicable": True,
            "violations": [
                {"line": f.line, "setter": f.setter} for f in findings
            ],
        },
    )


__all__ = [
    "GateResult",
    "run_g2_codegen_gate",
    "run_g3_phase5_gate",
    "run_g3_workspace_gate",
    "run_g4_containment_gate",
    "run_g5_commit_gate",
]
