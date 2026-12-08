"""Validation pipeline data model: phase and error enums, results, diagnostic digests, default hooks."""
from __future__ import annotations

from contextlib import suppress
import dataclasses
import enum
import logging
import uuid
from typing import Any, Dict, List, Optional

from robocommons.core.hooks import default_hook_registry
from robocommons.core.hooks.registry import (
    args_budget_check_hook,
    mujoco_env_teardown_hook,
)

from robocommons.core.session.telemetry import emit_raw as _emit
logger = logging.getLogger("robocommons.validation.pipeline")  # same logger as pipeline.py


def _short_id() -> str:
    return uuid.uuid4().hex[:8]

def _one_line(text: Optional[str], max_chars: int = 240) -> str:
    """``text`` collapsed to one line of at most ``max_chars``, for telemetry."""
    if not text:
        return ""
    collapsed = " ".join(str(text).split())
    if len(collapsed) <= max_chars:
        return collapsed
    return collapsed[: max_chars - 3] + "..."

def _p5_prop_digest(probe: Dict[str, Any]) -> str:
    """Summary of the props at the goal, for a phase 5 probe whose success check was false.

    Covers tilt, settling, supports and placement flags of up to 8 props, plus
    measured residuals for the false relations."""
    props = (probe or {}).get("props_at_goal") or {}
    parts = [f"goal_hook_called={(probe or {}).get('goal_hook_called')}"]
    for name, snap in list(props.items())[:8]:
        if not isinstance(snap, dict):
            continue
        tilt = snap.get("tilt_deg")
        settled = snap.get("stably_settled")
        partners = ((snap.get("contacts") or {}).get("partners")) or []
        tilt_s = f"tilt={float(tilt):.1f}" if isinstance(tilt, (int, float)) else ""
        # tilt is measured from the nearest stable or placed rest pose, so a prop
        # on its side can read 0.0; also show the up-axis change since t0 and the
        # commanded change.
        udt0 = snap.get("up_delta_vs_t0")
        cdt0 = snap.get("commanded_up_delta")
        udt0_s = (f" up_dt0={float(udt0):.1f}"
                  if isinstance(udt0, (int, float)) else "")
        cdt0_s = (f" cmd_dt0={float(cdt0):.1f}"
                  if isinstance(cdt0, (int, float)) else "")
        flags = snap.get("placement_flags") or []
        flags_s = f" flags={flags}" if flags else ""
        parts.append(
            f"{name}[{tilt_s}{udt0_s}{cdt0_s} settled={settled} "
            f"on={sorted(set(partners))[:2]}{flags_s}]"
        )
    base = " ".join(parts)[:600]
    res_lines = _p5_false_relation_residuals(probe, props)
    return base + (" | " + " ; ".join(res_lines) if res_lines else "")

def _v3(v) -> str:
    return "[" + ",".join(f"{float(x):.3f}" for x in v) + "]"

def _p5_false_relation_residuals(probe, props) -> List[str]:
    """Measured geometry for each false relation, so the fixer can see which axis is off.

    ``inside``: per-axis d + r - half (positive = outside by that much; z has no
    r term, as in is_inside). ``on``: height above the support top. Rows with
    missing data are skipped.
    First 4 false keys, ~220 chars each."""
    lines: List[str] = []
    try:
        rcd = (probe or {}).get("raw_check_detail") or {}
        keys = sorted(k for k, v in rcd.items() if v is False)[:4]
    except Exception:
        return lines
    for key in keys:
        try:
            kind, _, rest = key.partition(":")
            p_name, _, c_name = rest.partition("->")
            snap = props.get(p_name) or {}
            pos = snap.get("pos")
            if not isinstance(pos, (list, tuple)) or len(pos) < 3:
                continue
            c = props.get(c_name) or {}
            if kind == "inside":
                cav = c.get("cavity") or {}
                ctr, half = cav.get("center"), cav.get("half_extents")
                if not ctr or not half:
                    lines.append(f"{key}: container cavity unmeasured at goal")
                    continue
                r = float(snap.get("footprint_radius") or 0.0)
                d = [abs(float(pos[i]) - float(ctr[i])) for i in range(3)]
                res = (d[0] + r - float(half[0]), d[1] + r - float(half[1]),
                       d[2] - float(half[2]))
                lines.append(
                    f"{key}: pos={_v3(pos)} cavity center={_v3(ctr)} "
                    f"half={_v3(half)} r={r:.3f} resid(d+r-half, +=outside)="
                    f"[x{res[0]:+.3f} y{res[1]:+.3f} z{res[2]:+.3f}]"[:220])
            elif kind == "on" and c.get("aabb"):
                top = float(c["aabb"][1][2])
                lines.append(
                    f"{key}: pos={_v3(pos)} support top_z={top:.3f} "
                    f"dz={float(pos[2]) - top:+.3f}"[:220])
        except Exception:
            continue  # telemetry — a malformed row never drops its siblings
    return lines



def _trace_tail(trace: Optional[str]) -> str:
    """Extract the most useful traceback line for telemetry (usually exception)."""
    if not trace:
        return ""
    lines = [ln.strip() for ln in str(trace).splitlines() if ln.strip()]
    if not lines:
        return ""
    return lines[-1]

# Default hooks, registered once: a tool-input size check before each tool, and
# teardown of a leaked MuJoCo env after a failed tool.
_DEFAULT_HOOKS_REGISTERED = False

def _register_default_hooks() -> None:
    global _DEFAULT_HOOKS_REGISTERED
    if _DEFAULT_HOOKS_REGISTERED:
        return
    try:
        default_hook_registry.register_pre(args_budget_check_hook)
        default_hook_registry.register_post_failure(mujoco_env_teardown_hook)
        # User hooks from the hooks dir load here too.
        with suppress(Exception):  # user hooks are optional; never block registration
            from robocommons.core.hooks import load_user_hooks
            load_user_hooks(default_hook_registry)
        _DEFAULT_HOOKS_REGISTERED = True
        counts = default_hook_registry.counts()
        _emit(
            f"[hook] registered=args_budget_check,mujoco_env_teardown "
            f"pre={counts['pre']} post_failure={counts['post_failure']}"
        )
    except Exception as exc:  # pragma: no cover — registration is best-effort
        logger.warning("default hook registration failed: %s", exc)

class PhaseId(str, enum.Enum):
    P1_COMPILE = "phase1_compile"
    P2_INSTANTIATE = "phase2_instantiate"
    P3_RUNTIME_RESET = "phase3_runtime_reset"
    P4_CONSTRAINTS = "phase4_constraints"
    P5_SUCCESS_CHECK = "phase5_success_check"
    P6_RANDOMIZATION = "phase6_randomization"

# Failure categories the fix dispatcher routes on.
class ErrorKind(str, enum.Enum):
    SYNTAX = "syntax"
    FORBIDDEN_PATTERN = "forbidden_pattern"
    API_SIGNATURE = "api_signature"
    INSTANTIATE_ERROR = "instantiate_error"
    ENVIRONMENT_ERROR = "environment_error"  # missing dependency/native measurement support — not task code
    PLACEMENT_ERROR = "placement_error"
    PHYSICS_INSTABILITY = "physics_instability"
    RUNTIME_ERROR = "runtime_error"
    GEOMETRIC_BOUNDS = "geometric_bounds"
    CSP_COLLISION = "csp_collision"
    PREDICATE_FALSE = "predicate_false_at_goal"
    PREDICATE_RELATIONALITY = "predicate_relationality"
    ADVERSARIAL_WEAK = "adversarial_weak"
    RANDOMIZATION_DETERMINISTIC = "randomization_deterministic"
    SUBGOAL_INVARIANT = "subgoal_invariant"
    PHASE_TIMEOUT = "phase_timeout"
    FIX_TIMEOUT = "fix_timeout"
    FIX_TRANSPORT = "fix_transport"  # subprocess/stdin/API failure in the fixer, not a code bug
    UNKNOWN = "unknown"

@dataclasses.dataclass
class PhaseResult:
    phase: PhaseId
    ok: bool
    error_kind: ErrorKind
    error: Optional[str] = None
    trace: Optional[str] = None
    elapsed_s: float = 0.0
    attempts: int = 1
    raw_probe: Optional[Dict[str, Any]] = None

@dataclasses.dataclass
class ValidationOutcome:
    ok: bool
    phases: List[PhaseResult] = dataclasses.field(default_factory=list)
    final_code: str = ""
    final_schema: Dict[str, Any] = dataclasses.field(default_factory=dict)
    total_elapsed_s: float = 0.0
    fix_attempts_used: int = 0
    failed_at: Optional[PhaseId] = None
    correlation_id: str = ""

    # Typed verdict (robocommons.validation.verdict), set by run_validation_pipeline.
    verdict: str = ""
