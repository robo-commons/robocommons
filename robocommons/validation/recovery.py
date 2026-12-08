"""Names and telemetry for the recovery ladder, plus the REPLAN suppression gate.

Tiers:

    RETRY     telemetry name only; phase failures go straight to REPLAN.
    REPLAN    regenerate code from the same plan with the failure context,
              up to ``max_replans`` (when ``enable_replan`` is set).
    REASSIGN  not wired; would send a repeatedly failing phase to a
              different specialist.

Only ``should_suppress_replan`` affects control flow; the rest labels tiers
the caller has already chosen.
"""
from __future__ import annotations

from contextlib import suppress
import enum
import sys
from typing import Any, Tuple


class RecoveryStrategy(str, enum.Enum):
    """The named tiers of the recovery ladder.

    The author loop uses REPLAN only; RETRY and REASSIGN have no caller.
    """

    RETRY = "RETRY"
    REPLAN = "REPLAN"
    REASSIGN = "REASSIGN"


# Reason text per tier; a lookup, not a decision.
_TIER_REASONS = {
    RecoveryStrategy.RETRY: (
        "legacy telemetry only — validator failures now escalate to REPLAN"
    ),
    RecoveryStrategy.REPLAN: (
        "regenerate code from same plan with failure context"
    ),
    RecoveryStrategy.REASSIGN: (
        "route repeatedly-failing phase to a DIFFERENT specialist "
        "(extension point — not active)"
    ),
}


def classify_recovery_tier(
    tier: RecoveryStrategy,
    *,
    detail: str = "",
) -> Tuple[RecoveryStrategy, str]:
    """``(tier, reason)`` for the tier the caller is entering; ``detail`` is appended.

    Labels the caller's decision; does not change it.
    """
    reason = _TIER_REASONS.get(tier, "unknown recovery tier")
    if detail:
        reason = f"{reason}: {detail}"
    return tier, reason


def emit_recovery_marker(
    tier: RecoveryStrategy,
    attempt: int,
    max_attempts: int,
    reason: str,
) -> None:
    """Print one ``[recovery] tier=<T> attempt=<n>/<max> reason=<...>`` line to stderr."""
    print(
        f"[recovery] tier={tier.value} attempt={attempt}/{max_attempts} "
        f"reason={reason}",
        file=sys.stderr,
        flush=True,
    )


def note_recovery(
    tier: RecoveryStrategy,
    attempt: int,
    max_attempts: int,
    *,
    detail: str = "",
) -> None:
    """Classify and print one recovery marker for a tier transition. Never raises."""
    with suppress(Exception):
        _tier, reason = classify_recovery_tier(tier, detail=detail)
        emit_recovery_marker(_tier, attempt, max_attempts, reason)


# Failures new code cannot fix (the environment or the compute budget); the
# validator's own fix loop skips them too.
_NON_CODE_KINDS = frozenset({"environment_error", "phase_timeout"})


def _is_measured_infeasible(val_out: Any) -> bool:
    """True if the error or a failing phase reports measured infeasibility.

    That is, it names ``MeasuredInfeasibilityError`` or carries the runner's
    ``measured_infeasible`` prefix."""
    _blob = str(getattr(val_out, "error", "") or "")
    for e in (getattr(val_out, "timeline", {}) or {}).get("phases", []):
        if e.get("ok", True):
            continue
        _blob += f"\n{e.get('error') or ''}\n{e.get('trace') or ''}"
    # Match these names only: UnreachableLayoutError (a subclass) can be fixed
    # by a new layout, so a broader match such as "Infeasib" would wrongly stop it.
    return ("MeasuredInfeasibilityError" in _blob
            or "measured_infeasible" in _blob)


def should_suppress_replan(val_out: Any) -> bool:
    """True when REPLAN cannot help.

    That is a measured domain restriction, or every failing phase being an
    environment or timeout failure. Anything else is re-authorable, up to
    max_replans."""
    if _is_measured_infeasible(val_out):
        return True
    phases = (getattr(val_out, "timeline", {}) or {}).get("phases", [])
    failing = [e for e in phases if not e.get("ok", True)]
    return bool(failing) and all(
        str(e.get("error_kind") or "") in _NON_CODE_KINDS for e in failing
    )
