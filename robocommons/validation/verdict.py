"""Typed verdict for a ValidationOutcome, so failure modes stay distinguishable.

Deterministic rules, no model in the loop:

  PASS              every phase ok
  FAIL_RECOVERABLE  default for a failure; another attempt could converge
  INFRA_BLOCKED     environment error (e.g. a missing sandbox dependency)
  FAIL_LOUD         no phase ran, a timeout, a sandbox oom/cpu/exec/parse
                    error, or measured infeasibility; retrying will not help
"""
from __future__ import annotations

import enum
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from robocommons.validation.pipeline import ValidationOutcome


class Verdict(str, enum.Enum):
    """How a validation run ended."""

    PASS = "pass"
    FAIL_RECOVERABLE = "fail_recoverable"
    INFRA_BLOCKED = "infra_blocked"  # environment, not the task
    FAIL_LOUD = "fail_loud"


# Error kinds that retrying with the same agent and tools cannot fix.
_FAIL_LOUD_KINDS = frozenset({
    "phase_timeout",
    "fix_timeout",
    # Sandbox error kinds (from robocommons.core.sandbox.SandboxResult.error_kind):
    "oom",
    "cpu_limit",
    "exec_error",
    "parse_error",
})


def classify_outcome(outcome: "ValidationOutcome") -> Verdict:
    """Classify a finished ValidationOutcome from ``ok`` and the last phase's error.

    Pure. Ambiguous failures default to FAIL_RECOVERABLE rather than mislabel
    a transient failure as structural.
    """
    if outcome.ok:
        return Verdict.PASS
    # The last phase result is the one that failed.
    if not outcome.phases:
        # No phase ran: a startup or config failure.
        return Verdict.FAIL_LOUD
    last = outcome.phases[-1]
    err_kind_value = getattr(last.error_kind, "value", str(last.error_kind))
    if err_kind_value in _FAIL_LOUD_KINDS:
        return Verdict.FAIL_LOUD
    # The probe's own error_kind can be structural (e.g. oom) even when the
    # phase reports a generic runtime error.
    raw_probe = getattr(last, "raw_probe", None) or {}
    probe_kind = raw_probe.get("error_kind") if isinstance(raw_probe, dict) else None
    if probe_kind in _FAIL_LOUD_KINDS:
        return Verdict.FAIL_LOUD
    # Measured infeasibility is terminal: a retry re-derives the same physics.
    # Match only that name; UnreachableLayoutError stays recoverable so the
    # author can re-lay out. Do not broaden to "Infeasib".
    _blob = f"{getattr(last, 'error', '') or ''}\n{getattr(last, 'trace', '') or ''}"
    if "measured_infeasible" in _blob or "MeasuredInfeasibilityError" in _blob:
        return Verdict.FAIL_LOUD
    # An environment error is not the task's fault; no code edit can fix it.
    if err_kind_value == "environment_error":
        return Verdict.INFRA_BLOCKED
    return Verdict.FAIL_RECOVERABLE


__all__ = ["Verdict", "classify_outcome"]
