"""Validator stage: runs the six-phase validation pipeline on authored code and a plan.

Returns a JSON-safe ValidatorOutput (verdict, per-phase timeline, snapshot probes).
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, Optional

from robocommons.core.compiler.task_plan import TaskPlan
from robocommons.authoring.stages.base import register_stage


@dataclass(frozen=True)
class ValidatorInputs:
    plan: TaskPlan
    code: str
    cpu_seconds: int = 30
    wall_seconds: float = 60.0
    deadline_monotonic: Optional[float] = None
    """Absolute task deadline applied across sandbox phases. None = unbounded."""
    authored_schema: Optional[Dict[str, Any]] = None
    """The schema the author returned, the one ``validate_task_draft`` judged
    in the session. When set, it is bound to the plan
    (``bind_authored_schema_to_plan``) and validation judges it instead of
    ``plan.to_dict()``. The author's build can legitimately change the
    plan's assets, e.g. generated cubes in place of a native asset; judging
    against the plan would then fail on an asset the code never uses.
    None or empty judges ``plan.to_dict()``."""
    reuse_failed_since_epoch: Optional[float] = None
    """If set, a signed failure recorded since this epoch may be reused, for
    repair only; the outcome stays failed. None re-runs failures."""


@dataclass(frozen=True)
class ValidatorOutput:
    ok: bool
    verdict: str = ""
    phases_completed: int = 0
    phases_total: int = 0
    fix_attempts_used: int = 0
    elapsed_s: float = 0.0
    dispatcher_provider: str = ""
    """Always ``"single_shot"``; kept for telemetry."""
    timeline: Dict[str, Any] = field(default_factory=dict)
    error: Optional[str] = None
    snapshot_probes: Dict[str, Any] = field(default_factory=dict)
    """Measured phase probes surfaced for artifact snapshot writes."""
    final_code: str = ""
    """The exact code bytes that the validator accepted."""
    final_schema: Dict[str, Any] = field(default_factory=dict)
    """The schema ``final_code`` was judged against."""
    experiment: Dict[str, Any] = field(default_factory=dict)
    """Same measured failure projection and durable evidence links as the MCP validator."""


@dataclass
class ValidationStage:
    """Wraps the deterministic, single-shot six-phase validator."""

    provider_name: str = "subagent.validator.adapter"
    inputs_type: type = ValidatorInputs
    outputs_type: type = ValidatorOutput
    tools_scoped: tuple = ()
    deterministic: bool = False

    async def run(self, inputs: ValidatorInputs) -> ValidatorOutput:
        try:
            from robocommons.validation.pipeline import run_validation_pipeline
        except ImportError as exc:
            return ValidatorOutput(
                ok=False, error=f"validation_pipeline unimportable: {exc}",
            )

        dispatcher_provider = "single_shot"

        schema = (dict(inputs.authored_schema)
                  if inputs.authored_schema else inputs.plan.to_dict())
        if inputs.authored_schema:
            from robocommons.core.compiler.task_plan import bind_authored_schema_to_plan
            try:
                schema = bind_authored_schema_to_plan(
                    schema, inputs.plan.to_dict())
            except ValueError as exc:
                return ValidatorOutput(
                    ok=False, verdict="fail_recoverable", error=str(exc),
                    dispatcher_provider=dispatcher_provider,
                )

        try:
            outcome = await run_validation_pipeline(
                code=inputs.code,
                task_name=inputs.plan.task_name,
                schema=schema,
                # phases omitted: the default runs all six.
                cpu_seconds=inputs.cpu_seconds,
                wall_timeout_seconds=inputs.wall_seconds,
                deadline_monotonic=inputs.deadline_monotonic,
                reuse_failed_since_epoch=inputs.reuse_failed_since_epoch,
            )
        except Exception as exc:
            return ValidatorOutput(
                ok=False, error=f"{type(exc).__name__}: {exc}",
                dispatcher_provider=dispatcher_provider,
            )

        # phases is None when the pipeline exits before any phase runs.
        phases = outcome.phases or []
        timeline = {
            # True if phases 1-5 were replayed from a recorded passing draft
            # verdict and only the randomization phase ran live; False for a
            # full run.
            "draft_verdict_reused": any(
                (getattr(p, "raw_probe", None) or {}).get("reused_from_draft")
                for p in phases),
            "failure_evidence_reused": any(
                (p.raw_probe or {}).get("failure_evidence_reused") for p in phases),
            "phases": [
                {
                    "phase": p.phase.value,
                    "ok": p.ok,
                    "elapsed_s": p.elapsed_s,
                    **({key: p.raw_probe[key] for key in (
                        "failure_evidence_reused", "original_elapsed_s",
                        "measured_at_epoch", "current_execution_s")}
                       if (p.raw_probe or {}).get("failure_evidence_reused") else {}),
                    "error_kind": getattr(p.error_kind, "value", str(p.error_kind)),
                    # Error text for replanning; error_kind alone is too coarse.
                    "error": (p.error or "")[:400] or None,
                    # The trace locates the failing prop or line.
                    "trace": (getattr(p, "trace", "") or "")[:600] or None,
                    # attempts > 1 means the phase needed the fix loop.
                    "attempts": int(getattr(p, "attempts", 1) or 1),
                    # Structured terms (ungraspable:X, invisible:X, ...) name the failing prop.
                    "failed_conditions": list(
                        (getattr(p, "raw_probe", None) or {})
                        .get("failed_conditions") or []) or None,
                }
                for p in phases
            ],
        }
        # Probe payloads per phase, written by artifact_curator to snapshots/<name>.json.
        snapshot_probes: Dict[str, Any] = {}
        for p in phases:
            pname = p.phase.value
            raw = getattr(p, "raw_probe", None) or {}
            if pname == "phase1_compile" and raw:
                snapshot_probes["compile"] = raw
            elif pname == "phase3_runtime_reset" and raw:
                snapshot_probes["initial"] = raw
            elif pname == "phase5_success_check" and raw:
                snapshot_probes["goal"] = raw
            elif pname == "phase2_instantiate" and raw:
                snapshot_probes["instantiate"] = raw
            elif pname == "phase4_constraints" and raw:
                snapshot_probes["constraints"] = raw
            elif pname == "phase6_randomization" and raw:
                snapshot_probes["randomization"] = raw
        # With no phases, report the pipeline's own error.
        early_exit_error = None
        if not phases and not bool(outcome.ok):
            early_exit_error = getattr(outcome, "error", None) or (
                "validation_pipeline returned no phases; "
                "likely the task code failed to import or instantiate"
            )
        final_code = getattr(outcome, "final_code", "") or inputs.code
        final_schema = dict(getattr(outcome, "final_schema", {}) or schema)
        experiment = {}
        if not outcome.ok:
            from robocommons.validation.feedback import draft_review_evidence, validation_experiment
            evidence = draft_review_evidence(
                final_code, inputs.plan.task_name, final_schema, outcome, render=False)
            experiment = validation_experiment(
                outcome, evidence.get("candidate_packet"), evidence) or {}
        return ValidatorOutput(
            ok=bool(outcome.ok),
            verdict=str(outcome.verdict or ("pass" if outcome.ok else "fail")),
            phases_completed=len(phases),
            phases_total=len(phases),
            fix_attempts_used=getattr(outcome, "fix_attempts_used", 0) or 0,
            elapsed_s=getattr(outcome, "total_elapsed_s", 0.0) or 0.0,
            dispatcher_provider=dispatcher_provider,
            timeline=timeline,
            error=early_exit_error,
            snapshot_probes=snapshot_probes,
            final_code=final_code,
            final_schema=final_schema,
            experiment=experiment,
        )


def _make(**_kw: Any) -> ValidationStage:
    return ValidationStage()


register_stage("validator", "adapter", _make)


__all__ = ["ValidatorInputs", "ValidatorOutput", "ValidationStage"]


# Old name, kept for existing imports.
ValidatorSubagent = ValidationStage
__all__ += ['ValidatorSubagent']
