"""OrchestrationConfig and OrchestrationResult dataclasses."""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, Optional

from robocommons.core.compiler.task_plan import TaskPlan
from robocommons.core.env import validation_gate_enabled


@dataclass
class OrchestrationConfig:
    provider: str = "claude_cli"
    auto_approve_plan: bool = True
    """Recorded as ``stage_outcomes["plan_mode"]["auto"]`` when no plan gate is
    installed. Without a gate the plan is approved either way."""
    codegen_best_of_n: Optional[int] = None
    """How many candidates to author; the best is kept. ``None`` reads the
    ``CODEGEN_BEST_OF_N`` setting (default 1). The HITL driver sets 1 so the
    plan gate prompts once per turn."""
    cpu_seconds: int = 600
    wall_seconds: float = 900.0
    """CPU and wall-clock limits in seconds for the validator sandbox. The wall
    limit is also capped by the time left before the task deadline."""
    max_turns: int = 80
    """Turn limit for the author session, as a backstop; the task deadline is
    what normally ends it."""
    lineage_root: Optional[str] = None
    enable_replan: bool = True
    """Return failed validation evidence to the primary author for repair."""
    max_replans: int = 3
    """Most repair rounds after the first attempt, all within the original
    task deadline.

    A ceiling, not a target: a repeated candidate or failure stops repair
    early. Zero rounds when ``mechanical_gate`` is off. Time for the final
    validation and export is reserved outside authoring.
    """
    steer_mode: str = "auto"
    """How a modify() turn combines with its parent: ``"auto"``, ``"add"`` or
    ``"replace"``.

    ``replace`` restarts the intent ledger from the modification, so the new
    text alone describes the task. ``auto`` and ``add`` append the
    modification to the ledger; ``add`` is also passed to the task
    interpreter in its metadata. Only used by modify()."""
    mechanical_gate: bool = field(default_factory=lambda: validation_gate_enabled("mechanical", True))
    """Require the validator to pass for acceptance (``MECHANICAL_GATE``
    setting, default on). Off keeps the diagnostics without certifying them
    and runs no repair rounds."""
    semantic_gate: bool = field(default_factory=lambda: validation_gate_enabled("semantic", False))
    """Run the independent semantic review after export, repair what it
    blocks, and require it to pass for acceptance (``SEMANTIC_GATE`` setting,
    default off)."""
    max_semantic_repairs: int = 3
    """Most semantic repair rounds; a ceiling, not a target.

    Repairs share one ``TASK_WALL_CAP`` budget, not counting review time.
    After the first repair, another runs only if the review reports
    progress.
    """

    def acceptance(self, result) -> dict:
        """The acceptance decision for ``result`` under this config, with its inputs.

        Accepted needs a run dir, code or a passing result, a complete bundle,
        and a pass from each enabled gate.
        """
        return {
            "mechanical_gate": self.mechanical_gate, "semantic_gate": self.semantic_gate,
            "mechanical_passed": result.mechanical_passed,
            "semantic_passed": result.semantic_passed,
            "artifact_complete": result.artifact_complete,
            "accepted": bool(result.run_dir and (result.code or result.ok)
                             and result.artifact_complete
                             and (not self.mechanical_gate or result.ok)
                             and (not self.semantic_gate or result.semantic_passed)),
        }


@dataclass
class OrchestrationResult:
    ok: bool
    stage_failed: Optional[str] = None
    plan: Optional[TaskPlan] = None
    code: str = ""
    task_schema: Dict[str, Any] = field(default_factory=dict)
    """The schema that was validated with ``code``; ``plan`` keeps the authoring
    context."""
    run_id: str = ""
    run_dir: str = ""
    version_id: str = ""
    session_dir: str = ""
    """Name of the session folder holding this bundle, under the sessions root.
    Created once per session and reused by every steering turn, so one
    conversation's versions share a folder. '' if the run failed before a
    bundle was written."""
    error: Optional[str] = None
    stage_outcomes: Dict[str, Any] = field(default_factory=dict)
    arbitration: Optional[Dict[str, Any]] = None
    """How a disagreement between the validator and the visual review was
    resolved: ``{"final_verdict", "reason", "agree"}``. The validator still
    decides ``ok``. Copied from ``stage_outcomes["arbitration"]``; None when
    that is unset."""
    review_flag: Optional[str] = None
    """Independent review status: ``review_not_requested``, ``review_pending``,
    ``review_pass``, ``review_block`` or ``review_unverified``.

    Export and the validator's verdict do not depend on review. ``ok``
    requires validation and a complete bundle; semantic acceptance also
    requires the review. Findings and timings are in
    ``stage_outcomes["post_export_review"]``.
    """

    @property
    def mechanical_passed(self) -> bool:
        """The validator's verdict, unaffected by later export or intent failures."""
        return bool((self.stage_outcomes.get("validator") or {}).get("ok", self.ok))

    @property
    def artifact_complete(self) -> bool:
        curator = self.stage_outcomes.get("artifact_curator") or {}
        comp = curator.get("completeness") or {}
        return bool(curator.get("ok") and comp
                    and comp.get("missing") == []
                    and comp.get("n_required", 0) > 0
                    and comp.get("n_present") == comp.get("n_required"))

    @property
    def semantic_passed(self) -> bool:
        review = self.stage_outcomes.get("post_export_review") or {}
        return review.get("semantic_passed") is True or review.get("semantic_accepted") is True

    @property
    def semantic_accepted(self) -> bool:
        """True when validation passed and a completed review accepted the task."""
        return self.ok and (self.stage_outcomes.get("post_export_review") or {}).get(
            "semantic_accepted") is True
