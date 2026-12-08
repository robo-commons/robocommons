"""Coordinate interpretation, model authoring, validation, repair and bundle export."""
from __future__ import annotations

from typing import Any, Optional

from robocommons.authoring.stages.base import dispatch_subagent, get_subagent

from robocommons.authoring.orchestrator.config import OrchestrationConfig, OrchestrationResult
from robocommons.authoring.orchestrator.failure_context import (
    _sanitize_phase_error,
    _summarize_validation_failure,
)
from robocommons.authoring.orchestrator.author_loop import _AuthorLoopMixin
from robocommons.authoring.orchestrator.best_of_n import _EnvelopeMixin
from robocommons.authoring.orchestrator.review_gates import _ReviewGatesMixin
from robocommons.authoring.orchestrator.steering import _SteeringMixin


class SandboxedOrchestrator(
    _EnvelopeMixin,
    _AuthorLoopMixin,
    _SteeringMixin,
    _ReviewGatesMixin,
):
    def __init__(
        self,
        config: Optional[OrchestrationConfig] = None,
        *,
        plan_gate: Optional[Any] = None,
    ) -> None:
        self.config = config or OrchestrationConfig()
        # Plan approver: None auto-approves; otherwise called with plan.to_dict(), it
        # returns a plan_mode dict or raises PlanGateStop. hitl_loop reassigns it per turn.
        self._plan_gate = plan_gate


__all__ = [
    "OrchestrationConfig", "OrchestrationResult", "SandboxedOrchestrator",
]
