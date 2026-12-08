"""Preserve task language and validate explicitly supplied goal declarations."""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, Tuple

from robocommons.core.compiler.constraint_templates import list_kinds as list_goal_kinds
from robocommons.core.intake.manifest_expander import TaskRequest
from robocommons.core.intake.manifest_input import (
    ConstraintDecl,
    DomainManifest,
)
from robocommons.authoring.stages.base import PythonStage, register_stage


# ─── Inputs ─────────────────────────────────────────────────────────────────


@dataclass(frozen=True)
class TaskInterpreterInputs:
    """Inputs for one task-creation request, passed to dispatch_stage."""

    domain: DomainManifest
    """The domain manifest (assets and invariants). Not modified."""

    natural_language: str
    """The end-user's free-form task description."""

    pre_resolved_goals: Tuple[ConstraintDecl, ...] = ()
    """Optional pre-resolved goal decls, carried as explicit requirements."""

    metadata: Dict[str, Any] = field(default_factory=dict)
    """Free-form metadata, e.g. ``user_id`` or a ``steer_mode``; copied into
    the TaskRequest."""


# ─── Deterministic variant ──────────────────────────────────────────────────


@dataclass
class TaskInterpreterStage(
    PythonStage[TaskInterpreterInputs, TaskRequest]
):
    """Pass-through interpreter: returns the request text and pre-resolved goals unchanged.

    The orchestrator uses it on every run; the session author reads the
    natural-language request itself. Raises ValueError if a goal kind is not
    registered.
    """

    provider_name: str = "subagent.task_interpreter.deterministic"
    inputs_type: type = TaskInterpreterInputs
    outputs_type: type = TaskRequest
    tools_scoped: tuple = ()
    deterministic: bool = True

    def transform(self, inputs: TaskInterpreterInputs) -> TaskRequest:
        # Every goal kind must be registered.
        invalid = [
            d.kind for d in inputs.pre_resolved_goals
            if d.kind not in list_goal_kinds()
        ]
        if invalid:
            raise ValueError(
                f"DeterministicTaskInterpreter received pre_resolved_goals "
                f"with unregistered kinds: {invalid}. "
                f"Registered goal kinds: {list_goal_kinds()}. "
                f"Register custom goal constraints first via "
                f"``register_constraint_template``."
            )
        return TaskRequest(
            natural_language=inputs.natural_language,
            goal_decls=tuple(inputs.pre_resolved_goals),
            user_id=inputs.metadata.get("user_id"),
            metadata=dict(inputs.metadata),
        )


# ─── TaskStage registration ──────────────────────────────────────────────────


def _make_deterministic(**_kw: Any) -> TaskInterpreterStage:
    return TaskInterpreterStage()


register_stage("task_interpreter", "deterministic", _make_deterministic)


__all__ = [
    "TaskInterpreterInputs",
    "TaskInterpreterStage",
]


# Old name, kept for existing imports.
DeterministicTaskInterpreterSubagent = TaskInterpreterStage
__all__ += ['DeterministicTaskInterpreterSubagent']
