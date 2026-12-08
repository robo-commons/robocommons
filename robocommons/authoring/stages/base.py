"""Typed pipeline stage protocol, factory registration, and instrumented dispatch.

Pipeline orchestration composes stages conforming to :class:`TaskStage` (or its
synchronous adapter :class:`PythonStage`). :func:`register_stage` and
:func:`get_stage` bind ``subagent.<role>.<variant>`` keys in the authoring
provider registry, while :func:`dispatch_stage` validates declared input/output
types, emits ``StageBegin``/``StageEnd`` session telemetry, and wraps outcomes
into immutable :class:`StageResult` records.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable, Generic, Optional, Protocol, Tuple, TypeVar, runtime_checkable


I = TypeVar("I")
O = TypeVar("O")


@runtime_checkable
class TaskStage(Protocol[I, O]):
    """A typed pipeline stage with declared inputs, outputs and tool requirements.

    Tool metadata is descriptive, not an isolation boundary. Model researchers
    are separate Claude sessions with their own permissions and evidence."""

    provider_name: str
    """Registry key — convention ``subagent.<role>.<variant>``."""

    inputs_type: type
    """The dataclass / TypedDict / Pydantic class for declared inputs."""

    outputs_type: type
    """The dataclass / TypedDict / Pydantic class for declared outputs."""

    tools_scoped: Tuple[str, ...]
    """Declared MCP capabilities. Empty tuple = no MCP requirement.

    The typed Python dispatcher records this contract but does not create a
    security boundary. Claude specialists are restricted by their frontmatter
    and the primary session's allowlist.
    """

    deterministic: bool
    """True when the stage makes no model call; it may still do I/O.
    Descriptive only: nothing dispatches on it."""

    async def run(self, inputs: I) -> O:
        """Run the stage; dispatch_stage checks the input and output types."""
        ...


def register_stage(
    role: str,
    variant: str,
    factory: Callable[..., TaskStage],
    *,
    aliases: Tuple[str, ...] = (),
) -> str:
    """Register a stage factory in the existing authoring registry.

    Keep subagent.<role>.<variant> keys for persisted runs and external plugins;
    these keys identify Python stage wrappers, not model researcher sessions."""
    from robocommons.authoring.factory import register_authoring_agent
    name = f"subagent.{role}.{variant}".lower()
    register_authoring_agent(name, factory, aliases=tuple(
        f"subagent.{role}.{a}".lower() for a in aliases
    ))
    return name


def get_stage(role: str, variant: str, **kwargs: Any) -> TaskStage:
    """Resolve a stage by its persisted role and variant; unknown keys raise ValueError."""
    from robocommons.authoring.factory import build_authoring_agent
    name = f"subagent.{role}.{variant}".lower()
    return build_authoring_agent(provider=name, **kwargs)


@dataclass
class PythonStage(Generic[I, O]):
    """Adapt synchronous Python work to the async stage contract.

    Subclasses implement transform, which may do I/O."""

    provider_name: str
    inputs_type: type
    outputs_type: type
    tools_scoped: Tuple[str, ...] = ()
    deterministic: bool = True

    def transform(self, inputs: I) -> O:  # pragma: no cover - abstract
        """Implement the synchronous stage operation."""
        raise NotImplementedError("PythonStage.transform must be overridden")

    async def run(self, inputs: I) -> O:
        """Run the synchronous operation through the stage interface."""
        return self.transform(inputs)


@dataclass(frozen=True)
class StageResult(Generic[O]):
    """Typed output and per-call status, duration and provider identity."""

    ok: bool
    output: Optional[O]
    elapsed_s: float = 0.0
    error: Optional[str] = None
    provider_name: str = ""


async def dispatch_stage(
    subagent: TaskStage[I, O],
    inputs: I,
    *,
    validate_inputs: bool = True,
    validate_outputs: bool = True,
) -> StageResult[O]:
    """Run a typed stage and emit its begin/end events.

    Validate declared input and output types unless disabled. Exceptions become
    failed StageResults; elapsed_s measures this call, including awaited I/O."""
    import time
    from robocommons.core.session.event_loop import (
        StageBegin, StageEnd, emit_event,
    )

    # Reject inputs of the wrong type.
    if validate_inputs and not isinstance(inputs, subagent.inputs_type):
        return StageResult(
            ok=False, output=None, elapsed_s=0.0,
            error=(
                f"input type mismatch: expected {subagent.inputs_type.__name__}, "
                f"got {type(inputs).__name__}"
            ),
            provider_name=subagent.provider_name,
        )

    await emit_event(StageBegin(
        stage=subagent.provider_name,
        model=getattr(subagent, "model", None),
        effort=getattr(subagent, "effort", None),
    ))

    t0 = time.perf_counter()
    try:
        output = await subagent.run(inputs)
    except Exception as exc:
        elapsed = time.perf_counter() - t0
        err = f"{type(exc).__name__}: {exc}"
        await emit_event(StageEnd(
            stage=subagent.provider_name, ok=False,
            elapsed_s=elapsed, error=err,
        ))
        return StageResult(
            ok=False, output=None, elapsed_s=elapsed,
            error=err, provider_name=subagent.provider_name,
        )
    elapsed = time.perf_counter() - t0

    if validate_outputs and not isinstance(output, subagent.outputs_type):
        err = (
            f"output type mismatch: expected {subagent.outputs_type.__name__}, "
            f"got {type(output).__name__}"
        )
        await emit_event(StageEnd(
            stage=subagent.provider_name, ok=False,
            elapsed_s=elapsed, error=err,
        ))
        return StageResult(
            ok=False, output=None, elapsed_s=elapsed,
            error=err, provider_name=subagent.provider_name,
        )

    await emit_event(StageEnd(
        stage=subagent.provider_name, ok=True, elapsed_s=elapsed,
    ))
    return StageResult(
        ok=True, output=output, elapsed_s=elapsed,
        provider_name=subagent.provider_name,
    )


__all__ = [
    "TaskStage",
    "PythonStage",
    "StageResult",
    "register_stage",
    "get_stage",
    "dispatch_stage",
]


# Old names, kept for existing imports.
Subagent = TaskStage
DeterministicSubagent = PythonStage
SubagentResult = StageResult
register_subagent = register_stage
get_subagent = get_stage
dispatch_subagent = dispatch_stage
__all__ += ['Subagent', 'DeterministicSubagent', 'SubagentResult', 'register_subagent', 'get_subagent', 'dispatch_subagent']
