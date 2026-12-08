"""Typed authoring events and the sinks that collect them.

The orchestrator installs a :class:`CollectingEventSink` for each run and
writes its events to the bundle's ``events/stream.jsonl``. Code that has no
``AuthoringRequest`` emits through the context-variable sink with
:func:`emit_event`, which does nothing when no sink is set. The stderr
telemetry lines remain the human-readable channel.
"""
from __future__ import annotations

import asyncio
from contextlib import suppress
import contextvars
import time
from dataclasses import dataclass, field, replace as _dc_replace
from typing import Any, Dict, Optional, Protocol, Union, runtime_checkable


# Sink for code that has no AuthoringRequest. Set at the authoring boundary and
# restored after, so it matches request.event_sink; each asyncio task sees its
# own value. None makes emit_event a no-op.

_CURRENT_EVENT_SINK: "contextvars.ContextVar[Optional[Any]]" = (
    contextvars.ContextVar("_CURRENT_EVENT_SINK", default=None)
)


def get_current_event_sink() -> Optional[Any]:
    """Return the EventSink set for the current context, or None."""
    return _CURRENT_EVENT_SINK.get()


def set_current_event_sink(sink: Optional[Any]) -> contextvars.Token:
    """Set the current sink and return a token.

    Pass the token to :func:`reset_current_event_sink` when done (or run
    inside ``contextvars.copy_context().run``), or later calls keep emitting
    into this sink."""
    return _CURRENT_EVENT_SINK.set(sink)


def reset_current_event_sink(token: contextvars.Token) -> None:
    """Restore the prior sink reference. Pair with set_current_event_sink."""
    _CURRENT_EVENT_SINK.reset(token)

# ---------------------------------------------------------------------------
# Recursion guard; the authoring loop never nests many sub-agents.
# ---------------------------------------------------------------------------
MAX_AUTHORING_DEPTH = 12


# ===========================================================================
# Event types
# ===========================================================================


@dataclass(frozen=True)
class AuthoringEvent:
    """Base class for authoring events; emit one of the subclasses."""

    timestamp: float = field(default_factory=time.time)


@dataclass(frozen=True)
class SessionStart(AuthoringEvent):
    """Authoring session began. Emitted before any provider call."""

    session_id: str = ""
    provider: str = ""
    domain: str = ""
    task_name: Optional[str] = None


@dataclass(frozen=True)
class StageBegin(AuthoringEvent):
    """A pipeline stage started. ``stage`` names it, e.g.
    ``"orchestrator.code_author"``, ``"claude_cli_author"`` or a stage's
    ``provider_name``."""

    stage: str = ""
    model: Optional[str] = None
    effort: Optional[str] = None


@dataclass(frozen=True)
class StageEnd(AuthoringEvent):
    """A pipeline stage ended. ``elapsed_s`` left at 0 is filled from the
    matching :class:`StageBegin`."""

    stage: str = ""
    ok: bool = True
    elapsed_s: float = 0.0
    tokens: Optional[int] = None
    error: Optional[str] = None


@dataclass(frozen=True)
class ToolCallEvent(AuthoringEvent):
    """A tool was called, whichever provider made the call."""

    tool_name: str = ""
    args_chars: int = 0


@dataclass(frozen=True)
class ToolResultEvent(AuthoringEvent):
    """A tool returned, whichever provider made the call."""

    tool_name: str = ""
    ok: bool = True
    error: Optional[str] = None


@dataclass(frozen=True)
class HydrationEvent(AuthoringEvent):
    """A hydration tier added context to a prompt. ``tier`` is the tier
    number, ``site`` where it ran (e.g. ``"codegen"``), ``chars`` the number
    of characters added."""

    tier: int = 0
    site: str = ""
    fires: int = 1
    chars: int = 0



@dataclass(frozen=True)
class VerdictEvent(AuthoringEvent):
    """A validation phase finished. ``verdict`` is ``"pass"``,
    ``"fail_recoverable"`` or ``"infra_blocked"`` (an environment error)."""

    phase: str = ""
    verdict: str = "pass"
    score: Optional[int] = None
    elapsed_s: float = 0.0



@dataclass(frozen=True)
class DescriptorActivated(AuthoringEvent):
    """A framework descriptor was activated for this run.

    Records in the run bundle where the descriptor came from. ``source`` is
    ``"cached"`` (a persisted descriptor file) or ``"generated"`` (crawled
    now). ``evidence`` names the persisted file, or for a generated
    descriptor which constructors and data sources the crawl chose."""

    framework: str = ""
    spec: str = ""
    source: str = ""            # "cached" | "generated"
    evidence: str = ""


@dataclass(frozen=True)
class DoneEvent(AuthoringEvent):
    """The authoring session ended. Sinks may close after this event."""

    ok: bool = False
    version_id: Optional[str] = None
    elapsed_s: float = 0.0
    error: Optional[str] = None


@dataclass(frozen=True)
class GateDecisionEvent(AuthoringEvent):
    """A human-review gate was resolved.

    ``gate`` and ``outcome`` are the ``.value`` strings of ``GateName`` and
    ``GateOutcome``, so every sink serializes them the same way. Emitted by
    ``MultiGateRouter.run_gate``. Only the plan-review gate (``G1_PRE_AUTHOR``)
    runs while the orchestrator's sink is installed, so it is the only gate
    in the bundle's ``stream.jsonl``. ``G4_POST_COMMIT`` runs after the bundle
    is written and appears only in stderr telemetry."""

    gate: str = ""
    outcome: str = ""
    session_id: str = ""


# All event types, for type checking.
AuthoringEventUnion = Union[
    SessionStart,
    StageBegin,
    StageEnd,
    ToolCallEvent,
    ToolResultEvent,
    HydrationEvent,
    VerdictEvent,
    DescriptorActivated,
    DoneEvent,
    GateDecisionEvent,
]


# ===========================================================================
# Sinks
# ===========================================================================


@runtime_checkable
class EventSink(Protocol):
    """What an event consumer implements.

    ``emit`` is async and should not block. It may be called from any task
    or thread once the event loop is running."""

    async def emit(self, event: AuthoringEvent) -> None:
        ...



class CollectingEventSink:
    """Keeps every event as a dict in ``self.events``.

    ``SandboxedOrchestrator`` installs one per run with
    :func:`set_current_event_sink`, so every :func:`emit_event` in
    authoring and validation lands here. ``.events`` becomes
    ``BundleInputs.event_log``, which the bundle writes to
    ``events/stream.jsonl``.

    Each entry is ``{"event": <class name>, <dataclass fields...>}`` with
    None, empty-string and empty-tuple fields left out.
    """

    def __init__(self) -> None:
        self.events: list[Dict[str, Any]] = []

    async def emit(self, event: AuthoringEvent) -> None:
        entry: Dict[str, Any] = {"event": type(event).__name__}
        for fname in getattr(event, "__dataclass_fields__", {}):
            val = getattr(event, fname, None)
            if val is None or val == "" or val == ():
                continue
            entry[fname] = val
        self.events.append(entry)


# ===========================================================================
# Emit functions
# ===========================================================================


# StageBegin times, for filling in StageEnd.elapsed_s when the caller left it at 0.
# Last-begin-wins per (asyncio task, stage), so a nested StageBegin of
# the same stage reports only the inner span; cleared at _STAGE_SPAN_CAP.
# Upgrade: carry a span id on the events.
_STAGE_SPANS: Dict[Any, float] = {}
_STAGE_SPAN_CAP = 512


def _stage_span_key(stage: str) -> Any:
    try:
        task = asyncio.current_task()
    except RuntimeError:  # no running loop (emit_event_sync fallback)
        task = None
    return (id(task) if task is not None else 0, stage)


def _stamp_stage_elapsed(event: AuthoringEvent) -> AuthoringEvent:
    """Record StageBegin time; fill StageEnd.elapsed_s when the caller left
    it at the 0.0 default. Returns the event to emit."""
    if isinstance(event, StageBegin):
        if len(_STAGE_SPANS) >= _STAGE_SPAN_CAP:
            _STAGE_SPANS.clear()
        _STAGE_SPANS[_stage_span_key(event.stage)] = time.monotonic()
        return event
    if isinstance(event, StageEnd):
        t0 = _STAGE_SPANS.pop(_stage_span_key(event.stage), None)
        if t0 is not None and not event.elapsed_s:
            return _dc_replace(event, elapsed_s=time.monotonic() - t0)
    return event


async def emit_event(event: AuthoringEvent) -> None:
    """Emit to the sink set with :func:`set_current_event_sink`.

    For code without an ``AuthoringRequest``, such as the orchestrator
    stages and validation. Does nothing when no sink is set. Sink errors
    are swallowed.
    """
    event = _stamp_stage_elapsed(event)
    sink = _CURRENT_EVENT_SINK.get()
    if sink is None:
        return
    with suppress(Exception):  # a buggy sink must not break the caller
        await sink.emit(event)


def emit_event_sync(event: AuthoringEvent) -> None:
    """Synchronous :func:`emit_event`, for code that is not async.

    With a running event loop, schedules the emit as a task and returns
    without waiting. Otherwise runs it to completion on the current loop.
    Errors, including having no usable loop, are swallowed and the event is
    lost. Async code should use :func:`emit_event`.
    """
    event = _stamp_stage_elapsed(event)
    sink = _CURRENT_EVENT_SINK.get()
    if sink is None:
        return
    with suppress(Exception):
        try:
            loop = asyncio.get_running_loop()
        except RuntimeError:
            asyncio.run(sink.emit(event))
        else:
            loop.create_task(sink.emit(event))


async def emit_to_sink(request: Any, event: AuthoringEvent) -> None:
    """Emit ``event`` to ``request.event_sink``; do nothing if it is None.

    Authoring adapters call this at points such as ``StageBegin`` and
    ``StageEnd``. Sink errors are swallowed so a faulty consumer cannot break
    authoring.
    """
    event = _stamp_stage_elapsed(event)
    sink = getattr(request, "event_sink", None)
    if sink is None:
        return
    with suppress(Exception):  # a buggy sink must not break authoring
        await sink.emit(event)



__all__ = [
    "emit_to_sink",
    "emit_event",
    "emit_event_sync",
    "get_current_event_sink",
    "set_current_event_sink",
    "reset_current_event_sink",
    # Event types
    "AuthoringEvent",
    "AuthoringEventUnion",
    "SessionStart",
    "StageBegin",
    "StageEnd",
    "ToolCallEvent",
    "ToolResultEvent",
    "HydrationEvent",
    "VerdictEvent",
    "DescriptorActivated",
    "DoneEvent",
    "GateDecisionEvent",
    # Sinks
    "EventSink",
    "CollectingEventSink",
]
