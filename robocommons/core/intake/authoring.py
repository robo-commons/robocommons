"""The request, result and agent protocol shared by every authoring provider.

A caller writes::

    request = AuthoringRequest(prompt="sort blocks by color", domain="blocks")
    agent = build_authoring_agent(provider="claude_cli")
    result = await agent.author(request)

and never touches provider-specific code. ``build_authoring_agent`` lives in
:mod:`robocommons.authoring.factory`. One agent uses one provider end to end;
what is pluggable is which agent the caller builds.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Optional, Protocol, runtime_checkable

if TYPE_CHECKING:
    from robocommons.core.session.event_loop import EventSink


@dataclass
class AuthoringRequest:
    """One authoring task: the prompt and the context the agent needs to
    produce a TaskProposal."""

    prompt: str
    """The natural-language task description (user-supplied or test-case prompt)."""

    domain: str = "blocks"
    """Domain name under ``robocommons/domains`` (e.g. ``blocks``,
    ``kitchen``). Selects the asset registry and example corpus."""

    modification: Optional[str] = None
    """When set, the agent revises ``parent_proposal`` according to this
    text and returns the revised proposal."""

    parent_proposal: Optional[dict] = None
    """Required when ``modification`` is set. The base TaskProposal JSON
    to mutate."""

    intent: Optional[str] = None
    """Optional hint for the agent: ``TWEAK``, ``EXTEND``, ``PIVOT`` or
    ``FRESH``. The Claude adapter defaults a modification to ``TWEAK``."""

    session_id: Optional[str] = None
    """Session id to resume. Providers that support resuming carry state
    across calls with it."""

    max_turns: int = 20
    """Cap on the agent's exploration budget."""

    subprocess_timeout_s: Optional[float] = None
    """Wall-clock limit in seconds on the provider subprocess. ``None`` uses
    the adapter's default (env ``CODEGEN_TIMEOUT_S``, 500 s). Set it lower
    when the caller has less time left."""

    extra: dict = field(default_factory=dict)
    """Provider-specific options, such as ``task_plan`` for the Claude
    adapter. Document new keys in the adapter's docstring."""

    event_sink: Optional["EventSink"] = None
    """Receives typed ``AuthoringEvent``s (``StageBegin``, ``StageEnd``,
    ``ToolCallEvent``, ``ToolResultEvent``) from the adapter. With ``None``
    the only telemetry is stderr. Sink exceptions are swallowed."""


@dataclass
class AuthoringResult:
    """The agent's output and provider metadata.

    ``task_schema`` and ``code`` go on to validation; the other fields are
    telemetry.
    """

    ok: bool
    """True if the agent returned a parseable TaskProposal + code."""

    task_schema: dict = field(default_factory=dict)
    """Parsed TaskProposal JSON (task_name, task_description,
    language_instruction, assets_used, goal_conditions, initial_state, etc)."""

    code: str = ""
    """Generated task source; a pending explicit checkpoint may retain code with ok=False."""

    goal_state_code: str = ""
    """Goal-state code, when the provider returns it separately from
    ``code``."""

    error: Optional[str] = None
    """When ok=False, a human-readable error string for telemetry."""

    elapsed_s: float = 0.0
    """Wall-clock time for the authoring call."""

    cost_usd: float = 0.0
    """Cost at API rates. Under subscription auth nothing is billed, but
    this still serves as the budget signal."""

    provider: str = ""
    """Which adapter authored this — 'claude_cli' | etc."""

    session_id: str = ""
    """The provider's session id, for resuming or forking the session."""

    tool_calls: list[dict] = field(default_factory=list)
    """Tool calls the agent made, if the provider reports them."""

    candidate_handoff: dict = field(default_factory=dict)
    """Explicit immutable checkpoint selection and pending/invalid validation status."""

    raw_output: dict = field(default_factory=dict)
    """Provider-specific extras, such as ``provider_metrics`` and timeout
    salvage flags."""


@runtime_checkable
class AuthoringAgent(Protocol):
    """One authoring path: prompt → TaskProposal + code.

    The Claude implementation is
    :class:`robocommons.authoring.claude.agent.ClaudeCLIAuthoringAgent`;
    :func:`robocommons.authoring.factory.build_authoring_agent` picks one.

    Implementations must:
      - Be safe to instantiate without external state (lazy-init MCP
        connections, API clients, etc. inside ``author()``).
      - Respect ``request.max_turns``.
      - Return an ``AuthoringResult`` with ``ok=False`` + ``error`` on
        failure rather than raising (orchestrator-friendly).
      - Set ``result.provider`` to identify which adapter answered.

    Implementations may:
      - Stream telemetry to stderr via ``[authoring][...]`` markers.
      - Expose provider-specific config via ``request.extra``.
    """

    async def author(self, request: AuthoringRequest) -> AuthoringResult:
        """Author a task per the request. Returns the result regardless of success."""
        ...


__all__ = [
    "AuthoringRequest",
    "AuthoringResult",
    "AuthoringAgent",
]
