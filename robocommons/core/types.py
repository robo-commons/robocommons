"""Plain dataclasses and enums shared across the core: sessions and tool results.

This module imports only the standard library, so any adapter can import it
and it imports nothing back. :func:`to_jsonable` turns any of these types
into JSON-safe values.
"""
from __future__ import annotations

import time
from dataclasses import asdict, dataclass, field, is_dataclass
from enum import Enum
from typing import Any, Optional


@dataclass
class ConversationContext:
    """The original proposal plus the ordered list of modifications made to it.

    Keeping the original lets a reference like "the first task" resolve to
    ``original_proposal`` however many modifications have stacked.
    """

    original_proposal: dict = field(default_factory=dict)
    """The base proposal captured at session start. Not modified afterwards."""

    original_user_prompt: str = ""
    """Verbatim user input that produced ``original_proposal``."""

    modification_history: list[dict] = field(default_factory=list)
    """Each entry: {request, intent, version, schema_revisor_output,
    code_hash, ts}. Append only."""

    current_version: int = 0
    """Monotonically increasing version counter."""


@dataclass
class ToolResult:
    """Result of a tool call.

    ``ok`` says whether it succeeded. Failures set ``error`` and optionally
    ``diagnostics``. ``snapshot`` is a base64 PNG, set only on failure.
    """

    ok: bool
    data: Any = None
    error: Optional[str] = None
    diagnostics: dict = field(default_factory=dict)
    snapshot: Optional[str] = None
    elapsed_ms: float = 0.0


@dataclass
class Session:
    """An in-memory session: its conversation and its event list.

    :class:`robocommons.core.session.session_store.PersistentSession` adds
    the on-disk copy under ``~/.<framework>/sessions/<id>/``.
    """

    session_id: str
    parent_session_id: Optional[str] = None
    branch_name: Optional[str] = None
    domain: str = ""
    conversation: Optional[ConversationContext] = None
    events: list[dict] = field(default_factory=list)
    created_at: float = field(default_factory=time.time)

    def append_event(self, event: dict) -> None:
        e = dict(event)
        e.setdefault("ts", time.time())
        self.events.append(e)

    def to_manifest(self) -> dict:
        """The fields written to ``manifest.json``: id, parent, branch, domain,
        creation time."""
        return {
            "session_id": self.session_id,
            "parent_session_id": self.parent_session_id,
            "branch_name": self.branch_name,
            "domain": self.domain,
            "created_at": self.created_at,
        }


def _coerce(value: Any) -> Any:
    """Recursive coercion: dataclasses → dicts, enums → string values."""
    if is_dataclass(value):
        return {k: _coerce(v) for k, v in asdict(value).items()}
    if isinstance(value, Enum):
        return value.value
    if isinstance(value, dict):
        return {k: _coerce(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_coerce(v) for v in value]
    return value


def to_jsonable(value: Any) -> Any:
    return _coerce(value)


__all__ = [
    "ConversationContext",
    "ToolResult",
    "Session",
    "to_jsonable",
]
