"""The framework-agnostic core: scene, placement, IR, validation gates and session plumbing.

Nothing under ``robocommons.core`` imports an LLM SDK. Adapters such as
``robocommons.tools`` import from the core, never the reverse. This package
re-exports the plain types from :mod:`robocommons.core.types`.
"""
from robocommons.core.types import (
    ConversationContext,
    Session,
    ToolResult,
    to_jsonable,
)

__all__ = [
    "ConversationContext",
    "Session",
    "ToolResult",
    "to_jsonable",
]
