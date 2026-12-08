"""Hook types + protocols."""
from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Optional, Protocol

from robocommons.core.types import ToolResult


class HookKind(str, Enum):
    PRE_TOOL_USE = "pre_tool_use"
    POST_TOOL_USE_FAILURE = "post_tool_use_failure"


@dataclass
class HookContext:
    """Mutable state passed to each hook for the current invocation."""

    tool_name: str
    args: dict = field(default_factory=dict)
    result: Optional[ToolResult] = None
    exc: Optional[BaseException] = None
    metadata: dict = field(default_factory=dict)


@dataclass
class HookResult:
    """One hook's verdict.

    - ``allow=True``  → continue to the next hook
    - ``allow=False`` → stop the pre-tool-use chain and block the call;
      ``reason`` says why
    - ``transformed_args`` non-None → replaces the call's args for later
      hooks and the tool. ``HookRegistry`` does not read
      ``transformed_result``.
    """

    allow: bool = True
    reason: str = ""
    transformed_args: Optional[dict] = None
    transformed_result: Optional[ToolResult] = None
    metadata: dict = field(default_factory=dict)


class PreToolUseHook(Protocol):
    async def __call__(self, ctx: HookContext) -> HookResult:
        ...



class PostToolUseFailureHook(Protocol):
    async def __call__(self, ctx: HookContext) -> HookResult:
        ...





__all__ = [
    "HookKind",
    "HookContext",
    "HookResult",
    "PreToolUseHook",
    "PostToolUseFailureHook",
]
