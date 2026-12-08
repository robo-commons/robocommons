"""Tool-call hooks fired by ``ToolRegistry`` in the MCP process.

  - PreToolUse         — argument budget check (first deny short-circuits)
  - PostToolUseFailure — MuJoCo env teardown on exception (always runs)

User hooks: executables in ``~/.<framework>/hooks/{pre_tool_use,post_tool_use_failure}/``.
"""
from robocommons.core.hooks.types import (
    HookContext,
    HookKind,
    HookResult,
    PostToolUseFailureHook,
    PreToolUseHook,
)
from robocommons.core.hooks.registry import HookRegistry, registry as default_hook_registry
from robocommons.core.hooks.discovery import load_user_hooks

__all__ = [
    "HookContext",
    "HookKind",
    "HookResult",
    "HookRegistry",
    "PreToolUseHook",
    "PostToolUseFailureHook",
    "default_hook_registry",
    "load_user_hooks",
]
