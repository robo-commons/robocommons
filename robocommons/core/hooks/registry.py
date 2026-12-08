"""Lifecycle hook registry for MCP and validation tool dispatch.

High-level dispatch:

- :class:`HookRegistry` (and module singleton :data:`registry`): stores and
  executes ``PreToolUseHook`` guards (short-circuiting at the first
  ``allow=False``) and ``PostToolUseFailureHook`` cleanup callbacks (running
  every registered handler in order even if an earlier hook raises).

Low-level built-in hooks:

- :func:`args_budget_check_hook`: pre-call guard bounding serialized argument
  size (``max_args_chars``).
- :func:`mujoco_env_teardown_hook`: post-failure cleanup closing any attached
  ``mujoco_env`` handle so GL/render contexts do not leak.
"""
from __future__ import annotations

import logging
import time

from robocommons.core.hooks.types import HookContext, HookResult, PostToolUseFailureHook, PreToolUseHook

logger = logging.getLogger(__name__)


def _emit(marker: str, payload: dict) -> None:
    from robocommons.core.session.telemetry import emit as _telemetry_emit
    _telemetry_emit(marker, payload)


class HookRegistry:
    """Hooks run in registration order.

    Pre-tool-use hooks stop at the first ``allow=False``. Post-failure hooks
    are cleanup, so every one runs even if an earlier one fails.
    """

    def __init__(self) -> None:
        self._pre: list[PreToolUseHook] = []
        self._post_fail: list[PostToolUseFailureHook] = []

    # -- registration -----------------------------------------------------

    def register_pre(self, hook: PreToolUseHook) -> None:
        self._pre.append(hook)


    def register_post_failure(self, hook: PostToolUseFailureHook) -> None:
        self._post_fail.append(hook)


    def clear(self) -> None:
        self._pre.clear()
        self._post_fail.clear()

    def counts(self) -> dict[str, int]:
        return {
            "pre": len(self._pre),
            "post_failure": len(self._post_fail),
        }

    # -- dispatch ---------------------------------------------------------

    async def run_pre(self, ctx: HookContext) -> HookResult:
        for hook in self._pre:
            t0 = time.perf_counter()
            res = await hook(ctx)
            elapsed_ms = (time.perf_counter() - t0) * 1000.0
            _emit("hook", {
                "pre_tool_use": "yes",
                "tool": ctx.tool_name,
                "allow": res.allow,
                "elapsed_ms": round(elapsed_ms, 2),
            })
            if res.transformed_args is not None:
                ctx.args = dict(res.transformed_args)
            if not res.allow:
                return res
        return HookResult(allow=True)


    async def run_post_failure(self, ctx: HookContext) -> list[HookResult]:
        """Run every post-failure hook and return their results.

        A hook that raises is recorded as ``allow=False`` and the rest still run.
        """
        out: list[HookResult] = []
        for hook in self._post_fail:
            t0 = time.perf_counter()
            try:
                res = await hook(ctx)
            except Exception as exc:
                res = HookResult(
                    allow=False,
                    reason=f"hook raised: {type(exc).__name__}: {exc}",
                )
            elapsed_ms = (time.perf_counter() - t0) * 1000.0
            _emit("hook", {
                "post_tool_use_failure": "yes",
                "tool": ctx.tool_name,
                "elapsed_ms": round(elapsed_ms, 2),
                "exc_type": type(ctx.exc).__name__ if ctx.exc else "",
            })
            out.append(res)
        return out



# The shared registry; ToolRegistry dispatches through it as default_hook_registry.
registry = HookRegistry()


# ---------------------------------------------------------------------------
# Reference hooks (importable as defaults)
# ---------------------------------------------------------------------------


async def mujoco_env_teardown_hook(ctx: HookContext) -> HookResult:
    """Post-failure hook: close ``ctx.metadata['mujoco_env']`` if it is set.

    Closing the env after a tool exception keeps render contexts from
    leaking. ``ToolRegistry`` does not put an env in the metadata, so there
    the hook returns without doing anything.
    """
    env = ctx.metadata.get("mujoco_env")
    if env is None:
        return HookResult(allow=True, reason="no mujoco_env to teardown")
    try:
        close = getattr(env, "close", None)
        if callable(close):
            close()
        return HookResult(allow=True, metadata={"teardown": "ok"})
    except Exception as exc:
        return HookResult(
            allow=False,
            reason=f"teardown failed: {type(exc).__name__}: {exc}",
        )


async def args_budget_check_hook(ctx: HookContext) -> HookResult:
    """Pre-tool-use hook: reject a call whose arguments are too large.

    The limit is on the JSON-encoded args, in characters:
    ``ctx.metadata['max_args_chars']``, default 100,000. Keeps oversized
    tool inputs from bloating the prompt.
    """
    import json as _json
    budget = ctx.metadata.get("max_args_chars", 100_000)
    try:
        size = len(_json.dumps(ctx.args, default=str))
    except Exception:
        size = -1
    if size > budget:
        return HookResult(
            allow=False,
            reason=f"args size {size} exceeds budget {budget}",
            metadata={"args_chars": size, "budget": budget},
        )
    return HookResult(allow=True, metadata={"args_chars": size})


__all__ = [
    "HookRegistry",
    "registry",
    "mujoco_env_teardown_hook",
    "args_budget_check_hook",
]
