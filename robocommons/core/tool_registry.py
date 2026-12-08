"""The tool registry: each MCP tool as a :class:`ToolDefinition`, plus dispatch.

The MCP server (``robocommons/tools/server.py``) lists tools with
:meth:`ToolRegistry.to_mcp_tool_list` and calls them through
:meth:`ToolRegistry.ainvoke`, which validates arguments, runs the tool-call
hooks and enforces a per-tool wall-clock limit.
"""
from __future__ import annotations

from contextlib import suppress
import inspect
from dataclasses import dataclass, field
from typing import Any, Callable, Optional

from robocommons.core.session.telemetry import emit


@dataclass(frozen=True)
class ToolDefinition:
    """One tool: name, description, handler and argument schema.

    ``handler`` may be sync or async; it is called with the arguments as
    keyword arguments. ``json_schema`` is JSON Schema draft-07, and
    :meth:`ToolRegistry.ainvoke` validates arguments against it.
    ``output_schema``, when set, is checked against the result.
    ``needs_ctx`` is not read anywhere in this package.
    """

    name: str
    description: str
    handler: Callable[..., Any]
    json_schema: dict = field(default_factory=lambda: {"type": "object", "properties": {}})
    output_schema: Optional[dict] = None
    tags: tuple[str, ...] = ()
    needs_ctx: bool = False


class ToolRegistry:
    """The tools of one process, by name.

    Tests construct their own with ``ToolRegistry()``; :data:`registry` is
    the shared default.
    """

    def __init__(self) -> None:
        self._tools: dict[str, ToolDefinition] = {}
        # Bumped on register/unregister; the MCP server caches its tool list by it.
        self._version: int = 0

    @property
    def version(self) -> int:
        """A counter bumped by every register and unregister, for caching
        anything derived from the tool set."""
        return self._version

    # -- write path -------------------------------------------------------

    def register(self, tool: ToolDefinition) -> ToolDefinition:
        if not tool.name:
            raise ValueError("ToolDefinition.name must be non-empty")
        if not callable(tool.handler):
            raise ValueError(
                f"ToolDefinition({tool.name!r}).handler must be callable"
            )
        if tool.name in self._tools:
            raise ValueError(
                f"Tool {tool.name!r} already registered "
                f"(existing handler={self._tools[tool.name].handler!r})"
            )
        self._tools[tool.name] = tool
        self._version += 1
        return tool

    def unregister(self, name: str) -> None:
        """Remove a registered tool name prior to re-registration."""
        del self._tools[name]
        self._version += 1

    # -- read path --------------------------------------------------------

    def get(self, name: str) -> ToolDefinition:
        if name not in self._tools:
            raise KeyError(f"Tool {name!r} not registered. Known: {self.list_names()}")
        return self._tools[name]

    def has(self, name: str) -> bool:
        return name in self._tools

    def list_names(self) -> list[str]:
        return sorted(self._tools.keys())

    def __len__(self) -> int:
        return len(self._tools)

    def __iter__(self):
        return iter(self._tools.values())

    # -- adapter render path ----------------------------------------------

    def to_mcp_tool_list(self) -> list[dict]:
        """Render registered tools as MCP ``tools/list`` response items.

        Shape per https://modelcontextprotocol.io/specification/server/tools.
        """
        out = []
        for tool in self._tools.values():
            item = {
                "name": tool.name,
                "description": tool.description,
                "inputSchema": tool.json_schema,
            }
            if tool.output_schema is not None:
                item["outputSchema"] = tool.output_schema
            out.append(item)
        return out


    # -- pre-execution input validation -----------------------------------

    @staticmethod
    def _validate_args(name: str, json_schema: dict, args: dict) -> Optional[dict]:
        """An error dict for the first schema violation in ``args``, else None; never coerces."""
        from jsonschema import Draft7Validator
        error = next(Draft7Validator(json_schema).iter_errors(args), None)
        if error is None:
            return None
        # Missing/unknown top-level args keep their dedicated error kinds.
        if not error.path and error.validator == "required":
            missing = [key for key in json_schema["required"] if key not in args]
            return {"error": f"Tool {name!r} called without required argument(s): {', '.join(missing)}",
                    "error_kind": "missing_required_args", "missing": missing, "tool": name}
        if (not error.path and error.validator == "additionalProperties"
                and not json_schema.get("patternProperties")):
            unknown = [key for key in args if key not in json_schema.get("properties", {})]
            return {"error": f"Tool {name!r} called with unknown argument(s): {', '.join(unknown)}",
                    "error_kind": "unknown_args", "unknown": unknown, "tool": name}
        return {"error": f"Tool {name!r}: {error.message}", "error_kind": "invalid_args",
                "path": list(error.path), "tool": name}

    # -- handler invocation helpers ---------------------------------------

    async def ainvoke(self, name: str, args: dict) -> Any:
        """Validate ``args``, run the hooks, then call the tool.

        Invalid arguments return an error dict without reaching the handler.
        A pre-tool-use hook can block the call (``error_kind:
        "hook_blocked"``). A result that fails the declared output schema
        returns ``"invalid_tool_output"``, and exceeding the tool's wall
        time returns ``"tool_timeout"``. Any other handler exception runs
        the post-failure hooks and propagates. Raises KeyError for an
        unknown tool.
        """
        tool = self.get(name)
        args = {} if args is None else args
        err = self._validate_args(name, tool.json_schema, args)
        if err is not None:
            bad = err.get("missing") or err.get("unknown") or []
            emit(
                "tool_registry][reject",
                {"tool": name, "kind": err["error_kind"], "keys": ",".join(bad)},
            )
            return err
        # Every tool call passes here, so hooks run here. A hook failure must
        # never break dispatch.
        ctx = None
        try:
            from robocommons.core.hooks import default_hook_registry
            from robocommons.core.hooks.types import HookContext
            ctx = HookContext(tool_name=name, args=dict(args or {}))
            pre = await default_hook_registry.run_pre(ctx)
            if not pre.allow:
                emit(
                    "tool_registry][hook_block",
                    {"tool": name, "reason": pre.reason},
                )
                return {
                    "ok": False, "error_kind": "hook_blocked",
                    "error": f"blocked by pre-hook: {pre.reason}",
                }
            if args != ctx.args:
                err = self._validate_args(name, tool.json_schema, ctx.args)
                if err:
                    return err
            args = ctx.args
        except Exception as exc:
            emit(
                "tool_registry][pre_hook_error",
                {"tool": name, "error": f"{type(exc).__name__}: {exc}"[:200]},
            )
            ctx = None
        try:
            result = _call_with_wall(name, tool.handler, args)
            if inspect.iscoroutine(result):
                import asyncio as _aio
                try:
                    result = await _aio.wait_for(result, _tool_wall_s(name))
                except _aio.TimeoutError:
                    raise _ToolWallTimeout(_tool_wall_s(name))
            if tool.output_schema is not None:
                err = self._validate_args(name, tool.output_schema, result)
                if err:
                    return {**err, "error_kind": "invalid_tool_output"}
            return result
        except _ToolWallTimeout as exc:
            emit("tool_registry][tool_timeout",
                 {"tool": name, "wall_s": exc.wall_s})
            return {
                "ok": False, "error_kind": "tool_timeout",
                "error": (
                    f"{name} exceeded its {exc.wall_s:.0f}s tool wall and was "
                    f"interrupted — the scene handle may be half-built: "
                    f"mujoco_close_scene it and take a cheaper route (smaller "
                    f"scene, fewer props, explicit positions) instead of "
                    f"retrying the identical call."),
            }
        except Exception as exc:
            if ctx is not None:
                ctx.exc = exc
                with suppress(Exception):  # cleanup hooks are best-effort; original exc wins
                    from robocommons.core.hooks import default_hook_registry
                    await default_hook_registry.run_post_failure(ctx)
            raise


class _ToolWallTimeout(Exception):
    """A tool call exceeded its wall (see _call_with_wall)."""

    def __init__(self, wall_s: float):
        super().__init__(f"tool wall {wall_s:.0f}s exceeded")
        self.wall_s = float(wall_s)


# Per-tool wall-clock limits in seconds; the TOOL_WALL_S setting replaces the
# default. validate runs six sandboxed phases of about 30 s each; spawn's
# instantiate and reset take about 45 s on the heaviest scene measured.
_TOOL_WALL_DEFAULT_S = 300.0
_TOOL_WALL_OVERRIDES = {
    "mujoco_spawn_scene": 60.0,
    "validate_task_draft": 480.0,
}


def _tool_wall_s(name: str) -> float:
    from robocommons.core.env import genv
    try:
        base = float(genv("TOOL_WALL_S", "") or _TOOL_WALL_DEFAULT_S)
    except (TypeError, ValueError):
        base = _TOOL_WALL_DEFAULT_S
    if name in ("author_task", "modify_task"):
        # A whole authoring run: the orchestrator enforces its own task deadline,
        # so allow that plus time for export.
        from robocommons.core.env import task_wall_cap
        return max(base, task_wall_cap() + 300.0)
    return float(_TOOL_WALL_OVERRIDES.get(name, base))


def _call_with_wall(name: str, handler, args: dict):
    """Call a sync handler, raising _ToolWallTimeout after its wall time.

    Uses SIGALRM because handlers run on the event-loop thread, and MuJoCo/GL
    state cannot move to another thread (macOS glfw is main-thread-only). It
    interrupts Python-level loops between bytecodes. Only armed on the main
    thread with no timer pending; otherwise runs unbounded. Coroutine handlers
    are bounded by asyncio.wait_for instead.
    """
    import signal
    import threading

    wall = _tool_wall_s(name)
    if (wall <= 0 or threading.current_thread()
            is not threading.main_thread()):
        return handler(**args)
    try:
        pending = signal.getitimer(signal.ITIMER_REAL)[0]
    except (AttributeError, ValueError, OSError):
        return handler(**args)
    if pending:  # someone else's timer — never clobber it
        return handler(**args)

    def _raise(_sig, _frm):
        raise _ToolWallTimeout(wall)

    prev = signal.signal(signal.SIGALRM, _raise)
    signal.setitimer(signal.ITIMER_REAL, wall)
    try:
        return handler(**args)
    finally:
        signal.setitimer(signal.ITIMER_REAL, 0.0)
        signal.signal(signal.SIGALRM, prev)


# The production default registry.
registry = ToolRegistry()


__all__ = ["ToolDefinition", "ToolRegistry", "registry"]
