"""MCP stdio server for the configured simulation framework.

Serves the core ``ToolRegistry`` over the Model Context Protocol stdio
transport, so Claude Code or any other MCP client can drive the configured
framework through the shared tool registry.

This module imports from ``robocommons.core`` and the ``mcp`` package; core
does not import it.

Startup:
    python -m robocommons.tools.server
    python -m robocommons.tools.server --health-check
"""
from __future__ import annotations

import argparse
import asyncio
import json
import logging
import os
import sys

import mcp.types as mt
from mcp.server import Server
from mcp.server.models import InitializationOptions
from mcp.server.stdio import stdio_server
from mcp.server import NotificationOptions

from robocommons.core.env import genv
from robocommons.core.tool_registry import ToolRegistry, registry as default_registry

logger = logging.getLogger("robocommons.mcp.server")


def _emit_telemetry(marker: str, payload: dict) -> None:
    # Dict/list values are JSON-encoded so each line stays greppable.
    from robocommons.core.session.telemetry import emit as _telemetry_emit
    coerced = {
        k: json.dumps(v, default=str, sort_keys=True) if isinstance(v, (dict, list)) else v
        for k, v in payload.items()
    }
    _telemetry_emit(marker, coerced)


# ---------------------------------------------------------------------------
# Server factory — bind a ToolRegistry to an MCP Server instance
# ---------------------------------------------------------------------------


def _default_server_name() -> str:
    """The MCP server name, which does not depend on the active framework."""
    return "robocommons-pipeline"


def build_server(registry: ToolRegistry, name: str = "") -> Server:
    """Construct an MCP :class:`Server` bound to ``registry``.

    The server exposes:
      - ``tools/list``  — ``registry.to_mcp_tool_list()``, cached per registry version
      - ``tools/call``  — dispatched through ``registry.ainvoke()``; a dict result
        with an ``error`` or ``ok: False`` is returned with ``isError``
      - the resources from resources.py and the prompts from prompts.py
    """
    server = Server(
        name or _default_server_name(),
        instructions=(
            "MuJoCo task-authoring tools. Gather scene evidence before "
            "authoring, use deterministic probes for physical claims, and "
            "treat final validation as authoritative."
        ),
    )

    # Rendered tool list keyed on registry.version, which changes on register/unregister.
    _tools_list_cache: dict[int, list[mt.Tool]] = {}

    @server.list_tools()
    async def _list_tools() -> list[mt.Tool]:
        ver = registry.version
        cached = _tools_list_cache.get(ver)
        if cached is not None:
            _emit_telemetry("mcp", {
                "tools_list": "hit",
                "version": ver,
                "count": len(cached),
            })
            return cached
        items = registry.to_mcp_tool_list()
        rendered = [
            mt.Tool(
                name=item["name"],
                description=item["description"],
                inputSchema=item["inputSchema"],
                outputSchema=item.get("outputSchema"),
            )
            for item in items
        ]
        # Keep at most 2 versions.
        if len(_tools_list_cache) >= 2:
            _tools_list_cache.clear()
        _tools_list_cache[ver] = rendered
        _emit_telemetry("mcp", {
            "tools_list": "miss",
            "version": ver,
            "count": len(rendered),
        })
        return rendered

    def _wall_remaining():
        # Seconds left before the author's deadline (set in our env at spawn); None if unset.
        try:
            import os as _os
            import time as _t
            _dl = genv('WALL_DEADLINE_EPOCH', environ=_os.environ)
            return round(float(_dl) - _t.time(), 1) if _dl else None
        except (TypeError, ValueError):
            return None

    def _stamp_wall(payload: dict) -> dict:
        _wr = _wall_remaining()
        return payload if _wr is None else {**payload, "wall_remaining_s": _wr}

    @server.call_tool()
    async def _call_tool(
        name: str, arguments: dict | None,
    ) -> list[mt.TextContent] | dict | mt.CallToolResult:
        args = arguments or {}
        # One JSONL ledger line per call: the author's tool calls do not reach
        # the lane log. Best-effort.
        from robocommons.core.tool_costs import record_tool_call as _ledger_line

        _ledger_line({"tool": name, "arg_keys": sorted(args.keys()),
                      "phase": "start"})
        import time as _t_led
        _led_t0 = _t_led.monotonic()
        _emit_telemetry("mcp", {
            "call_tool": "invoke",
            "name": name,
            "arg_keys": sorted(args.keys()),
        })
        if not registry.has(name):
            err = _stamp_wall({
                "error": f"unknown tool {name!r}",
                "known_tools": registry.list_names(),
            })
            _emit_telemetry("mcp", {"call_tool": "unknown", "name": name})
            return mt.CallToolResult(
                content=[mt.TextContent(type="text", text=json.dumps(err))],
                structuredContent=err,
                isError=True,
            )
        try:
            result = await registry.ainvoke(name, args)
            if isinstance(result, dict):
                result = _stamp_wall(result)
            payload = (
                result if isinstance(result, str)
                else json.dumps(result, default=str)
            )
            _ok = (result.get("ok") if isinstance(result, dict) else None)
            if isinstance(result, dict) and result.get("error"):
                _ok = False
            # Domain for per-domain tool costs: the env set at spawn, else the
            # registry (rarely selected in this process).
            _dom = genv('DOMAIN', environ=os.environ) or None
            if _dom is None:
                try:
                    from robocommons.domains import DomainRegistry as _DR
                    _dom = getattr(_DR.get_active(), "name", None)
                except Exception:
                    _dom = None
            _ledger_line({"tool": name, "phase": "done", "ok": _ok,
                          "domain": _dom,
                          "elapsed_s": round(
                              _t_led.monotonic() - _led_t0, 2)})
            _emit_telemetry("mcp", {
                "call_tool": "error" if _ok is False else "ok",
                "name": name,
                "result_chars": len(payload),
            })
            if isinstance(result, dict):
                if _ok is False:
                    return mt.CallToolResult(
                        content=[mt.TextContent(type="text", text=payload)],
                        structuredContent=result,
                        isError=True,
                    )
                return result
            return [mt.TextContent(type="text", text=payload)]
        except Exception as exc:
            err = _stamp_wall({
                "error": f"{type(exc).__name__}: {exc}",
                "tool": name,
            })
            _emit_telemetry("mcp", {
                "call_tool": "error",
                "name": name,
                "exc_type": type(exc).__name__,
            })
            return mt.CallToolResult(
                content=[mt.TextContent(type="text", text=json.dumps(err))],
                structuredContent=err,
                isError=True,
            )

    from robocommons.tools.resources import register_resources
    from robocommons.tools.prompts import register_prompts
    register_resources(server)
    register_prompts(server)

    return server


def _qualify_sibling_tool_names(reg: ToolRegistry) -> int:
    """Prefix bare tool names in descriptions with the active ``mcp__<framework>__``.

    Covers tool and nested schema descriptions; returns the number of rewrites.
    Bare names cause "tool not found" misses. Schemas are copied, not mutated:
    some are shared module-level dicts, and a second bootstrap would see the
    first one's prefix. Call after the headless trim.
    """
    import copy
    import dataclasses
    import re

    from robocommons.core.framework import mcp_tool_prefix

    pfx = mcp_tool_prefix()
    names = sorted(reg._tools, key=len, reverse=True)  # noqa: SLF001
    if not names:
        return 0
    pat = re.compile(r"(?<![\w.])(" + "|".join(re.escape(n) for n in names) + r")\b")
    n = 0

    def _sub(text: str) -> str:
        nonlocal n
        out, k = pat.subn(lambda m: pfx + m.group(1), text)
        n += k
        return out

    def _walk(schema) -> None:
        if isinstance(schema, dict):
            d = schema.get("description")
            if isinstance(d, str):
                schema["description"] = _sub(d)
            for v in schema.values():
                _walk(v)

    for name in list(reg._tools):  # noqa: SLF001
        td = reg._tools[name]      # noqa: SLF001
        schema = copy.deepcopy(td.json_schema)
        _walk(schema)
        # ToolDefinition is frozen.
        reg._tools[name] = dataclasses.replace(  # noqa: SLF001
            td, description=_sub(td.description or ""), json_schema=schema)
    return n


def _bootstrap_default_registry(into: ToolRegistry | None = None) -> ToolRegistry:
    """Register the full tool set into the default registry (or ``into``) and return it.

    ``into`` lets a check inspect the real tool set without touching the
    singleton. Idempotent: each register_* helper re-registers. With
    MCP_HEADLESS_AUTHOR set, authoring/note tools and redundant tools are
    left out. The emitted telemetry line gives the actual counts.
    """
    reg = default_registry if into is None else into
    from robocommons.tools.task_tools import register_all
    from robocommons.tools.probing_tools import register_probing_tools
    from robocommons.tools.authoring_tools import register_authoring_tools
    from robocommons.tools.note_taking_tools import register_note_taking_tools
    from robocommons.tools.mujoco_scene_tools import register_mujoco_scene_tools

    base_names = register_all(reg)
    probing_names = register_probing_tools(reg)
    # The headless author never calls the authoring (author_task, modify_task)
    # or note-taking tools, so they are not advertised to it.
    # Env gate, no profile object.
    _headless = str(genv("MCP_HEADLESS_AUTHOR", "") or "").strip().lower() \
        not in ("", "0", "false", "no")
    if _headless:
        authoring_names = []
        note_taking_names = []
    else:
        authoring_names = register_authoring_tools(reg)
        note_taking_names = register_note_taking_tools(reg)
    mujoco_scene_names = register_mujoco_scene_tools(reg)
    from robocommons.tools.vision_tools import register_vision_tool
    vision_names = register_vision_tool(reg)
    if _headless:
        # Drop tools another kept tool covers (e.g. validate_task_draft runs the
        # probes; scene_state supersedes group_census), saving prompt tokens on
        # every turn. inspect_framework_module and mujoco_check_collision stay.
        _drop = {"run_episode", "simulate_initial_state",
                 "simulate_goal_state",
                 "mujoco_step_physics",
                 "mujoco_reset_scene", "mujoco_list_scenes",
                 "recall_original_intent",
                 "mujoco_group_census",
                 "discover_asset", "list_assets",
                 "query_asset_properties", "load_domain_manifest"}
        # mujoco_classify_prop_role stays: it is the only probe of whether a
        # prop settles, which cannot be inferred from its class.
        for _n in _drop:
            if reg.has(_n):
                reg.unregister(_n)
        probing_names = [n for n in probing_names if n not in _drop]
        base_names = [n for n in base_names if n not in _drop]
        mujoco_scene_names = [n for n in mujoco_scene_names if n not in _drop]
    _qualified = _qualify_sibling_tool_names(reg)
    all_names = (
        list(base_names) + list(probing_names)
        + list(authoring_names) + list(note_taking_names)
        + list(mujoco_scene_names)
        + vision_names
    )
    _emit_telemetry("mcp", {
        "bootstrap": "yes",
        "qualified_tool_refs": _qualified,
        "tool_count": len(all_names),
        "kernel_tools": base_names,
        "probing_tools": probing_names,
        "authoring_tools": authoring_names,
        "note_taking_tools": note_taking_names,
        "mujoco_scene_tools": mujoco_scene_names,
        "vision_tools": vision_names,
    })
    return reg


# ---------------------------------------------------------------------------
# Health check — verifies server constructs + tools list resolves
# ---------------------------------------------------------------------------


async def health_check(registry: ToolRegistry | None = None) -> dict:
    """Smoke test the server without starting stdio. Returns diagnostics."""
    if registry is None:
        registry = _bootstrap_default_registry()
    server = build_server(registry)
    diag = {
        "ok": True,
        "registered_tools": registry.list_names(),
        "tool_count": len(registry),
        "mcp_tool_list_shape": registry.to_mcp_tool_list()[:2],  # first 2 for sanity
    }
    # The server resolves its framework from its own env; the author preflight
    # checks it matches the orchestrator's.
    try:
        from robocommons.core.framework import active_framework
        diag["framework"] = str(getattr(active_framework(), "name", ""))
    except Exception as exc:
        diag["framework"] = ""
        diag["framework_error"] = f"{type(exc).__name__}: {exc}"[:200]
    return diag


# ---------------------------------------------------------------------------
# CLI entry
# ---------------------------------------------------------------------------


async def _run_stdio_server(registry: ToolRegistry) -> None:
    server = build_server(registry)

    _emit_telemetry("mcp", {
        "server_starting": "yes",
        "tool_count": len(registry),
    })
    # stdout carries only the MCP wire: the transport writes to its own copy of
    # fd 1, and fd 1 itself goes to stderr, so prints and native library output
    # from tool code cannot corrupt the protocol stream.
    import io
    import anyio
    sys.stdout.flush()
    wire_fd = os.dup(1)
    os.dup2(2, 1)
    wire = anyio.wrap_file(io.TextIOWrapper(os.fdopen(wire_fd, "wb"), encoding="utf-8"))
    async with stdio_server(stdout=wire) as (read, write):
        await server.run(
            read,
            write,
            InitializationOptions(
                server_name=_default_server_name(),
                server_version="0.28o.1",
                capabilities=server.get_capabilities(
                    # Advertise tools.listChanged=true.
                    notification_options=NotificationOptions(
                        tools_changed=True,
                    ),
                    experimental_capabilities={},
                ),
            ),
        )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="RoboCommons MCP stdio server")
    parser.add_argument("--health-check", action="store_true",
                        help="run startup smoke test and exit")
    parser.add_argument("--transport", default="stdio",
                        choices=["stdio"],
                        help="MCP transport (stdio only)")
    args = parser.parse_args(argv)

    if os.environ.get("MUJOCO_GL", "").strip().lower() in ("disable", "disabled"):
        os.environ.pop("MUJOCO_GL", None)
    logging.basicConfig(level=logging.INFO, stream=sys.stderr)
    if args.health_check:
        diag = asyncio.run(health_check())
        print(json.dumps(diag, default=str, indent=2))
        return 0 if diag.get("ok") else 1
    try:
        registry = _bootstrap_default_registry()
        asyncio.run(_run_stdio_server(registry))
        return 0
    except KeyboardInterrupt:
        _emit_telemetry("mcp", {"server_shutdown": "keyboard_interrupt"})
        return 0


if __name__ == "__main__":
    sys.exit(main())


__all__ = ["build_server", "health_check", "main"]
