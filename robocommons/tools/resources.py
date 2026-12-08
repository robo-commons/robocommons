"""MCP resources: read-only JSON endpoints addressed by URI.

Unlike tools, which the model calls with arguments, resources are read on
demand. The scheme is the active framework's ``uri_scheme`` (default
``robocommons``):

  - ``<scheme>://domains/``                 — domains that have a manifest.yaml
  - ``<scheme>://assets/<domain>``          — registered assets
  - ``<scheme>://task_library/<domain>``    — the framework's reference tasks
  - ``<scheme>://session/<session_id>``     — session manifest, events and turns

``robocommons.core`` never imports MCP; this module adapts it.
"""
from __future__ import annotations

from contextlib import suppress
import json
import logging
from pathlib import Path
from typing import Any

import mcp.types as mt
from mcp.server import Server

from robocommons.core.session.session_store import _get_root, list_sessions, read_events

logger = logging.getLogger("robocommons.mcp.resources")


def _emit(marker: str, payload: dict) -> None:
    # JSON-encode dict/list values so telemetry lines stay greppable.
    from robocommons.core.session.telemetry import emit as _telemetry_emit
    coerced = {
        k: json.dumps(v, default=str, sort_keys=True) if isinstance(v, (dict, list)) else v
        for k, v in payload.items()
    }
    _telemetry_emit(marker, coerced)


def _scan_domains() -> list[str]:
    """Discover domain names from robocommons/domains/<*>/manifest.yaml."""
    try:
        import robocommons.domains as _d
    except ImportError:
        return []
    domains_root = Path(_d.__file__).parent
    out: list[str] = []
    for sub in sorted(domains_root.iterdir()):
        if not sub.is_dir():
            continue
        if (sub / "manifest.yaml").exists():
            out.append(sub.name)
    return out


def _coerce_dims(dims: Any) -> dict:
    """AssetDimensions / dict / None → plain dict."""
    if dims is None:
        return {}
    if isinstance(dims, dict):
        return dict(dims)
    with suppress(Exception):
        from dataclasses import asdict, is_dataclass
        if is_dataclass(dims):
            return asdict(dims)
    # Fallback: pull public attrs
    return {k: getattr(dims, k) for k in dir(dims) if not k.startswith("_")}


def _read_assets_for_domain(domain: str) -> dict:
    """Registered assets for ``domain`` plus domain-less ones, like the list_assets tool."""
    try:
        from robocommons.assets import registry as asset_registry
    except ImportError as exc:
        return {"error": str(exc)}
    reg = asset_registry.get_registry() if hasattr(asset_registry, "get_registry") else asset_registry
    profiles = getattr(reg, "_assets", {}) or getattr(reg, "_profiles", {})
    out = {}
    for name, profile in profiles.items():
        prof_domain = getattr(profile, "domain", "") or ""
        if domain and prof_domain and prof_domain != domain:
            continue
        out[name] = {
            "domain": prof_domain,
            "capabilities": list(getattr(profile, "capabilities", []) or []),
            "affordance_sites": list(getattr(profile, "affordance_sites", []) or []),
            "dimensions": _coerce_dims(getattr(profile, "dimensions", None)),
        }
    return {"domain": domain, "assets": out, "count": len(out)}


def _read_task_library_for_domain(domain: str) -> dict:
    """File listing of the active framework's reference tasks for ``domain``.

    A framework without a ``task_library_root`` gets an empty listing with a
    note, not an error."""
    try:
        from robocommons.core.framework import active_framework
        fw = active_framework()
        lib_root = fw.task_library_root()
    except Exception as exc:
        return {"error": f"task_library_root unavailable: {exc}"}
    if lib_root is None:
        return {
            "domain": domain,
            "task_count": 0,
            "tasks": [],
            "note": (
                f"framework {getattr(fw, 'name', '?')!r} declares no "
                f"task_library_root — reference tasks are optional"
            ),
        }
    root = Path(lib_root) / domain
    if not root.exists():
        return {
            "error": f"no task_library at {root}",
            "domain": domain,
        }
    files = sorted(
        str(f.relative_to(root)) for f in root.iterdir()
        if f.is_file() and f.suffix == ".py" and not f.name.startswith("_")
    )
    return {
        "domain": domain,
        "task_count": len(files),
        "tasks": files,
        "root": str(root),
    }


def _read_session(session_id: str) -> dict:
    """Read a session's manifest + events.jsonl + original_proposal."""
    root = _get_root()
    d = root / session_id
    if not d.exists():
        return {"error": f"session {session_id!r} not found", "root": str(root)}
    out = {"session_id": session_id, "root": str(root)}
    mf = d / "manifest.json"
    if mf.exists():
        out["manifest"] = json.loads(mf.read_text())
    op = d / "original_proposal.json"
    if op.exists():
        out["original_proposal"] = json.loads(op.read_text())
    out["events"] = read_events(session_id, root=root)
    out["event_count"] = len(out["events"])
    # List turns/ dumps if present
    turns_dir = d / "turns"
    if turns_dir.exists():
        out["turns"] = sorted(t.name for t in turns_dir.iterdir() if t.is_file())
    return out


# ===========================================================================
# Resource registration on an MCP Server
# ===========================================================================


def register_resources(server: Server) -> Server:
    """Attach @server.list_resources + @server.read_resource handlers."""

    def _scheme() -> str:
        # URI scheme from the active framework's uri_scheme.
        try:
            from robocommons.core.framework import active_framework
            return str(getattr(active_framework(), "uri_scheme", "robocommons"))
        except Exception:
            return "robocommons"

    @server.list_resources()
    async def _list_resources() -> list[mt.Resource]:
        domains = _scan_domains()
        sessions = list_sessions()
        sch = _scheme()
        resources: list[mt.Resource] = []
        # Domains index
        resources.append(mt.Resource(
            uri=f"{sch}://domains/",
            name="domains",
            description="Index of registered domains",
            mimeType="application/json",
        ))
        # One asset + library resource per domain
        for d in domains:
            resources.append(mt.Resource(
                uri=f"{sch}://assets/{d}",
                name=f"assets/{d}",
                description=f"Assets registered in domain {d}",
                mimeType="application/json",
            ))
            resources.append(mt.Resource(
                uri=f"{sch}://task_library/{d}",
                name=f"task_library/{d}",
                description=f"Hand-authored reference task corpus for {d}",
                mimeType="application/json",
            ))
        # One per session
        for sid in sessions:
            resources.append(mt.Resource(
                uri=f"{sch}://session/{sid}",
                name=f"session/{sid}",
                description="Persistent session events + manifest",
                mimeType="application/json",
            ))
        _emit("mcp", {
            "resources_list": "yes",
            "count": len(resources),
            "domains": len(domains),
            "sessions": len(sessions),
        })
        return resources

    @server.read_resource()
    async def _read_resource(uri: Any) -> str:
        uri_str = str(uri)
        _emit("mcp", {"resource_read": "invoke", "uri": uri_str})
        # Parse <scheme>://kind/<path-or-id>
        sch = _scheme()
        prefix = f"{sch}://"
        if not uri_str.startswith(prefix):
            return json.dumps({"error": f"unsupported URI {uri_str!r} (scheme {sch!r})"})
        rest = uri_str[len(prefix):]
        # rest is "kind/<arg>" or "kind/" or "kind"
        if "/" in rest:
            kind, arg = rest.split("/", 1)
        else:
            kind, arg = rest, ""

        if kind == "domains":
            payload = {"domains": _scan_domains()}
        elif kind == "assets":
            payload = _read_assets_for_domain(arg)
        elif kind == "task_library":
            payload = _read_task_library_for_domain(arg)
        elif kind == "session":
            payload = _read_session(arg)
        else:
            payload = {"error": f"unknown resource kind {kind!r}"}

        result = json.dumps(payload, default=str, sort_keys=True, indent=2)
        _emit("mcp", {
            "resource_read": "ok",
            "uri": uri_str,
            "chars": len(result),
        })
        return result

    return server


__all__ = ["register_resources"]

