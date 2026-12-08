"""Load user hooks: executable files under ``~/.<framework>/hooks/``.

Each subdirectory is a hook kind. Every executable file in it runs as a
subprocess with the JSON-encoded HookContext on stdin; a non-zero exit code
means ``allow=False``.

Directory layout::

    ~/.<framework>/hooks/
        pre_tool_use/
        post_tool_use_failure/

Files need the user execute bit (chmod +x). Files starting with ``.`` or
ending in ``.disabled`` are skipped. Files load in lexicographic order, so
prefix names with ``01_``, ``02_`` to order them.

Importing this module loads nothing; call :func:`load_user_hooks`. Each hook
run times out after 5 s by default, which returns ``allow=False`` with reason
``hook_timeout``.
"""
from __future__ import annotations

import asyncio
from contextlib import suppress
import json
import stat
import sys
from pathlib import Path
from typing import Optional

from robocommons.core.hooks.registry import HookRegistry
from robocommons.core.hooks.types import HookContext, HookResult


_DEFAULT_TIMEOUT_S = 5.0

# Map hook-kind subdirectory → registry register_*  method name.
_DIR_TO_REGISTER = {
    "pre_tool_use": "register_pre",
    "post_tool_use_failure": "register_post_failure",
}


def _is_executable_file(p: Path) -> bool:
    """Return True iff ``p`` is a regular file with the user-exec bit set."""
    try:
        st = p.stat()
    except OSError:
        return False
    if not stat.S_ISREG(st.st_mode):
        return False
    return bool(st.st_mode & stat.S_IXUSR)


def _hooks_root() -> Path:
    """The user-hooks directory; the ``USER_HOOKS_DIR`` setting overrides the default."""
    from robocommons.core.env import genv
    env = genv("USER_HOOKS_DIR")
    if env:
        return Path(env).expanduser()
    # Resolved at call time so the active framework names the dot-dir.
    from robocommons.core.framework import framework_name
    return Path(f"~/.{framework_name()}/hooks").expanduser()


def _emit(line: str) -> None:
    print(line, file=sys.stderr, flush=True)


def _ctx_to_json(ctx) -> str:
    """Serialize a HookContext to the JSON payload the user hook reads from
    stdin. Non-JSON fields (result, exc) become string repr."""
    if isinstance(ctx, HookContext):
        return json.dumps({
            "kind": "tool",
            "tool_name": ctx.tool_name,
            "args": ctx.args,
            "result": repr(ctx.result) if ctx.result is not None else None,
            "exc": repr(ctx.exc) if ctx.exc is not None else None,
            "metadata": ctx.metadata,
        }, default=str)
    return "{}"


def _build_subprocess_hook(
    script_path: Path,
    *,
    timeout_s: float = _DEFAULT_TIMEOUT_S,
):
    """Wrap an executable file as an async hook callable.

    The returned callable serializes its HookContext as JSON on stdin,
    spawns the script, and returns ``HookResult(allow=rc==0, reason=...)``.
    """

    async def _hook(ctx) -> HookResult:
        payload = _ctx_to_json(ctx)
        try:
            proc = await asyncio.create_subprocess_exec(
                str(script_path),
                stdin=asyncio.subprocess.PIPE,
                stdout=asyncio.subprocess.PIPE,
                stderr=asyncio.subprocess.PIPE,
            )
            try:
                stdout, stderr = await asyncio.wait_for(
                    proc.communicate(payload.encode("utf-8")),
                    timeout=timeout_s,
                )
            except asyncio.TimeoutError:
                with suppress(ProcessLookupError):
                    proc.kill()
                return HookResult(
                    allow=False,
                    reason=f"hook_timeout: {script_path.name} > {timeout_s}s",
                )
            ok = (proc.returncode == 0)
            return HookResult(
                allow=ok,
                reason=(
                    "" if ok
                    else f"user hook {script_path.name} rc={proc.returncode} "
                         f"stderr={(stderr or b'').decode('utf-8', errors='replace')[:200]!r}"
                ),
                metadata={
                    "script": str(script_path),
                    "stdout_head": (stdout or b"")[:500].decode("utf-8", errors="replace"),
                },
            )
        except Exception as exc:
            return HookResult(
                allow=False,
                reason=f"user hook {script_path.name} spawn failed: "
                       f"{type(exc).__name__}: {exc}",
            )

    _hook.__name__ = f"user_hook:{script_path.name}"
    return _hook


def load_user_hooks(
    registry: HookRegistry,
    *,
    root: Optional[Path] = None,
    timeout_s: float = _DEFAULT_TIMEOUT_S,
) -> dict[str, int]:
    """Scan ``<root>/<kind>/`` and register every executable as a hook of
    that kind on ``registry``.

    Args:
        registry: The HookRegistry to populate.
        root: The hooks directory. Defaults to :func:`_hooks_root`.
        timeout_s: Subprocess timeout per hook invocation.

    Returns:
        Per-kind count of hooks registered. Empty dict when the root
        does not exist.
    """
    root = root or _hooks_root()
    counts: dict[str, int] = {}
    if not root.exists():
        _emit(f"[user_hooks] root={root} status=missing fired=0")
        return counts

    for subdir_name, register_method_name in _DIR_TO_REGISTER.items():
        subdir = root / subdir_name
        if not subdir.is_dir():
            continue
        register = getattr(registry, register_method_name)
        n = 0
        for entry in sorted(subdir.iterdir()):
            if entry.name.startswith("."):
                continue
            if entry.suffix == ".disabled":
                continue
            if not _is_executable_file(entry):
                continue
            register(_build_subprocess_hook(entry, timeout_s=timeout_s))
            n += 1
        if n > 0:
            counts[subdir_name] = n

    _emit(
        f"[user_hooks] root={root} loaded="
        + ",".join(f"{k}={v}" for k, v in sorted(counts.items()))
    )
    return counts


__all__ = ["load_user_hooks"]
