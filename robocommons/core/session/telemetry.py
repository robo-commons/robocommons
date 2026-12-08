"""Shared stderr telemetry: one ``[marker] key=value`` line per significant pipeline action."""
from __future__ import annotations

from contextlib import suppress
import os
from robocommons.core.env import genv
import sys
from typing import Any, Mapping

_DEFAULT_ENV_KEY = "ROBOCOMMONS_TELEMETRY"


def _env_silenced(env_key: str) -> bool:
    """True when the setting ``env_key`` names is ``"0"``.

    The part after the first underscore is read through :func:`genv`, so
    ``ROBOCOMMONS_TELEMETRY`` also matches ``ROBOEVAL_TELEMETRY``.
    """
    suffix = env_key.split("_", 1)[-1]
    val = genv(suffix, os.environ.get(env_key, "1"))
    return val == "0"


def emit(
    marker: str,
    payload: Mapping[str, Any],
    *,
    env_key: str = _DEFAULT_ENV_KEY,
) -> None:
    """Emit a single ``[marker] key=value ...`` line to stderr.

    Args:
        marker: The text inside the brackets, e.g. ``"cache"``. Pass
                ``"mcp][auth_dir"`` to print ``[mcp][auth_dir]``.
        payload: Key→value pairs. Values are stringified by f-string; pass
                primitives or already-stringified composites.
        env_key: Setting that silences this emitter when ``"0"``. Default
                ``ROBOCOMMONS_TELEMETRY``.

    Write errors (closed stderr and the like) are swallowed so telemetry
    cannot break the pipeline.
    """
    if _env_silenced(env_key):
        return
    parts = [f"[{marker}]"]
    parts.extend(f"{k}={v}" for k, v in payload.items())
    with suppress(Exception):
        sys.stderr.write(" ".join(parts) + "\n")
        sys.stderr.flush()


def emit_raw(line: str, *, env_key: str = _DEFAULT_ENV_KEY) -> None:
    """Emit a preformatted line to stderr.

    For callers that build their own ``"[marker] k=v"`` string. Silencing
    and error swallowing are the same as in :func:`emit`.
    """
    if _env_silenced(env_key):
        return
    with suppress(Exception):
        sys.stderr.write(line + "\n")
        sys.stderr.flush()



__all__ = ["emit", "emit_raw"]
