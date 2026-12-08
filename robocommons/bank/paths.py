"""Framework-scoped storage paths for reusable evidence and probe caches.

Paths live under ``state_dir()/<framework>/idioms/`` (``.robocommons``),
independent of the package layout, so moving modules does not discard learned
state.
"""
from __future__ import annotations

from pathlib import Path


def framework_state_root(subdir: str) -> Path:
    """``state_dir()/<framework>/idioms/<subdir>``: learned state outside the package tree.

    Keyed by the active framework, so like-named asset classes in two
    frameworks never share learned state."""
    from robocommons.core.env import state_dir
    root = state_dir()
    try:
        from robocommons.core.framework import active_framework
        fw = str(getattr(active_framework(), "name", "default"))
    except Exception:
        fw = "default"
    return Path(root) / fw / "idioms" / subdir
