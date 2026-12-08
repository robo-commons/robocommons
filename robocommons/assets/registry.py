"""
Asset Registry - Core Registry Class

:class:`AssetRegistry` holds the active framework's built-in assets by name,
filled by the framework descriptor's optional ``register_builtin_assets``
hook. :func:`load_calibration` reads measured dimensions from
``calibration.json`` for those hooks.
"""

from contextlib import suppress
import json
import logging
from pathlib import Path
from typing import Dict, Optional

from robocommons.assets.types import (
    AssetDimensions,
    AssetInfo,
)
# Imported for its side effect: loading the package registers the capabilities.
from robocommons.assets.capability_interfaces import KINEMATIC, PLACEABLE_SURFACE  # noqa: F401

logger = logging.getLogger(__name__)

_CALIBRATION_PATH = Path(__file__).parent / "calibration.json"

# Cache for the default calibration file only.
_calibration_cache: Optional[dict] = None


def load_calibration(path: Optional[Path] = None) -> dict:
    """Load calibration data from ``path``, default ``calibration.json`` beside this module.

    Returns entries keyed by asset name, plus top-level keys like
    ``table_surface_z``. The default file is read once and cached.
    """
    global _calibration_cache
    effective_path = path or _CALIBRATION_PATH
    if _calibration_cache is not None and path is None:
        return _calibration_cache
    with open(effective_path) as f:
        data = json.load(f)
    if path is None:
        _calibration_cache = data
    return data


def _dimensions_from_calibration(entry: dict) -> AssetDimensions:
    """Build :class:`AssetDimensions` from one calibration entry."""
    return AssetDimensions(
        half_extents=tuple(entry["half_extents"]),
        full_size=tuple(entry["full_size"]),
        base_z=entry["base_z"],
        stacking_z_increment=entry["stacking_z_increment"],
        min_spacing=entry["min_spacing"],
        # Reference-bench defaults when calibration has no workspace;
        # derive from measured robot reach to remove them.
        workspace_x=tuple(entry.get("workspace_x", (0.40, 0.70))),
        workspace_y=tuple(entry.get("workspace_y", (-0.25, 0.25))),
    )


class AssetRegistry:
    """
    The active framework's built-in assets, keyed by class name.

    Usage:
        registry = AssetRegistry()
        cube_info = registry.get_asset("ColoredCube")
    """

    def __init__(self):
        self._assets: Dict[str, AssetInfo] = {}
        # Built-in assets come from the active framework's optional
        # register_builtin_assets hook; core holds no framework asset data.
        _fw = None
        with suppress(Exception):
            from robocommons.core.framework import active_framework
            _fw = active_framework()
        _hook = getattr(_fw, "register_builtin_assets", None)
        if callable(_hook):
            try:
                _hook(self)
            except Exception:
                logger.warning("register_builtin_assets hook failed",
                               exc_info=True)
        elif _fw is None:
            # No active framework: use the default descriptor's hook, or
            # start empty with a warning.
            try:
                from robocommons.core.framework import resolve_framework
                _default = resolve_framework(None)
                _dhook = getattr(_default, "register_builtin_assets", None)
                if callable(_dhook):
                    _dhook(self)
            except Exception:
                logger.warning(
                    "no framework resolvable — registry starts empty "
                    "(manifests + unseen-asset registration only)",
                    exc_info=True)
        # A framework without the hook has no built-in assets.

    def get_asset(self, name: str) -> Optional[AssetInfo]:
        """Get asset info by name"""
        return self._assets.get(name)

    def get_all_assets(self) -> Dict[str, AssetInfo]:
        """Get all registered assets"""
        return self._assets.copy()


_registries: Dict[str, AssetRegistry] = {}


def _active_framework_key() -> str:
    """Resolve the cache key for the currently active framework."""
    with suppress(Exception):
        from robocommons.core.framework import active_framework
        fw = active_framework()
        name = getattr(fw, "name", None)
        if name:
            return str(name)
    with suppress(Exception):
        from robocommons.core.framework import resolve_framework
        default_fw = resolve_framework(None)
        name = getattr(default_fw, "name", None)
        if name:
            return str(name)
    return "default"


def get_registry() -> AssetRegistry:
    """Return the cached :class:`AssetRegistry` scoped to the active framework."""
    key = _active_framework_key()
    reg = _registries.get(key)
    if reg is None:
        reg = AssetRegistry()
        _registries[key] = reg
    return reg


def invalidate_registry(framework_name: Optional[str] = None) -> None:
    """Evict the cached :class:`AssetRegistry` for ``framework_name`` (or all when ``None``)."""
    if framework_name is None:
        _registries.clear()
    else:
        _registries.pop(framework_name, None)
