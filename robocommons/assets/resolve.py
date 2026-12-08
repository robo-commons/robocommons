"""Resolve an asset class name to its Prop class; list a preset's native props.

Shared by the IR builder and the scene tools so both resolve classes the same
way. The fallback scan covers the active framework's prop modules, never a
list of asset names.
"""
from __future__ import annotations

from contextlib import suppress
import importlib
from typing import Optional, Tuple


def preset_asset_types(preset: str) -> tuple[type, ...]:
    """Prop classes in the active framework's ``preset``, read without booting the scene."""
    if not preset:
        return ()
    from robocommons.core.framework import active_framework
    discover = getattr(active_framework(), "preset_asset_types", None)
    try:
        return tuple(discover(preset)) if callable(discover) else ()
    except FileNotFoundError:
        return ()  # a missing preset offers no native props; runtime still checks


def _candidate_modules() -> tuple:
    """Every module in the active framework's prop package; () if it has none."""
    import pkgutil
    try:
        from robocommons.core.framework import active_framework
        props_pkg = active_framework().prop_package()
        if props_pkg is None:
            return ()
        return tuple(
            f"{props_pkg.__name__}.{m.name}"
            for m in pkgutil.iter_modules(props_pkg.__path__)
        )
    except Exception:
        return ()


def resolve_prop_class(
    class_name: str, module: str = "",
) -> Tuple[Optional[type], str]:
    """Resolve ``class_name`` to a Prop class.

    Returns ``(cls, resolved_module)``; ``(None, "")`` when unresolvable.

    Tries the ``module`` hint, then the AssetRegistry entry's ``import_path``,
    then every module in the active framework's prop package.
    """
    cls: Optional[type] = None
    resolved_module = ""
    if module:
        with suppress(ImportError):
            mod = importlib.import_module(module)
            cls = getattr(mod, class_name, None)
            if cls is not None:
                resolved_module = module
    if cls is None:
        try:
            from robocommons.assets import get_registry
            reg = get_registry()
            if hasattr(reg, "get_all_assets"):
                info = reg.get_all_assets().get(class_name)
                if info is not None and getattr(info, "import_path", ""):
                    try:
                        mod = importlib.import_module(info.import_path)
                        cls = getattr(mod, class_name, None)
                        resolved_module = info.import_path
                    except ImportError:
                        cls = None
        except Exception:
            cls = None
    if cls is None:
        for cand_mod in _candidate_modules():
            try:
                mod = importlib.import_module(cand_mod)
                cand = getattr(mod, class_name, None)
                if cand is not None:
                    cls = cand
                    resolved_module = cand_mod
                    break
            except Exception:
                continue  # a broken sibling module never blocks the scan
    return cls, resolved_module


__all__ = ["preset_asset_types", "resolve_prop_class"]
