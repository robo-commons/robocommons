"""Measure an asset's placement affordances by spawning it once.

Whether "put the plate on the tray" means ``on_surface`` or ``inside`` depends
on whether the tray has a cavity, and for a mesh-backed asset static XML
analysis cannot tell: the shape is in the mesh. :func:`measure_asset_affordances`
spawns the asset alone (through the scene tools' ``_spawn_scene_handler``),
measures its support region (the framework's ``measure_support_region``) and
its rim height (a downward ray at the AABB centre), and classifies it as
``"surface"`` or ``"container"``. The record also carries the measured XY
footprint. Records are cached per framework and class, in memory and on disk,
so the spawn happens once.

The IR builder checks that items placed on a surface fit its footprint, and the
constraint renderer looks for a measured surface to support a stack.
:func:`cached_affordances` reads the cache without spawning.
"""
from __future__ import annotations

from contextlib import suppress
from typing import Any, Dict, Optional

# In-process cache; the disk cache below persists across processes. Both are
# keyed by framework so same-named classes never share measurements.
_CACHE: Dict[str, Dict[str, Any]] = {}


def _fw_key(asset_class: str) -> str:
    try:
        from robocommons.core.framework import framework_name
        return f"{framework_name() or ''}:{asset_class}"
    except Exception:
        return f":{asset_class}"


def _disk_cache_path(asset_class: str):
    """``{state_dir}/affordance_cache/{framework}/{class}[-{xmlhash}].json``.

    The 8-char hash of the registered XML, when known, makes an XML change
    re-measure."""
    from pathlib import Path
    from robocommons.core.env import state_dir
    root = state_dir()
    safe = "".join(c for c in asset_class if c.isalnum() or c in "._-")
    suffix = ""
    try:
        import hashlib
        from robocommons.assets import get_registry
        extras = getattr(get_registry(), "_registration_extras", {}) or {}
        xml_path = (extras.get(asset_class) or {}).get("xml_path")
        if xml_path and Path(xml_path).is_file():
            digest = hashlib.sha256(
                Path(xml_path).read_bytes()[:65536]).hexdigest()[:8]
            suffix = f"-{digest}"
    except Exception:
        suffix = ""
    # Scoped by framework name ("unscoped" when none is active).
    try:
        from robocommons.core.framework import framework_name
        _fw = "".join(c for c in (framework_name() or "unscoped")
                      if c.isalnum() or c in "._-") or "unscoped"
    except Exception:
        _fw = "unscoped"
    return (Path(root) / "affordance_cache" / _fw
            / f"{safe}{suffix}.json")

# Rim height (m) at or above which an asset encloses a tabletop object (place IN)
# rather than supports it (place ON). Measured on collision geometry, so a
# convex-filled "container" reads ~0 and is a surface. Current kitchen dishware
# reads < 0.021 m; a real open cavity reads far above this.
_CONTAINER_RIM_M = 0.04


def _container_rim_threshold(z_extent) -> float:
    """Container threshold in metres: half the asset's height, clamped to [0.025, 0.04].

    Lets a short open vessel (an espresso cup, ~0.06 m tall) count as a
    container; the 0.025 m floor keeps convex-filled dishware (< 0.021 m) a
    surface. Returns _CONTAINER_RIM_M when the height is unknown."""
    if not z_extent or z_extent <= 0:
        return _CONTAINER_RIM_M
    return max(0.025, min(_CONTAINER_RIM_M, 0.5 * float(z_extent)))


def _measure_rim_height(prop):
    """Return ``(rim, z_extent)`` in metres, or ``(None, None)`` on failure.

    rim is the AABB top minus the first solid hit of a downward ray at the XY
    centre. The ray passes an open top and hits the inner floor, so a deep bin
    has a large rim and a flat tray ~0."""
    try:
        import mujoco
        import numpy as np
        # Framework-routed AABB (descriptor.world_aabb).
        from robocommons.core.framework import active_framework
        _wa = getattr(active_framework(), "world_aabb", None)
        ab = _wa(prop) if callable(_wa) else None
        if ab is None:
            return None, None
        mn, mx = ab
        cx, cy, top = (mn[0] + mx[0]) / 2.0, (mn[1] + mx[1]) / 2.0, float(mx[2])
        z_extent = float(mx[2]) - float(mn[2])
        m = getattr(prop, "model", None)
        d = getattr(prop, "data", None)
        if m is None or d is None:
            phys = prop._mojo.physics
            m = phys.model.ptr if hasattr(phys.model, "ptr") else phys.model
            d = phys.data.ptr if hasattr(phys.data, "ptr") else phys.data
        else:
            m = m.ptr if hasattr(m, "ptr") else m
            d = d.ptr if hasattr(d, "ptr") else d
        with suppress(Exception):
            mujoco.mj_forward(m, d)
        origin_z = top + 0.10
        pnt = np.array([float(cx), float(cy), origin_z], dtype=np.float64)
        vec = np.array([0.0, 0.0, -1.0], dtype=np.float64)
        gid = np.zeros(1, dtype=np.int32)
        dist = mujoco.mj_ray(m, d, pnt, vec, None, 1, -1, gid)
        if dist is None or dist < 0 or int(gid[0]) < 0:
            return None, None
        floor_z = origin_z - float(dist)
        return max(0.0, top - floor_z), z_extent
    except Exception:
        return None, None


def cached_affordances(asset_class: str) -> Optional[Dict[str, Any]]:
    """The cached record for ``asset_class`` from memory or disk, else None.

    Never spawns, so it is safe at registration and manifest-load time, where a
    MuJoCo spawn per asset would be too slow."""
    if _fw_key(asset_class) in _CACHE:
        return _CACHE[_fw_key(asset_class)]
    _dp = _disk_cache_path(asset_class)
    if _dp is not None and _dp.is_file():
        try:
            import json as _json
            return _json.loads(_dp.read_text())
        except Exception:
            return None
    return None


def _write_back_measured_dims(asset_class: str, record: Dict[str, Any]) -> None:
    """Replace an auto-registered asset's 0.2 m placeholder XY size with the measured one.

    Only assets whose notes carry the auto-registration marker are touched;
    authored dimensions and Z stay as registered. Errors are ignored."""
    half = record.get("aabb_half_extents_xy")
    if not half or len(half) != 2:
        return
    with suppress(Exception):
        from robocommons.assets import get_registry
        info = get_registry().get_all_assets().get(asset_class)
        if info is None:
            return
        notes = getattr(info, "notes", None) or []
        if not any("AUTO-REGISTERED unseen asset" in str(n) for n in notes):
            return
        dims = info.dimensions
        hx, hy = float(half[0]), float(half[1])
        hz = float(dims.half_extents[2])
        dims.half_extents = (round(hx, 4), round(hy, 4), hz)
        dims.full_size = (round(2 * hx, 4), round(2 * hy, 4),
                          float(dims.full_size[2]))
        dims.min_spacing = round(max(2 * hx, 2 * hy) + 0.02, 4)


def measure_asset_affordances(asset_class: str) -> Dict[str, Any]:
    """Spawn ``asset_class`` once, measure its support surface and rim, and
    classify it. Cached per framework and class. Returns:

        {
          "asset_class": str,
          "has_support_surface": bool,   # things can be placed on it
          "rim_height": float | None,    # metres from AABB top down to the centre floor
          "placement_kind": str | None,  # "surface" | "container" from rim_height
          "aabb_half_extents_xy": [hx, hy] | None,  # support-region XY half-extents
          "measured": bool,              # False: spawn or measurement failed
        }

    On any failure returns the record with ``measured=False``; callers should
    not act on an unmeasured record. Only measured records are written to disk.
    For an auto-registered asset, also writes the measured XY size into its
    registry dimensions.
    """
    if _fw_key(asset_class) in _CACHE:
        return _CACHE[_fw_key(asset_class)]
    # The measurement is deterministic, so the disk cache spawns once across processes.
    _dp = _disk_cache_path(asset_class)
    if _dp is not None and _dp.is_file():
        with suppress(Exception):
            import json as _json
            rec = _json.loads(_dp.read_text())
            # Records without aabb_half_extents_xy are outdated; re-measure once.
            if "aabb_half_extents_xy" in rec:
                _CACHE[_fw_key(asset_class)] = rec
                return rec

    record: Dict[str, Any] = {
        "asset_class": asset_class,
        "has_support_surface": False,
        "rim_height": None,     # measured wall height above center floor
        "placement_kind": None, # "surface" | "container" from rim_height
        "aabb_half_extents_xy": None,  # [hx, hy] world AABB at rest (capacity gate)
        "measured": False,
    }
    scene_id: Optional[str] = None
    try:
        from robocommons.tools.mujoco_scene_tools import (
            _spawn_scene_handler,
            _iter_props,
            get_scene_manager,
        )

        out = _spawn_scene_handler(asset_class=asset_class)
        if not out.get("ok"):
            return record
        scene_id = out.get("scene_id")
        mgr = get_scene_manager()
        env = mgr.get(scene_id).env
        # The target is the spawned asset, not the table.
        props = _iter_props(env)
        target = None
        for name, p in props.items():
            if type(p).__name__ == asset_class:
                target = p
                break
        if target is None:
            # Class name differs: take the first non-static prop, since the
            # support surface is static.
            for name, p in props.items():
                with suppress(Exception):
                    if hasattr(p, "is_static") and p.is_static():
                        continue
                target = p
                break
        if target is None:
            return record

        from robocommons.core.framework import active_framework as _af_msr
        _msr = getattr(_af_msr(), "measure_support_region", None)
        support = _msr(target) if callable(_msr) else None

        # Rim height separates surface from container; cavity depth cannot (a
        # flat tray reads deeper than a bin) and the support region is the AABB
        # top for both.
        rim, _z_ext = _measure_rim_height(target)
        # Based on collision geometry: a convex-filled bin reads ~0 and is a
        # surface, since nothing can sit inside a solid hull. None if unmeasured.
        placement_kind = None
        if rim is not None:
            placement_kind = (
                "container" if rim >= _container_rim_threshold(_z_ext)
                else "surface"
            )
        # The support region's XY half-extents are both the asset's footprint
        # and its capacity for things placed on it.
        half_xy = None
        if support and isinstance(support.get("half_extents"), (list, tuple)):
            with suppress(TypeError, ValueError, IndexError):
                hx, hy = float(support["half_extents"][0]), float(
                    support["half_extents"][1])
                if hx > 0 and hy > 0:
                    half_xy = [hx, hy]
        record.update(
            has_support_surface=bool(support),
            rim_height=rim,
            placement_kind=placement_kind,
            aabb_half_extents_xy=half_xy,
            measured=True,
        )
        _write_back_measured_dims(asset_class, record)
        return record
    except Exception:
        return record  # fail-open
    finally:
        if scene_id is not None:
            with suppress(Exception):
                get_scene_manager().close(scene_id)
        _CACHE[_fw_key(asset_class)] = record
        # Persist only real measurements so a transient failure is retried.
        if record.get("measured") and _dp is not None:
            with suppress(Exception):
                import json as _json
                _dp.parent.mkdir(parents=True, exist_ok=True)
                _dp.write_text(_json.dumps(record))

