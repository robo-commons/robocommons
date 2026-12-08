"""Sample non-overlapping object poses on a support region from measured footprints.

High-level entry point:

- :func:`sample_placement_poses`: draw collision-free ``(x, y, z, qw, qx, qy, qz)``
  poses for a sequence of props over a rectangular support region using
  bounded rejection sampling against static obstacles, previously placed props,
  and optional camera-frustum / arm-reach constraints.

Low-level geometric helpers:

- :func:`obb_overlap_depth`: separating-axis penetration depth between two
  yawed 2D oriented bounding boxes.
- :func:`_quat_yaw`, :func:`_deflate_aabb_halves`, :func:`_prop_world_aabb`:
  recover body-frame XY half-extents and yaw from world AABBs and quaternions.
"""
from __future__ import annotations

from contextlib import suppress
import math
from typing import Optional, Sequence, Tuple

import numpy as np

from robocommons.core.errors import PlacementSamplingError




def _quat_yaw(quat) -> Optional[float]:
    """Yaw (rad) of a (w, x, y, z) quaternion, or None if invalid or tilted over 10°.

    A tilted prop's world AABB is not a yawed rectangle, so callers keep the AABB."""
    try:
        w, x, y, z = (float(v) for v in quat)
    except (TypeError, ValueError):
        return None
    n2 = w * w + x * x + y * y + z * z
    if not (n2 > 0.0 and math.isfinite(n2)):
        return None
    w, x, y, z = (v / math.sqrt(n2) for v in (w, x, y, z))
    if 1.0 - 2.0 * (x * x + y * y) < 0.9848:  # rotated z·ẑ ≥ cos(10°)
        return None
    return math.atan2(2.0 * (w * z + x * y), 1.0 - 2.0 * (y * y + z * z))


def _deflate_aabb_halves(halves, yaw) -> Optional[Tuple[float, float]]:
    """Body half-extents (a, b) recovered from a yawed rect's world-AABB halves, or None.

    Inverts Wx = a|c| + b|s|, Wy = a|s| + b|c|. None near 45° (singular) or when
    the result is non-physical, so the caller keeps the AABB."""
    c, s = abs(math.cos(yaw)), abs(math.sin(yaw))
    det = c * c - s * s
    if abs(det) < 0.1:
        return None
    a = (c * float(halves[0]) - s * float(halves[1])) / det
    b = (c * float(halves[1]) - s * float(halves[0])) / det
    if not (a > 0.0 and b > 0.0 and math.isfinite(a) and math.isfinite(b)):
        return None
    return (a, b)


def obb_overlap_depth(pa, ha, yaw_a, pb, hb, yaw_b) -> float:
    """Penetration depth of two yawed 2D rectangles — separating-axis test
    over the 4 edge normals (exact for rectangles). > 0 = true overlap
    (min translation along a face normal); <= 0 = separated, and |depth|
    is the widest single-axis gap (so depth < -clr ⇔ some axis clears
    clr). Reduces to the min per-axis AABB deficit when both yaws are 0."""
    ca, sa = math.cos(yaw_a), math.sin(yaw_a)
    cb, sb = math.cos(yaw_b), math.sin(yaw_b)
    ua, va = (ca, sa), (-sa, ca)
    ub, vb = (cb, sb), (-sb, cb)
    dx, dy = float(pb[0]) - float(pa[0]), float(pb[1]) - float(pa[1])
    depth = math.inf
    for nx, ny in (ua, va, ub, vb):
        ra = (float(ha[0]) * abs(ua[0] * nx + ua[1] * ny)
              + float(ha[1]) * abs(va[0] * nx + va[1] * ny))
        rb = (float(hb[0]) * abs(ub[0] * nx + ub[1] * ny)
              + float(hb[1]) * abs(vb[0] * nx + vb[1] * ny))
        depth = min(depth, ra + rb - abs(dx * nx + dy * ny))
    return depth


def _prop_world_aabb(prop):
    """Forward-consistent world AABB for any prop type: RoboEval prop
    (``_forward_consistent_aabb``), raw ``MeasuredProp`` (``_aabb``), or a
    mojo-bindable body (``placement._world_aabb``). None when unmeasurable."""
    fn = getattr(prop, "_forward_consistent_aabb", None)
    if fn is not None:
        with suppress(Exception):
            bb = fn()
            if bb is not None:
                return bb
    fn = getattr(prop, "_aabb", None)
    if callable(fn):
        with suppress(Exception):
            bb = fn()
            if bb is not None:
                return bb
    try:
        from robocommons.core.placement import _world_aabb
        return _world_aabb(prop)
    except Exception:
        return None


def sample_placement_poses(
    env,
    surface,
    props: Sequence,
    *,
    region: Optional[tuple] = None,
    margin: float = 0.0,
    clearance: float = 0.005,
    max_attempts: int = 2000,
    rng=None,
    occupied: Optional[list] = None,
    accept_fn=None,
) -> list:
    """Sample world-space XYZ poses in input order, with a 5 mm settling gap.

    ``env`` resolves the surface region and height; props supply measured XY
    half-extents and vertical radius. Coordinates, margin and clearance are
    meters. The default RNG is ``env.np_random``, or NumPy's global fallback.

    Footprints are inset from the region. An oversized axis may instead be
    centered when the surface spans at least half the object width; this allows
    overhang and does not certify stable support. A non-fitting prop may be
    rotated 90 degrees in place if that improves fit. Larger props sample first.
    AABB overlap tests use oriented rectangles when recoverable from pure yaw.

    ``max_attempts`` bounds each prop at each of four clearance levels in each
    restart. PLACEMENT_RESTART_ROUNDS defaults to 40; PLACEMENT_MAX_DRAWS
    bounds total XY candidates (default 120000). Both must be positive. Gaps
    relax toward touching; downstream physics and reachability remain required.

    ``occupied`` entries are (x, y, radius) or (x, y, half_x, half_y).
    ``accept_fn(prop, xyz)`` must leave the scene unchanged. Python/NumPy False
    vetoes a candidate, with at most 60 vetoes per call. True/None accepts the
    first candidate; numeric costs rank up to eight candidates, accepting the
    best available even if the pool is partial.

    Raises PlacementSamplingError when the bounded search fails, or ValueError
    for an invalid budget, unresolved region or unsupported footprint size.
    Search exhaustion does not prove spatial infeasibility.
    """
    if max_attempts <= 0:
        raise ValueError("max_attempts must be positive")

    if region is None:
        # Default to the resolved workspace region; explicit regions remain authoritative.
        region = env._resolve_placement_region(surface)
    (x_min, x_max), (y_min, y_max) = region
    top_z = env._resolve_surface_top_z(surface, props)

    # Use the episode RNG when available to preserve seeded resets.
    rng = rng if rng is not None else getattr(env, "np_random", None)

    def _uniform(lo: float, hi: float) -> float:
        if rng is not None:
            return float(rng.uniform(lo, hi))
        return float(np.random.uniform(lo, hi))

    # Keep already settled props as occupied footprints during resampling.
    seed_accepted, seed_halves = [], []
    for x, y, *extents in occupied or []:
        if len(extents) not in (1, 2):
            raise ValueError("Occupied footprint requires (x,y,r) or (x,y,hx,hy)")
        hx, hy = extents if len(extents) == 2 else extents * 2
        x, y, hx, hy = map(float, (x, y, hx, hy))
        if not np.all(np.isfinite([x, y, hx, hy])) or hx < 0 or hy < 0:
            raise ValueError("Occupied footprint needs finite coordinates and nonnegative extents")
        seed_accepted.append((x, y, top_z))
        seed_halves.append((hx, hy))
    n_seed = len(seed_accepted)
    def _xy_halves(prop):
        """Read world-AABB half-extents, falling back to the prop radius."""
        r = float(getattr(prop, "footprint_radius", 0.0) or 0.0)
        hx = hy = r
        with suppress(Exception):
            bb = _prop_world_aabb(prop)
            if bb is not None:
                ext = np.asarray(bb[1], float) - np.asarray(bb[0], float)
                if np.all(np.isfinite(ext[:2])) and ext[0] > 0 and ext[1] > 0:
                    hx, hy = float(ext[0]) / 2.0, float(ext[1]) / 2.0
        return hx, hy

    prop_bounds = []
    for prop in props:
        r_z = float(getattr(prop, "footprint_radius_z", 0.0) or 0.0)
        hx, hy = _xy_halves(prop)
        # Use measured per-axis insets instead of a circumscribed circle.
        prop_bounds.append((prop, hx, hy, hx, hy, r_z))

    # Rotate only a non-fitting footprint; an already fitting yaw may carry task meaning.
    x_span, y_span = float(x_max - x_min), float(y_max - y_min)

    def _full_fit(a: float, b: float) -> bool:
        return x_span >= 2.0 * a and y_span >= 2.0 * b

    def _viable(a: float, b: float) -> bool:   # the hard-fail complement below
        return x_span >= a and y_span >= b

    for k, (prop, hx, hy, ex, ey, r_z) in enumerate(prop_bounds):
        if _full_fit(ex, ey) or not (
                _full_fit(ey, ex) or (not _viable(ex, ey) and _viable(ey, ex))):
            continue  # fits as-is, or rotating would not help either
        with suppress(Exception):  # fail-open: the error below reports the actual region
            pos = np.asarray(prop.body.get_position(), float)
            q = np.asarray(prop.body.get_quaternion(), float)
            c = float(np.sqrt(0.5))
            qz = np.array([c * q[0] - c * q[3], c * q[1] - c * q[2],
                           c * q[2] + c * q[1], c * q[3] + c * q[0]])
            qz = qz / np.linalg.norm(qz)
            prop.set_pose(position=pos, quat=qz)
            # Preserve the fitted yaw when place_on restores the spawn orientation.
            with suppress(Exception):
                prop._fit_yaw_quat = tuple(float(v) for v in qz)
            nhx, nhy = _xy_halves(prop)
            prop_bounds[k] = (prop, nhx, nhy, nhx, nhy, r_z)

    def _prop_obb(entry):
        """Recover a body rectangle after fit rotation, or retain conservative AABB checks."""
        prop, hx, hy = entry[0], entry[1], entry[2]
        try:
            yaw = _quat_yaw(prop.body.get_quaternion())
        except Exception:
            yaw = None
        if yaw is None:
            return None
        body = _deflate_aabb_halves((hx, hy), yaw)
        return None if body is None else (yaw, body)

    prop_obb = [_prop_obb(e) for e in prop_bounds]

    # Place larger footprints first to avoid stranding them in small gaps.
    order = sorted(range(len(prop_bounds)),
                   key=lambda i: prop_bounds[i][1] * prop_bounds[i][2],
                   reverse=True)
    # Camera framing is preferred at the first two clearance levels.
    # Reach filtering applies wherever the sampling rectangle intersects the reach disk.
    _fbasis = None
    try:
        from robocommons.core.control import camera_basis, point_in_frustum
        _fm = getattr(env, "model", None)
        _fd = getattr(env, "data", None)
        if _fm is not None and _fd is not None:
            _fbasis = camera_basis(_fm, _fd,
                                   getattr(env, "_rig_cam", None))
    except Exception:
        _fbasis = None
    _brfn = getattr(env, "_reach_base_and_radius", None)
    _disk = _brfn() if callable(_brfn) else None
    last_fail = ""
    from robocommons.core.env import genv as _genv
    _rounds = int(_genv("PLACEMENT_RESTART_ROUNDS", "40") or "40")
    if _rounds <= 0:
        raise ValueError("PLACEMENT_RESTART_ROUNDS must be positive")
    # This conservative AABB-area check ignores scene-wide occupied seeds;
    # including seeds outside this region would overestimate its occupancy.
    _need = sum(4.0 * b[1] * b[2] for b in prop_bounds)
    _have = max(float(x_span) * float(y_span), 1e-9)
    if _need > _have:
        raise PlacementSamplingError(
            f"region over-subscribed: {len(prop_bounds)} prop(s) need "
            f">= {_need:.3f} m^2 even touching but the placeable region is "
            f"only {_have:.3f} m^2 (x_span={x_span:.3f}, y_span={y_span:.3f}) "
            "— this region cannot fit the current footprints. Inspect the "
            "original bounds, reach clipping and pose; choose another allowed "
            "stance, orientation or region while preserving the requested task.")
    _draw_budget = int(_genv("PLACEMENT_MAX_DRAWS", "120000") or "120000")
    if _draw_budget <= 0:
        raise ValueError("PLACEMENT_MAX_DRAWS must be positive")
    _draws = 0
    _vetoes = 0
    _budget_hit = False
    for _round in range(_rounds):
        if _draws >= _draw_budget:
            _budget_hit = True
            break
        accepted = list(seed_accepted)
        halves = list(seed_halves)
        # Occupied bounds are already in world axes; no yaw refinement needed.
        obbs: list = [None] * n_seed
        slot_of = {}
        failed = False
        for _oi in order:
            prop, hx, hy, ex, ey, r_z = prop_bounds[_oi]
            lo_x, hi_x = x_min + ex + margin, x_max - ex - margin
            lo_y, hi_y = y_min + ey + margin, y_max - ey - margin
            # Allow centered overhang when the surface spans at least half the object width.
            if lo_x > hi_x:
                if (x_max - x_min) >= ex:
                    lo_x = hi_x = (x_min + x_max) / 2.0
                else:
                    raise ValueError(
                        f"sample_placement_poses: {type(prop).__name__} "
                        f"edge_insets=({ex:.3f},{ey:.3f}) "
                        f"(+margin={margin:.3f}) exceeds region "
                        f"x=[{x_min:.3f},{x_max:.3f}] "
                        f"y=[{y_min:.3f},{y_max:.3f}]"
                    )
            if lo_y > hi_y:
                if (y_max - y_min) >= ey:
                    lo_y = hi_y = (y_min + y_max) / 2.0
                else:
                    raise ValueError(
                        f"sample_placement_poses: {type(prop).__name__} "
                        f"edge_insets=({ex:.3f},{ey:.3f}) "
                        f"(+margin={margin:.3f}) exceeds region "
                        f"x=[{x_min:.3f},{x_max:.3f}] "
                        f"y=[{y_min:.3f},{y_max:.3f}]"
                    )
            placed = False
            # Measure the reach radius once; footprint lookup may traverse native geometry.
            rr = None
            if _disk is not None:
                from robocommons.core.placement_ops._shared import \
                    _selected_interaction_points, reach_disk_radius
                # Exact parts own reach checks downstream; the assembly still owns collision bounds.
                if not _selected_interaction_points(env, prop):
                    rr = reach_disk_radius(
                        _disk[2], getattr(prop, "footprint_radius", 0.0))
            # Skip strict levels when no point in the rectangle lies inside the reach disk.
            _strict_ok = True
            if rr is not None:
                _dbx, _dby, _dbr = _disk
                _ndx = max(lo_x - _dbx, 0.0, _dbx - hi_x)
                _ndy = max(lo_y - _dby, 0.0, _dby - hi_y)
                _strict_ok = (_ndx * _ndx + _ndy * _ndy) <= rr * rr
            # Rank accepted numeric-cost candidates across clearance levels.
            _best = None
            _bn = 0
            for _ci, clr in enumerate(
                    (clearance, clearance * 0.5, clearance * 0.25, 0.0)):
                if _ci < 2 and not _strict_ok:
                    continue
                for _ in range(max_attempts):
                    if _draws >= _draw_budget:
                        _budget_hit = True
                        break
                    _draws += 1
                    x, y = _uniform(lo_x, hi_x), _uniform(lo_y, hi_y)
                    if _ci < 2 and _fbasis is not None and not point_in_frustum(
                            _fbasis, (x, y, top_z)):
                        continue
                    # Keep reachable centers at every level. A wholly disjoint region is left
                    # to downstream reach checks, preserving the supported placement fallback.
                    if _strict_ok and rr is not None:
                        _dbx, _dby, _ = _disk
                        if ((x - _dbx) ** 2 + (y - _dby) ** 2) > rr ** 2:
                            continue
                    ok = True
                    for (px, py, _pz), (phx, phy), pobb in zip(
                            accepted, halves, obbs):
                        if (abs(x - px) <= hx + phx + clr
                                and abs(y - py) <= hy + phy + clr):
                            # Refine AABB conflicts with exact rectangle separation when both yaws are known.
                            cobb = prop_obb[_oi]
                            if cobb is not None and pobb is not None:
                                (ya, hba), (yb, hbb) = cobb, pobb
                                if obb_overlap_depth(
                                        (x, y), hba, ya,
                                        (px, py), hbb, yb) < -clr:
                                    continue
                            ok = False
                            break
                    if ok:
                        if accept_fn is not None:
                            _res = accept_fn(
                                prop, (x, y, top_z + r_z + 0.005))
                            if isinstance(_res, (bool, np.bool_)) and not _res:
                                _vetoes += 1
                                if _vetoes >= 60:
                                    raise PlacementSamplingError(
                                        f"contact-veto budget exhausted "
                                        f"({_vetoes} contact-penetrating "
                                        f"candidates): the region overlaps "
                                        f"geometry the occupancy seed cannot "
                                        f"see — use a different surface/"
                                        f"region or an explicit position")
                                continue
                            if _res is not None and not isinstance(
                                    _res, (bool, np.bool_)):
                                _bn += 1
                                if _best is None or float(_res) < _best[0]:
                                    _best = (float(_res), x, y)
                                # Pool at most eight accepted numeric-cost candidates.
                                if _bn < 8:
                                    continue
                                x, y = _best[1], _best[2]
                        slot_of[_oi] = len(accepted)
                        # A 5 mm drop gap lets contact settle without spawning inside scanned meshes.
                        accepted.append((x, y, top_z + r_z + 0.005))
                        halves.append((hx, hy))
                        obbs.append(prop_obb[_oi])
                        placed = True
                        break
                if placed or _budget_hit:
                    break
            if not placed and _best is not None:
                # A partial cost pool can still supply a valid candidate.
                x, y = _best[1], _best[2]
                slot_of[_oi] = len(accepted)
                accepted.append((x, y, top_z + r_z + 0.005))
                halves.append((hx, hy))
                obbs.append(prop_obb[_oi])
                placed = True
            if not placed:
                def _pnm(p):
                    try:
                        import mujoco as _mj
                        return _mj.mj_id2name(
                            p.model, _mj.mjtObj.mjOBJ_BODY,
                            int(p.body_id)) or type(p).__name__
                    except Exception:
                        return type(p).__name__
                last_fail = (
                    f"{_pnm(prop)} found no collision-free pose "
                    f"after {max_attempts} attempts even TOUCHING "
                    f"(placed={len(accepted)}/{n_seed + len(props)}, "
                    f"n_seed={n_seed}, seeds="
                    f"{[(round(sx, 2), round(sy, 2), *(round(h, 2) for h in sh)) for (sx, sy, _z), sh in zip(seed_accepted, seed_halves)]}, "
                    f"draw_order={[_pnm(prop_bounds[i][0]) for i in order]}, "
                    f"region x=[{x_min:.3f},{x_max:.3f}] "
                    f"y=[{y_min:.3f},{y_max:.3f}], "
                    f"half_extents=({hx:.3f},{hy:.3f}))"
                )
                failed = True
                break
        if not failed:
            # Return new poses in input order, excluding occupancy seeds.
            return [np.array(accepted[slot_of[i]])
                    for i in range(len(prop_bounds))]
    raise PlacementSamplingError(
        f"{last_fail} — after "
        + (f"exhausting the {_draw_budget} draw budget ({_draws} draws)"
           if _budget_hit else f"{_rounds} full redraw rounds")
        + "; no placement found within this bounded search and its conservative "
          "footprint constraints; this does not prove spatial infeasibility. "
          "Inspect measured obstacle bounds, reach and supported orientations."
        # A wider rectangle helps only where it intersects the reach disk.
        + (f" Draws were confined to the reach disk (r={_disk[2]:.2f} m from "
           f"base ({_disk[0]:.2f},{_disk[1]:.2f})), so a wider region only "
           f"helps where it overlaps that disk."
           if _disk is not None else "")
    )
