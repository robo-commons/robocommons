"""Placement geometry measured from MuJoCo's collision geometry.

Ray casts (``mujoco.mj_ray``) and geom AABBs answer where a prop can sit:
the flat placeable part of a surface (``measure_free_placement_region``), a
prop's top face (``measure_support_region``), its footprint at a given
height (``measure_footprint_radius_in_band``), and how much of its underside
is supported (``support_fraction``, which unlike a center-over-footprint
test scores a prop balanced on a ledge as poorly supported). Results come
from the geometry the engine collides with, never from asset names, and a
function that cannot measure returns None so the caller can fall back.

RoboEval's ``roboeval/utils/support.py`` re-exports this module. Functions
that take a prop read it through a ``mojo`` physics handle:
  * ``prop.body.geoms``            → iterable of geoms, each ``.mjcf`` bindable
  * ``prop.body.mjcf.freejoint``   → the root freejoint element, or ``None``
  * ``prop.body.get_position()``   → world ``(x, y, z)``
  * ``prop._mojo.physics``         → the handle (or pass ``physics`` explicitly,
    as ``_geom_ids``/``measure_free_placement_region`` do)
  * the physics handle exposes ``.model[.ptr]``, ``.data[.ptr]``
    (``.contact[k].geom1/geom2``, ``.ncon``), ``.forward()``, ``.step()``,
    ``.bind(mjcf)`` → ``.aabb/.xmat/.xpos/.element_id/.qvel``.
``MeasuredProp`` has no such handle; the verbs wrap these calls in try/except
for it. ``mujoco`` is imported inside the functions.
"""
from __future__ import annotations

from contextlib import suppress
from typing import Any, Dict, Optional

import numpy as np

from robocommons.core.stability import REST_DRIFT_TOL_M


def clamp_xy_into_region(xy, region, radius=0.0):
    """Clamp ``xy`` into ``region``, inset by ``radius``, so the whole footprint stays inside.

    ``region`` is ``((x_min, x_max), (y_min, y_max))`` and ``radius`` is either
    a scalar footprint radius or per-axis ``(rx, ry)`` half-extents, in meters.
    Returns the nearest point of the inset region as ``(x, y)`` floats, so an
    in-bounds XY comes back unchanged and an out-of-bounds one stays on its
    side. When the footprint is wider than the region on either axis, returns
    ``xy`` unchanged rather than snap a too-big object to a corner.
    """
    (x_min, x_max), (y_min, y_max) = region
    if isinstance(radius, (list, tuple)) and len(radius) >= 2:
        rx, ry = float(radius[0] or 0.0), float(radius[1] or 0.0)
    else:
        rx = ry = float(radius or 0.0)
    lo_x, hi_x = x_min + rx, x_max - rx
    lo_y, hi_y = y_min + ry, y_max - ry
    if lo_x > hi_x or lo_y > hi_y:
        return float(xy[0]), float(xy[1])
    cx = min(max(float(xy[0]), lo_x), hi_x)
    cy = min(max(float(xy[1]), lo_y), hi_y)
    return cx, cy


def measure_free_placement_region(
    physics,
    region,
    surface_z: float,
    *,
    probe_height: float = 0.30,
    tol: float = 0.02,
    nx: int = 41,
    ny: int = 31,
    body_exclude: int = -1,
    anchor_xy=None,
    k: int = 1,
    keep_body: int = -1,
    cell_ok=None,
):
    """Largest flat placeable rectangle of a surface region, without walls, rims or backsplashes.

    A surface's bounding box can include a raised rim, a backsplash or a wall
    behind it; a prop placed over that band is pushed out while settling.
    This casts one downward ray per grid cell from ``probe_height`` above
    ``surface_z`` and keeps cells whose hit is within ``tol`` of the anchor
    plane: the hit at the region center (or ``anchor_xy``), or ``surface_z``
    if that is lower than the hit (a tray floor below its rim). Rays pass
    through free bodies and the robot, so the result does not depend on where
    props or the arm are. The largest all-flat rectangle wins, but one that
    contains the anchor is preferred if it has at least 70% of that area.

    Args:
        physics: handle with ``.model``/``.data`` (optionally ``.ptr``) and ``.forward()``.
        region: ``((x_min,x_max),(y_min,y_max))`` bounding box to refine.
        surface_z: expected resting-plane height (m).
        probe_height: ray start height above ``surface_z`` (m); must clear any wall.
        tol: a hit within this distance (m) of the anchor plane is flat.
        nx, ny: grid resolution.
        body_exclude: body id the rays ignore (default none).
        anchor_xy: anchor point instead of the region center, for compound
            fixtures whose center is off the placeable plateau.
        k: how many rectangles to return.
        keep_body: the support's body id. Only its subtree counts as support,
            not other welded geometry, and a non-flat anchor does not abort.
        cell_ok: optional ``(x, y) -> bool`` that vetoes cells rays misread.

    Returns:
        ``((x_min,x_max),(y_min,y_max))`` of the largest flat rectangle, or
        ``None`` when MuJoCo is unavailable, the region is degenerate, nothing
        is flat, or (without ``keep_body``) the anchor is not flat. With
        ``k > 1``, a list of up to ``k`` rectangles, largest first, none
        contained in another.
    """
    try:
        import mujoco
    except Exception:
        return None
    try:
        m = physics.model.ptr if hasattr(physics.model, "ptr") else physics.model
        d = physics.data.ptr if hasattr(physics.data, "ptr") else physics.data
        with suppress(Exception):
            physics.forward()
    except Exception:
        return None

    (x_min, x_max), (y_min, y_max) = region
    if not (x_max > x_min and y_max > y_min):
        return None
    xs = np.linspace(float(x_min), float(x_max), int(nx))
    ys = np.linspace(float(y_min), float(y_max), int(ny))
    z0 = float(surface_z) + float(probe_height)

    # Rays also skip actuated trees (the robot): the arm drifts between
    # measurements, and robot occupancy is handled by robot_occupancy_circles.
    # keep_body's subtree is never skipped, so a free prop can be the surface.
    from robocommons.core.control import body_geom_ids, support_top_hit
    keep_geoms = body_geom_ids(m, int(keep_body)) if int(keep_body) >= 0 else set()
    robot_roots: set = set()
    try:
        for a in range(int(m.nu)):
            if int(m.actuator_trntype[a]) != 0:  # 0 == mjTRN_JOINT
                continue
            j = int(m.actuator_trnid[a, 0])
            if 0 <= j < int(m.njnt):
                r = int(m.jnt_bodyid[j])
                while r != 0 and int(m.body_parentid[r]) != 0:
                    r = int(m.body_parentid[r])
                if r != 0:
                    robot_roots.add(int(r))
    except Exception:
        robot_roots = set()

    def _hit_z(x: float, y: float):
        # Only welded geometry defines the mask: re-cast below free-body and
        # robot hits, so the region does not depend on where props are parked.
        pnt = np.array([float(x), float(y), z0], dtype=np.float64)
        # collidable_only skips visual-only meshes.
        for _ in range(2 * int(m.ngeom)):
            measured = support_top_hit(m, d, (x, y), exclude_body=int(body_exclude),
                                       z_start=float(pnt[2]), collidable_only=True)
            if measured is None:
                return None
            hit, geom = measured
            try:
                bid = int(m.geom_bodyid[int(geom)])
                if int(geom) in keep_geoms:
                    return hit  # the requested support itself
                root = int(m.body_rootid[bid])
                jadr = int(m.body_jntadr[root])
                jnum = int(m.body_jntnum[root])
                free = jnum > 0 and any(
                    int(m.jnt_type[jadr + q]) == int(
                        mujoco.mjtJoint.mjJNT_FREE)
                    for q in range(jnum))
                cow = bid
                while cow != 0 and int(m.body_parentid[cow]) != 0:
                    cow = int(m.body_parentid[cow])
            except Exception:
                return hit  # model without raw arrays (mock): treat as welded
            if not free and cow not in robot_roots:
                return None if int(keep_body) >= 0 else hit
            pnt[2] = hit - 1e-4
        return None

    # Anchor the plane at the centre hit, not surface_z: a rimmed tray's
    # floor sits below its rim top. Only re-anchor downward; a hit above
    # surface_z is clutter. anchor_xy moves the anchor for compound fixtures
    # whose centre is off the placeable plateau.
    ci, cj = int(nx) // 2, int(ny) // 2
    if anchor_xy is not None:
        try:
            ci = int(np.argmin(np.abs(xs - float(anchor_xy[0]))))
            cj = int(np.argmin(np.abs(ys - float(anchor_xy[1]))))
        except Exception:
            ci, cj = int(nx) // 2, int(ny) // 2
    center_hit = _hit_z(float(xs[ci]), float(ys[cj]))
    if center_hit is None or center_hit > float(surface_z) + float(tol):
        if int(keep_body) < 0:
            return None  # no named support to search away from this anchor
        # A compound fixture may be hollow at its centre: measure at surface_z,
        # never at the floor below.
        anchor_z = float(surface_z)
    else:
        anchor_z = min(float(surface_z), float(center_hit))

    def _flat(x: float, y: float) -> bool:
        # cell_ok vetoes cells rays misread, e.g. a cavity wall band whose
        # bottom face lies on the floor plane and reads as flat floor.
        if cell_ok is not None:
            with suppress(Exception):
                if not cell_ok(float(x), float(y)):
                    return False
        hz = _hit_z(x, y)
        return hz is not None and abs(hz - anchor_z) <= float(tol)

    flat = np.array([[_flat(x, y) for y in ys] for x in xs], dtype=bool)
    if not flat[ci, cj] and int(keep_body) < 0:
        return None  # an unbound surface still requires its measured anchor

    # Largest all-flat rectangle (histogram-stack maximal rectangle, O(nx*ny)).
    # All flat cells share the anchor plane, so any rectangle is placeable;
    # area ties break toward the anchor.
    cands: list = []  # ((area, -dist2_to_anchor), (i0, i1, j0, j1))
    heights = np.zeros(int(ny) + 1, dtype=int)
    for i in range(int(nx)):
        heights[:-1] = np.where(flat[i], heights[:-1] + 1, 0)
        stack: list = []  # (start_j, bar_height); bars span x-rows
        for j in range(int(ny) + 1):
            start = j
            while stack and stack[-1][1] >= heights[j]:
                sj, h = stack.pop()
                if h > 0 and j > sj:
                    i0, i1, j0, j1 = i - h + 1, i, sj, j - 1
                    dcx = (xs[i0] + xs[i1]) / 2.0 - float(xs[ci])
                    dcy = (ys[j0] + ys[j1]) / 2.0 - float(ys[cj])
                    cands.append(((h * (j - sj), -(dcx * dcx + dcy * dcy)),
                                  (i0, i1, j0, j1)))
                start = sj
            stack.append((start, int(heights[j])))
    if not cands:
        return None
    cands.sort(key=lambda c: c[0], reverse=True)
    # Prefer the largest rect containing the anchor if it has >= 70% of the
    # max area (a table split in halves keeps the anchor side); a clearly
    # larger rect elsewhere still wins.
    for idx, c in enumerate(cands):
        i0, i1, j0, j1 = c[1]
        if i0 <= ci <= i1 and j0 <= cj <= j1:
            if idx and c[0][0] >= 0.7 * cands[0][0][0]:
                cands.insert(0, cands.pop(idx))
            break

    def _rect(c):
        i0, i1, j0, j1 = c[1]
        return ((float(xs[i0]), float(xs[i1])), (float(ys[j0]), float(ys[j1])))

    if int(k) <= 1:
        return _rect(cands[0])
    # Top-k alternatives, skipping rects contained in one already kept.
    kept: list = []
    for c in cands:
        i0, i1, j0, j1 = c[1]
        if i1 <= i0 or j1 <= j0:
            continue  # zero-extent grid sliver: no placement freedom
        if any(ki0 <= i0 and i1 <= ki1 and kj0 <= j0 and j1 <= kj1
               for (ki0, ki1, kj0, kj1) in (kc[1] for kc in kept)):
            continue
        kept.append(c)
        if len(kept) >= int(k):
            break
    return [_rect(c) for c in kept]


def best_workspace_rect(rects, bounds):
    """The largest intersection of a measured clear rect with the workspace ``bounds``, or None.

    Returned already intersected. Choosing by intersection area avoids the
    sliver left when the largest clear rect lies mostly outside the
    workspace."""
    (wx0, wx1), (wy0, wy1) = bounds
    best = None
    best_a = 0.0
    for (fx0, fx1), (fy0, fy1) in rects:
        ix0, ix1 = max(float(fx0), float(wx0)), min(float(fx1), float(wx1))
        iy0, iy1 = max(float(fy0), float(wy0)), min(float(fy1), float(wy1))
        a = max(0.0, ix1 - ix0) * max(0.0, iy1 - iy0)
        if a > best_a:
            best_a = a
            best = ((ix0, ix1), (iy0, iy1))
    return best


def _world_aabb(prop):
    """Forward-consistent world AABB ``(min, max)`` over all of prop's geoms
    (``control.geoms_world_aabb``; no collidable filter). Forces
    ``physics.forward()`` so the read is forward-consistent regardless of
    lifecycle timing. None when empty or degenerate.
    """
    from robocommons.core import control
    phys = prop._mojo.physics
    with suppress(Exception):
        phys.forward()
    ab = control.geoms_world_aabb(phys.model.ptr, phys.data.ptr,
                                  _geom_ids(prop, phys))
    if ab is None or np.any(ab[1] <= ab[0]):
        return None
    return ab


def measure_support_region(prop) -> Optional[Dict[str, Any]]:
    """The top face of ``prop``'s world AABB, the area another object can rest on.

    Returns ``{"frame": "world", "center": [cx, cy, top_z],
    "half_extents": [hx, hy, 0.0]}``, or ``None`` when no geoms are
    measurable. The measured counterpart of a ``top_surface`` XML site, for
    assets that lack one. Reached through RoboEval's ``roboeval.utils.support``
    re-export (``frameworks/roboeval/descriptor.py``).
    """
    ab = _world_aabb(prop)
    if ab is None:
        return None
    mn, mx = ab
    return {
        "frame": "world",
        "center": [
            float((mn[0] + mx[0]) / 2.0),
            float((mn[1] + mx[1]) / 2.0),
            float(mx[2]),
        ],
        "half_extents": [
            float((mx[0] - mn[0]) / 2.0),
            float((mx[1] - mn[1]) / 2.0),
            0.0,
        ],
    }


def measure_footprint_radius_in_band(
    prop, z_lo: float, z_hi: float
) -> Optional[float]:
    """``prop``'s footprint radius (m) within the world z-band ``[z_lo, z_hi]``, or None.

    ``footprint_radius`` is the widest extent at any height; for a tall asset
    that can be an arm reaching out high up (a desk lamp, about 0.26 m, on a
    base of about 0.1 m). ``place_beside`` uses this so a small object only
    clears the reference's geometry at its own height; the full radius would
    push it off the surface. Only geoms whose world AABB overlaps the band
    count; returns the larger horizontal half-extent of their union, or None
    when no geom overlaps.
    """
    phys = prop._mojo.physics
    with suppress(Exception):
        phys.forward()
    xmn = ymn = np.inf
    xmx = ymx = -np.inf
    found = False
    for g in prop.body.geoms:
        try:
            b = phys.bind(g.mjcf)
            aabb = np.asarray(b.aabb)
            c, s = aabb[:3], aabb[3:]
            rot = np.asarray(b.xmat).reshape(3, 3)
            ctr = np.asarray(b.xpos) + rot.dot(c)
            cor = np.array([
                [sx * s[0], sy * s[1], sz * s[2]]
                for sx in (-1, 1) for sy in (-1, 1) for sz in (-1, 1)
            ])
            wc = cor.dot(rot.T) + ctr
            gmn, gmx = wc.min(0), wc.max(0)
            if gmx[2] < z_lo or gmn[2] > z_hi:
                continue  # geom does not occupy the object's z-band
            xmn = min(xmn, gmn[0]); xmx = max(xmx, gmx[0])
            ymn = min(ymn, gmn[1]); ymx = max(ymx, gmx[1])
            found = True
        except Exception:
            continue
    if not found or not np.all(np.isfinite([xmn, xmx, ymn, ymx])):
        return None
    return float(max((xmx - xmn) / 2.0, (ymx - ymn) / 2.0))


def _geom_ids(prop, phys) -> set:
    out = set()
    for g in prop.body.geoms:
        try:
            out.add(int(phys.bind(g.mjcf).element_id))
        except Exception:
            continue
    return out


def _prop_in_contact(prop, phys) -> bool:
    """Compatibility read: whether any prop geom has an active contact."""
    gids = _geom_ids(prop, phys)
    data = getattr(phys, "data", phys)
    return any(
        int(data.contact[i].geom1) in gids
        or int(data.contact[i].geom2) in gids
        for i in range(int(data.ncon))
    )


def quiesce_rest_state(props, phys, *, steps: int = 3,
                        drift_tol: float = REST_DRIFT_TOL_M) -> list:
    """``placement_ops.quiesce_props`` for props reached through a ``mojo`` physics handle.

    Kept for RoboEval's ``roboeval.utils.support`` re-export. Returns the
    class names of the props whose velocity was zeroed."""
    poses = {}
    starts = {}
    for prop in props:
        with suppress(Exception):
            poses[id(prop)] = np.asarray(prop.body.get_position(), float).copy()
            from robocommons.core.placement_ops._shared import _raw_handles_of
            from robocommons.core import control
            m, d, bid = _raw_handles_of(prop)
            dof = control._free_dofadr(m, bid)
            starts[id(prop)] = (m, d, bid, float(d.time),
                float(np.linalg.norm(d.qvel[dof:dof + 6])) if dof is not None else 0.,
                np.asarray(prop.body.get_quaternion(), float).copy())
    try:
        for _ in range(int(steps)):
            phys.step()
    except Exception:
        return []
    adopted = []
    receipts = []
    for prop in props:
        with suppress(Exception):
            if id(prop) in starts:
                m, d, bid, start_time, initial_velocity, quat = starts[id(prop)]
                dof = control._free_dofadr(m, bid)
                receipts.append((prop, float(np.linalg.norm(d.qvel[dof:dof + 6]))
                                 if dof is not None else 0., False))
            if (id(prop) not in poses
                    or np.linalg.norm(np.asarray(prop.body.get_position(), float)
                                      - poses[id(prop)]) >= drift_tol
                    or not _prop_in_contact(prop, phys)):
                continue
            freejoint = getattr(prop.body.mjcf, "freejoint", None)
            if freejoint is not None:
                phys.bind(freejoint).qvel[:] = 0.0
                adopted.append(type(prop).__name__)
                if receipts and receipts[-1][0] is prop:
                    receipts[-1] = (*receipts[-1][:2], True)
    if adopted:
        with suppress(Exception):
            phys.forward()
    for prop, pre_velocity, zeroed in receipts:
        with suppress(Exception):  # settle evidence is diagnostic only
            m, d, bid, start_time, initial_velocity, quat = starts[id(prop)]
            control.record_settle_evidence(m, d, source="quiesce_rest_state",
                mode="pose_window_quiesced" if zeroed else "quiesce_not_adopted",
                steps=steps, start_time=start_time, initial_qvel_norm=initial_velocity,
                pre_qvel_norm=pre_velocity,
                window=[(poses[id(prop)], quat),
                        (np.asarray(prop.body.get_position(), float).copy(),
                         np.asarray(prop.body.get_quaternion(), float).copy())],
                body_id=bid, contact_required=True, window_steps=steps,
                window_measurement="endpoints")
    return adopted


def support_fraction(
    top, bottom=None, *, n: int = 3, max_gap: float = 0.02,
    max_penetration: float = 0.01,
) -> Optional[float]:
    """Fraction of an ``n``×``n`` grid over ``top``'s footprint whose downward
    ray lands on supporting geometry within ``max_gap`` of ``top``'s underside.

    Casts each ray from ABOVE ``top`` straight down, excluding ``top``'s own
    body, so the first reported hit is whatever lies beneath. A sample counts
    as supported when the gap between ``top``'s underside and the hit is in
    ``[-max_penetration, max_gap]``.

    ``bottom=None``  → any non-``top`` geom counts (rests on anything below).
    ``bottom`` given → only hits on ``bottom``'s geoms count.

    Returns ``None`` (not a number) when ray casting is unavailable or the
    excluding body id can't be resolved, so the caller can fall back safely.

    Like ``measure_support_region``, called from ``roboeval/`` through the
    re-export shim.
    """
    try:
        import mujoco
    except Exception:
        return None
    ab = _world_aabb(top)
    if ab is None:
        return None
    mn, mx = ab
    phys = top._mojo.physics
    try:
        m = phys.model.ptr
        d = phys.data.ptr
        phys.forward()
    except Exception:
        return None
    # Exclude top's body so the downward ray does not hit its own top face.
    try:
        body_excl = int(phys.bind(top.body.mjcf).element_id)
    except Exception:
        return None
    if body_excl < 0:
        return None
    top_ids = _geom_ids(top, phys)
    bottom_ids = _geom_ids(bottom, phys) if bottom is not None else None

    z_start = float(mx[2]) + 0.01           # just above the top face
    expected_to_bottom = z_start - float(mn[2])   # ray distance to underside
    vec = np.array([0.0, 0.0, -1.0])
    xs = np.linspace(mn[0], mx[0], n)
    ys = np.linspace(mn[1], mx[1], n)
    geomid = np.zeros(1, dtype=np.int32)
    hits = 0
    total = 0
    for x in xs:
        for y in ys:
            total += 1
            pnt = np.array([float(x), float(y), z_start])
            try:
                dist = mujoco.mj_ray(m, d, pnt, vec, None, 1, body_excl, geomid)
            except Exception:
                return None
            gid = int(geomid[0])
            if gid < 0 or dist < 0:
                continue
            if gid in top_ids:  # self-hit guard
                continue
            if bottom_ids is not None and gid not in bottom_ids:
                continue
            gap = float(dist) - expected_to_bottom
            if -max_penetration <= gap <= max_gap:
                hits += 1
    if total == 0:
        return None
    return hits / total
