"""Measured interior cavities of containers (microwave, drawer, box, oven).

A cavity is the largest empty box enclosed by a body's collision geometry,
reported in world axes as ``{"frame": "world", "center", "half_extents",
...}``. The math uses geometry only, never asset identity. RoboEval's
``roboeval/utils/cavity.py`` calls ``interior_cavity_from_obbs`` with OBBs
from its own bind-based reader. The local geom boxes are conservative;
collision extent checks use ``control.geoms_world_aabb`` instead.

Sections, in order:

- reading a cavity: ``interior_cavity_of`` is the entry point for any prop;
  ``measure_interior_cavity_raw`` measures a body from raw MuJoCo handles;
- whether a prop can get in at the current joint state: ``cavity_mouth``
  and ``apertured_cavity``;
- the occupancy grid: ``interior_cavity_from_obbs`` finds the cavity on a
  voxel grid over the geoms' oriented bounding boxes;
- the ray checks: the floor is confirmed with downward rays, and a
  depth-ray grid covers containers whose coarse boxes seal the mouth;
- the measurement frame (``body_yaw``) and box helpers;
- the last measured cavity per body, kept for the goal snapshot and for
  error messages (``remember_cavity``, ``recall_cavity``).
"""
from __future__ import annotations

from contextlib import suppress
from typing import Any, Dict, Optional

import numpy as np


# ── Reading a prop's cavity ──────────────────────────────────────────────────


def interior_cavity_of(prop, *, provenance=None) -> Optional[Dict[str, Any]]:
    """The cavity read for any prop, shared by verbs, checks, MCP tools and snapshots.

    Sharing it keeps the planning read and the placing verb in agreement. A
    prop's own ``interior_cavity()`` answer is returned as is; on None, the
    raw subtree reader (``measure_interior_cavity_raw``) runs. RoboEval's
    reader only sees geoms directly on the bound body, so nested links
    (PartNet assets, a mesh shell on a child body) read None there. An
    exception propagates rather than reading as "no interior", so the
    "no cavity" errors fire only on a measured absence.

    Only the raw reader measures in the body's yaw frame, so only its answer
    is unchanged by rotating the container. A framework's world-axis reader
    can answer at some yaws and not others, so for such a prop the result can
    switch readers with pose. ``provenance``, if a dict, records which reader
    answered."""
    ic = getattr(prop, "interior_cavity", None)
    if provenance is not None:
        from robocommons.core.placement_ops._shared import _raw_handles_of
        from robocommons.core.measured_prop import MeasuredProp
        m, d, bid = _raw_handles_of(prop)
        provenance.update(bound_body_id=int(bid), selected_body_id=None,
                          reader="framework", method="native_reader",
                          reader_entrypoint=(f"{getattr(ic, '__module__', '')}."
                                             f"{getattr(ic, '__qualname__', '')}") if callable(ic) else None)
        if getattr(ic, "__func__", None) is MeasuredProp.interior_cavity:
            return measure_interior_cavity_raw(m, d, int(bid), provenance=provenance)
    cav = ic() if callable(ic) else None
    if cav is not None:
        if provenance is not None:
            provenance["selected_body_id"] = int(bid)
        return cav
    from robocommons.core.measured_prop import MeasuredProp
    if getattr(ic, "__func__", None) is MeasuredProp.interior_cavity:
        return None  # The native subtree reader already ran, including fallback.
    from robocommons.core.placement_ops._shared import _raw_handles_of
    m, d, bid = _raw_handles_of(prop)
    if m is None or d is None or bid < 0:
        return None
    if provenance is not None:
        return measure_interior_cavity_raw(m, d, int(bid), provenance=provenance)
    return measure_interior_cavity_raw(m, d, int(bid))


def measure_interior_cavity_raw(model, data, body_id: int, *,
                               provenance=None) -> Optional[Dict[str, Any]]:
    """Interior cavity of a body's subtree at its current pose, from raw handles; None if none.

    Runs ``mj_forward`` first, since stale kinematics give phantom geometry.
    Only collidable geoms count: a visual-only render mesh has a fat AABB
    that fills its own hollow interior and seals the grid. Geoms on jointed
    descendants (a swung-open door) are not walls, unless every geom hangs on
    one. The OBB cavity's floor must be confirmed by rays
    (``_verify_cavity_floor``). If the OBB grid finds nothing, a depth-ray
    grid (``_ray_cavity_fallback``) tries, for coarse convex pieces whose
    boxes cover the mouth while the real hulls leave it open; it only turns a
    None into a cavity. Failing both, the largest cavity among direct jointed
    children is used (a drawer box hanging on a cabinet frame that has no
    interior of its own). ``provenance``, if a dict, is filled with which
    reader and body answered.

    There is no depth-versus-width test: a shallow open form such as a tray or
    pan gets the air above its surface as a cavity, so a prop placed on one
    reads both ``is_on`` and ``is_inside``. A depth ratio cannot separate a pan
    from a cutlery drawer and changes with yaw, so whether a shallow vessel
    contains is left to the caller."""
    import mujoco

    from robocommons.core import control
    mujoco.mj_forward(model, data)
    gids = sorted(
        g for g in control.body_geom_ids(model, int(body_id))
        if model.geom_contype[g] != 0 or model.geom_conaffinity[g] != 0)

    # Geoms on a jointed descendant (a swung-open door) are not walls; a joint
    # on body_id itself (a drawer slide) keeps them. If every geom hangs on a
    # jointed child, keep the full set.
    def _on_jointed_chain(g: int) -> bool:
        b = int(model.geom_bodyid[g])
        while b != int(body_id) and b > 0:
            if int(model.body_jntnum[b]) > 0:
                return True
            b = int(model.body_parentid[b])
        return False

    _fixed = [g for g in gids if not _on_jointed_chain(g)]
    gids_all = gids
    if _fixed:
        gids = _fixed
    yaw = body_yaw(model, data, int(body_id))
    cav = interior_cavity_from_obbs(geom_world_obbs_raw(model, data, gids), yaw)
    if cav is not None:
        # The inferred floor must be ray-verified, against all subtree geoms:
        # a slide-jointed dishwasher rack is not a wall but is the floor.
        cav = _verify_cavity_floor(model, data, int(body_id), gids_all, cav)
    if cav is not None:
        if provenance is not None:
            provenance.update(reader="raw_subtree", selected_body_id=int(body_id),
                              method="obb_grid_with_floor_ray_check")
        return cav
    cav = _ray_cavity_fallback(model, data, int(body_id), gids, yaw=yaw)
    if cav is not None:
        if provenance is not None:
            provenance.update(reader="raw_subtree", selected_body_id=int(body_id),
                              method="depth_ray_grid")
        return cav
    # A drawer box can hang on a jointed child of the bound cabinet frame,
    # which alone has no interior: adopt the largest jointed child's cavity.
    if int(body_id) == 0:
        return None  # world's "cavity" must never adopt a random articulated body
    best = None
    for b in direct_jointed_children(model, int(body_id)):
        child_source = {} if provenance is not None else None
        cc = (measure_interior_cavity_raw(model, data, b, provenance=child_source)
              if provenance is not None else measure_interior_cavity_raw(model, data, b))
        if cc is not None:
            v = float(np.prod(np.asarray(cc["half_extents"], dtype=float)))
            if best is None or v > best[0]:
                best = (v, cc, child_source)
    if best is not None and provenance is not None:
        provenance.update(best[2])
    return best[1] if best is not None else None


def direct_jointed_children(model, body_id: int) -> list:
    """Body ids of ``body_id``'s direct jointed descendants.

    A direct jointed descendant carries a joint and has no other joint on its
    parent chain up to ``body_id``; deeper jointed bodies belong to their own
    parent. Used by ``measure_interior_cavity_raw``, ``apertured_cavity`` and
    ``is_inside``."""
    out = []
    for b in range(1, int(model.nbody)):
        if int(model.body_jntnum[b]) == 0:
            continue
        p = int(model.body_parentid[b])
        while p > 0 and p != int(body_id) and int(model.body_jntnum[p]) == 0:
            p = int(model.body_parentid[p])
        if p == int(body_id):
            out.append(b)
    return out


# ── Whether a prop can get in ────────────────────────────────────────────────


def apertured_cavity(model, data, body_id: int, cavity: dict,
                     clearance: float, exclude_body: int = -1, *,
                     provenance=None) -> tuple:
    """``(cavity, open_dirs)`` for the space a prop can get into at the current joint state.

    Usually ``(cavity, cavity_mouth(...))``. When the body's own cavity is
    sealed, each direct jointed child's cavity is tried: a slide-jointed drawer
    box is the container, while its frame's void is only the slot the box
    parks in, blocked by the box at both slide extremes (its front panel when
    shut, its back wall when fully open). ``place_inside`` and the MCP scene
    tools use this.

    A child is adopted only once pulled out: its cavity center must lie
    outside the sealed parent's cavity box on some axis. ``cavity_mouth`` only
    measures free travel just past a face, not a path out to the world, so a
    closed drawer's box reports ``+z`` open (frame headroom above it) while
    its only way in is blocked by its own front panel. Among pulled-out
    children with an open mouth, the largest wins. Aperture, not volume,
    decides whether children are tried at all: an open fridge is not sealed,
    so its crisper drawer never takes over the fridge cavity.

    Adoption is gated on the parent reading sealed, so at a partial
    extension the frame void is returned even though the box stands in it, and
    a prop can seat inside a moving wall that crosses the frame cavity's
    center. Upgrade path: measure the frame's cavity with the jointed child's
    geoms excluded.
    The pulled-out test is a center test, not a swept corridor;
    upgrade to a real path query when a container needs partial extension to
    be usable.
    """
    mouth = cavity_mouth(model, data, int(body_id), cavity, clearance,
                         exclude_body=exclude_body)
    if mouth:
        return cavity, mouth
    center = np.asarray(cavity["center"], dtype=float)
    half = np.asarray(cavity["half_extents"], dtype=float)
    best = None
    for kb in direct_jointed_children(model, int(body_id)):
        try:
            child_source = {} if provenance is not None else None
            kc = (measure_interior_cavity_raw(model, data, int(kb),
                                             provenance=child_source)
                  if provenance is not None else
                  measure_interior_cavity_raw(model, data, int(kb)))
        except Exception:
            kc = None
        if kc is None:
            continue
        if not np.any(np.abs(np.asarray(kc["center"], dtype=float)
                             - center) > half):
            continue  # still parked inside the sealed parent
        km = cavity_mouth(model, data, int(kb), kc, clearance,
                          exclude_body=exclude_body)
        if not km:
            continue
        v = float(np.prod(np.asarray(kc["half_extents"], dtype=float)))
        if best is None or v > best[0]:
            best = (v, kc, km, child_source)
    if best is None:
        return cavity, mouth
    if provenance is not None:
        provenance.update(best[3], aperture_adopted_child=True)
    return best[1], best[2]


def cavity_mouth(model, data, body_id: int, cavity: dict, clearance: float,
                 exclude_body: int = -1) -> list:
    """Faces of a cavity a prop can enter through at the current joint state.

    Returns a subset of ``-x``, ``+x``, ``-y``, ``+y``, ``+z``. A face is
    open when, from some anchor on a 3x3 grid over it, a bundle of rays
    (center plus four offsets sized to the prop's cross-section) travels the
    cavity half-extent plus the prop's extent without hitting collidable
    geometry. An empty list means sealed: the free volume exists but nothing
    can get in (a closed drawer, oven or microwave). ``-z`` is never a mouth;
    that is the floor. ``exclude_body`` skips the prop's own body subtree,
    so its current pose cannot block a ray.

    ``clearance`` (m) is a scalar, the same on every axis, or the prop's full
    world-axis extents ``(2hx, 2hy, 2hz)`` from ``prop_aperture_extents``: face
    ``ax`` needs ``ext[ax]`` of travel and an ``ext[pax1] x ext[pax2]``
    cross-section. Charging the prop's largest dimension to every axis would
    widen the offset rays into neighboring panels and refuse, e.g., a
    wide-open drawer."""
    import mujoco

    mujoco.mj_forward(model, data)
    from robocommons.core import control
    # mj_ray's body exclusion covers one body; an asset's colliders often hang
    # on a child of its free-jointed root (robosuite's ``<name>__object``), so
    # skip the whole subtree: a prop already in the cavity is not its lid.
    own = (control.body_geom_ids(model, int(exclude_body))
           if int(exclude_body) > 0 else set())
    center = np.asarray(cavity["center"], dtype=float)
    half = np.asarray(cavity["half_extents"], dtype=float)
    ext = np.broadcast_to(
        np.asarray(clearance, dtype=float).reshape(-1), (3,))
    geomid = np.zeros(1, dtype=np.int32)
    open_dirs = []
    def _ray_clear(origin, vec, free_limit) -> bool:
        pnt = np.asarray(origin, dtype=float).copy()
        travelled = 0.0
        # Skip visual-only hits (a THOR render mesh covers its own mouth).
        # 2*ngeom bounds the entry/exit crossings, as in control.support_top_hit.
        for _ in range(2 * int(model.ngeom)):
            d = float(mujoco.mj_ray(model, data, pnt, vec, None, 1,
                                    int(exclude_body), geomid))
            if d < 0:
                return True  # nothing ahead — open sky
            g = int(geomid[0])
            if g in own or (model.geom_contype[g] == 0
                            and model.geom_conaffinity[g] == 0):
                pnt = pnt + vec * (d + 1e-6)
                travelled += d + 1e-6
                continue
            return travelled + d > free_limit
        # Unreachable given the bound; fail closed rather than report open.
        return False

    for ax, sgn in ((0, -1), (0, 1), (1, -1), (1, 1), (2, 1)):
        vec = np.zeros(3)
        vec[ax] = float(sgn)
        free_limit = float(half[ax]) + float(ext[ax])
        # A centre ray alone reads a slot narrower than the prop as open, so a
        # prop-sized bundle (centre plus 4 offset rays) must clear. The face is
        # open if a bundle from any anchor on a 3x3 grid clears (a rack may
        # block only the centre).
        pax1, pax2 = [i for i in range(3) if i != ax]
        anchors = []
        for f1 in (-0.5, 0.0, 0.5):
            for f2 in (-0.5, 0.0, 0.5):
                a = np.zeros(3)
                a[pax1] = f1 * float(half[pax1])
                a[pax2] = f2 * float(half[pax2])
                anchors.append(a)
        offsets = [np.zeros(3)]
        for pax in (pax1, pax2):
            step = min(float(ext[pax]) / 2.0, max(float(half[pax]) - 1e-3, 0.0))
            for psgn in (-1.0, 1.0):
                off = np.zeros(3)
                off[pax] = psgn * step
                offsets.append(off)
        if any(all(_ray_clear(center + anc + off, vec, free_limit)
                   for off in offsets) for anc in anchors):
            open_dirs.append(("-" if sgn < 0 else "+") + "xyz"[ax])
    return open_dirs


def prop_aperture_extents(prop) -> tuple:
    """The ``clearance`` a prop needs from ``cavity_mouth``: its full extents ``(2hx, 2hy, 2hz)``.

    ``place_inside`` and the MCP inside-sampler both use this, so they agree
    on whether a cavity is sealed. XY comes from ``_half_extent_along``, which
    prefers the collidable rectangle (``cavity_mouth``'s rays also skip
    visual-only geoms) and falls back to ``footprint_radius``. Z is
    ``footprint_radius_z``: there is no collidable z read, and the full-AABB
    height errs toward refusing, the safe direction."""
    from robocommons.core.measured_prop import _half_extent_along
    return (2.0 * _half_extent_along(prop, (1.0, 0.0)),
            2.0 * _half_extent_along(prop, (0.0, 1.0)),
            2.0 * float(prop.footprint_radius_z))


# ── The occupancy grid over geom boxes ───────────────────────────────────────


def interior_cavity_from_obbs(obbs, yaw: float = 0.0) -> Optional[Dict[str, Any]]:
    """Largest empty box enclosed by the given geom OBBs, reported in world axes.

    Measured in the ``yaw`` frame (see ``body_yaw``); ``yaw`` defaults to 0
    for the framework front end (``roboeval.utils.cavity``), which has no
    body handle. Method:
      1. A 24^3 grid over the OBBs' bounding box; a cell is occupied if it lies
         inside any OBB (thin panels are thickened to half a cell).
      2. An empty cell is interior if occupied cells bound it on at least one
         side along every axis and on both sides along x or y
         (``_enclosed_air``). Outside air is open along some axis and drops
         out; an open door face is fine because the back, walls, floor and
         ceiling still bound the cavity.
      3. The largest box made only of interior cells
         (``_peel_to_inscribed``), not their bounding box, so a prop is never
         seated through a wall.

    Returns ``{"frame": "world", "center": [x,y,z], "half_extents": [hx,hy,hz],
    "yaw", "half_extents_measured", ...}``, or None when nothing is enclosed
    (an open asset, a closed shell with no free volume, or a sliver under two
    cells). ``half_extents`` is the largest world-axis box inside the
    yaw-frame box; ``half_extents_measured`` is the yaw-frame box itself.
    """
    if not obbs:
        return None

    if yaw:
        _Rn = _rotz(-yaw)
        obbs = [(_Rn.dot(ctr), _Rn.dot(rot), s) for ctr, rot, s in obbs]

    # AABB of the whole asset in the measurement frame (its current pose).
    ab = _obbs_aabb(obbs)
    if ab is None:
        return None
    mn, mx = ab

    N = 24  # resolves thin walls (e.g. a 0.015 m bin wall) in ~13.8k tests;
    # don't relax the enclosure rule instead: that breaks the microwave cavity.
    axes = [np.linspace(mn[a], mx[a], N) for a in range(3)]
    # One (N^3, 3) matmul per OBB; a per-cell Python loop costs seconds.
    _pts = np.stack(np.meshgrid(*axes, indexing="ij"), axis=-1).reshape(-1, 3)
    # Point tests miss panels thinner than the cell pitch (4-16 mm cabinet
    # boards vs a 13-31 mm pitch), so each OBB is at least half a cell thick
    # about its true centre. max(), not s + half-cell, leaves thicker geoms as is.
    # Sub-pitch features are located but not sized; raise N (cost
    # ~N^3) if a fixture needs sub-cell sizing.
    _hcell = (mx - mn) / (N - 1) / 2.0
    _occ = np.zeros(len(_pts), dtype=bool)
    for ctr, rot, s in obbs:
        _rem = ~_occ
        if not _rem.any():
            break
        _local = np.abs((_pts[_rem] - ctr) @ rot)
        _occ[_rem] = np.all(_local <= np.maximum(s, np.abs(rot).T @ _hcell),
                            axis=1)
    grid = _occ.reshape(N, N, N)

    interior = np.argwhere(_enclosed_air(grid))
    if not len(interior):
        return None

    # Inscribed, not bounding: a bounding box would let place_inside seat a
    # prop through the wall of a yawed container.
    # The measured box is pose-invariant but the world-axis report
    # under-claims a yawed container (worst near 45 deg); place_inside then
    # logs FIT_FAIL and seats at the centre. ``half_extents_measured`` keeps
    # the invariant halves for when consumers switch to the yaw frame.
    lo, hi = _peel_to_inscribed(interior, N)
    if lo is None:
        return None
    cell = (mx - mn) / (N - 1)
    wmin = mn + lo * cell
    wmax = mn + hi * cell
    center_w = (wmin + wmax) / 2.0
    half = (wmax - wmin) / 2.0
    if yaw:
        center_w = _rotz(yaw).dot(center_w)
    half_meas = [round(float(x), 4) for x in half]
    half_out = [round(float(x), 4)
                for x in _world_axis_halves(half, yaw)]
    # A sliver under 2 cells on any axis (or rounding to zero) is not a cavity;
    # None lets the ray fallback and partial-hang recursion try.
    if np.any(hi - lo < 1) or min(half_out) <= 0.0 or min(half_meas) <= 0.0:
        return None

    return {
        "frame": "world",
        "center": [round(float(x), 4) for x in center_w],
        "half_extents": half_out,
        "yaw": round(float(yaw), 9),
        "half_extents_measured": half_meas,
        "n_interior_cells": len(interior),
        "grid_resolution": N,
    }


def _enclosed_air(grid):
    """Empty cells bounded on every axis and on both sides of x or y.

    The physical floor is left to the ray verifier.
    """
    interior = ~grid
    lateral = np.zeros_like(grid)
    for axis in range(3):
        before = np.logical_or.accumulate(grid, axis=axis)
        after = np.flip(np.logical_or.accumulate(
            np.flip(grid, axis=axis), axis=axis), axis=axis)
        interior &= before | after
        if axis < 2:
            lateral |= before & after
    return interior & lateral


def _peel_to_inscribed(interior, N: int):
    """Largest-volume index box ``(lo, hi)`` whose every cell is interior, or ``(None, None)``.

    The bounding box of the interior cells over-claims for a yawed container
    and for one-cell phantom shells on the outer faces. Exact: for every z-slab
    the slices are ANDed and their largest rectangle found (~170k steps at
    N=24); a greedy face peel returns a sliver on a diamond cross-section.
    """
    inter = np.zeros((N, N, N), dtype=bool)
    idx = np.asarray(interior, dtype=int)
    inter[idx[:, 0], idx[:, 1], idx[:, 2]] = True
    best = None  # (volume, lo, hi)
    for k1 in range(N):
        slab = inter[:, :, k1].copy()
        rectangle = _max_rect(slab)
        for k2 in range(k1, N):
            if k2 > k1:
                intersection = slab & inter[:, :, k2]
                if not np.array_equal(intersection, slab):
                    slab = intersection
                    rectangle = _max_rect(slab)
            area, x0, x1, y0, y1 = rectangle
            if area == 0:
                break  # no rectangle survives; deeper slabs only shrink
            vol = area * (k2 - k1 + 1)
            if best is None or vol > best[0]:
                best = (vol, np.array([x0, y0, k1]), np.array([x1, y1, k2]))
    if best is None:
        return None, None
    return best[1], best[2]


def _max_rect(mat):
    """Largest all-True axis-aligned rectangle in a 2D bool array, as
    ``(area, x0, x1, y0, y1)`` inclusive. Classic
    largest-rectangle-in-histogram scan, one row at a time."""
    nx, ny = mat.shape
    best = (0, 0, -1, 0, -1)
    heights = [0] * ny
    for x in range(nx):
        row = mat[x]
        for y in range(ny):
            heights[y] = heights[y] + 1 if row[y] else 0
        stack = []  # (start column, height)
        for y in range(ny + 1):
            h = int(heights[y]) if y < ny else 0
            start = y
            while stack and stack[-1][1] >= h:
                s, sh = stack.pop()
                area = sh * (y - s)
                if area > best[0]:
                    best = (area, x - sh + 1, x, s, y - 1)
                start = s
            stack.append((start, h))
    return best


# ── Checking the floor, and the depth-ray fallback ───────────────────────────


def _verify_cavity_floor(model, data, body_id: int, gids, cav,
                         *, tol: float = 0.06) -> Optional[Dict[str, Any]]:
    """Check the OBB cavity's inferred floor with downward rays; None if unverified.

    Rays drop from the cavity centre and four inner points:
      * an own-subtree hit is a measured floor; the floor moves to the highest hit;
      * a welded body hit within ``tol`` of the inferred floor (a separate
        static panel, or a duplicate fixture) counts like an own hit;
      * free-body occupants are passed through to the support below;
      * no such hit leaves the case to the strict ray fallback.

    Returns the cavity with ``floor_verified=True`` and the adjusted floor.
    tol=0.06 m fixed (~1.5 grid cells at N=24); derive from the
    grid pitch if a fixture needs it."""
    from robocommons.core import control
    c = [float(v) for v in cav["center"]]
    h = [float(v) for v in cav["half_extents"]]
    floor_est = c[2] - h[2]
    own = set(int(g) for g in gids)
    samples = [(c[0], c[1]),
               (c[0] - h[0] / 2.0, c[1]), (c[0] + h[0] / 2.0, c[1]),
               (c[0], c[1] - h[1] / 2.0), (c[0], c[1] + h[1] / 2.0)]
    own_hits: list = []
    for xy in samples:
        z_start = c[2]
        # Occupants may occlude the floor, but cannot verify it. Continue
        # through their entry/exit surfaces without changing collision masks.
        for _ in range(2 * int(model.ngeom)):
            hit = control.support_top_hit(model, data, xy, z_start=z_start,
                                          collidable_only=True)
            if hit is None:
                break
            hz, gid = float(hit[0]), int(hit[1])
            if gid in own:
                own_hits.append(hz)
                break
            root = int(model.body_rootid[int(model.geom_bodyid[gid])])
            welded = control._free_qpos_adr(model, root) is None
            if welded:
                if abs(hz - floor_est) <= tol:
                    own_hits.append(hz)  # separate static floor panel
                break
            z_start = hz - 1e-4
    cav = dict(cav)
    if own_hits:
        top = c[2] + h[2]
        floor = max(own_hits)  # seat rule: highest measured floor point
        if floor < top:
            cav["center"] = [c[0], c[1], round((top + floor) / 2.0, 4)]
            cav["half_extents"] = [h[0], h[1], round((top - floor) / 2.0, 4)]
            if "half_extents_measured" in cav:  # z is shared: yaw never tilts it
                _hm = list(cav["half_extents_measured"])
                _hm[2] = cav["half_extents"][2]
                cav["half_extents_measured"] = _hm
        cav["floor_verified"] = True
        return cav
    return None  # An inferred or fully occluded floor is not verified support.


def _ray_cavity_fallback(model, data, body_id: int, gids,
                         n: int = 17, yaw: float = 0.0) -> Optional[Dict[str, Any]]:
    """Depth-ray cavity for hollow containers the coarse OBBs seal; None if not a cavity.

    Vertical rays on an ``n`` x ``n`` lattice in the ``yaw`` frame; only
    own-subtree collidable hits count, so no other body can become the floor.
    Reported in world axes like the OBB path. Gates:
      * a minimum depth, relative and absolute (a closed shell or a plate's
        shallow well is not a cavity);
      * a deep cell is mouth only if bounded on +/-x and +/-y by a shallower
        own cell or a rim ray, so a chair seat, open shelf or toppled bin
        stays None; orientation is measured, never read from the root frame;
      * at least 3 bounded mouth cells.
    """
    from robocommons.core import control
    own = {g for g in gids
           if model.geom_contype[g] != 0 or model.geom_conaffinity[g] != 0}
    if not own:
        return None
    _obbs = geom_world_obbs_raw(model, data, sorted(own))
    _Rp = _rotz(yaw)
    if yaw:
        _Rn = _rotz(-yaw)
        _obbs = [(_Rn.dot(c), _Rn.dot(r), s) for c, r, s in _obbs]
    ab = _obbs_aabb(_obbs)
    if ab is None:
        return None
    mn, mx = ab
    top, bot = float(mx[2]), float(mn[2])
    depth_min = max(0.05, 0.30 * (top - bot))
    xs = np.linspace(float(mn[0]), float(mx[0]), n)
    ys = np.linspace(float(mn[1]), float(mx[1]), n)

    def _w(u, v):
        """Frame (u, v) -> world (x, y). Identity when yaw is 0."""
        p = _Rp.dot(np.array([float(u), float(v), 0.0]))
        return float(p[0]), float(p[1])

    hitz = np.full((n, n), np.nan)
    for i, u in enumerate(xs):
        for j, v in enumerate(ys):
            x, y = _w(u, v)
            # Cast past every foreign geom: only own hits are evidence. 2*ngeom
            # recasts always reach an own geom below, since each passes one
            # entry or exit face (the bound control.support_top_hit uses).
            z0 = top + 0.3
            for _ in range(2 * int(model.ngeom)):
                hit = control.support_top_hit(
                    model, data, (float(x), float(y)),
                    z_start=z0, collidable_only=True)
                if hit is None:
                    break
                hz, gid = float(hit[0]), int(hit[1])
                if gid in own:
                    hitz[i, j] = hz
                    break
                z0 = hz - 1e-4  # foreign shadow: keep casting down
    with np.errstate(invalid="ignore"):
        deep = hitz <= (top - depth_min)
        shallow = hitz > (top - depth_min)
    import mujoco
    _rim_gid = np.zeros(1, dtype=np.int32)
    _rim_z = top - depth_min / 2.0  # inside the shallow band, above the floor

    def _rim_ray(u, v, di, dj) -> bool:
        # Thin walls (7 mm) fall between samples, so when the march finds no
        # rim, a horizontal ray at rim height that hits an own geom is the rim.
        vec = _Rp.dot(np.array([float(di), float(dj), 0.0]))
        _x, _y = _w(u, v)
        pnt = np.array([_x, _y, _rim_z])
        # Pass through free-body occupants: a prop already seated would read
        # as "no rim" for the next one.
        # A welded foreign hit still ends the search; no known
        # fixture shows it. Cast past it, with that scene as the test, if one does.
        from robocommons.core import control as _ctl
        for _ in range(8):
            dist = float(mujoco.mj_ray(model, data, pnt, vec, None, 1, -1,
                                       _rim_gid))
            if dist < 0:
                return False
            _b = int(model.geom_bodyid[int(_rim_gid[0])])
            if (int(_rim_gid[0]) not in own
                    and _ctl._free_qpos_adr(model,
                                            int(model.body_rootid[_b]))
                    is not None):
                pnt = pnt + vec * (dist + 1e-4)
                continue
            return int(_rim_gid[0]) in own
        return False

    def _bounded(i, j) -> bool:
        for di, dj in ((1, 0), (-1, 0), (0, 1), (0, -1)):
            k, l = i + di, j + dj
            hit_rim = False
            while 0 <= k < n and 0 <= l < n:
                if shallow[k, l]:
                    hit_rim = True
                    break
                k += di
                l += dj
            if not hit_rim and not _rim_ray(xs[i], ys[j], di, dj):
                return False
        return True

    mouth = np.array([(i, j) for i, j in np.argwhere(deep) if _bounded(i, j)])
    if len(mouth) < 3:
        return None
    mz = hitz[mouth[:, 0], mouth[:, 1]]
    floor_z = float(np.nanmax(mz))  # highest floor point (seat rule)
    x_lo, x_hi = float(xs[mouth[:, 0].min()]), float(xs[mouth[:, 0].max()])
    y_lo, y_hi = float(ys[mouth[:, 1].min()]), float(ys[mouth[:, 1].max()])
    cx, cy = _w((x_lo + x_hi) / 2.0, (y_lo + y_hi) / 2.0)
    center = [cx, cy, (top + floor_z) / 2.0]
    half = [(x_hi - x_lo) / 2.0, (y_hi - y_lo) / 2.0, (top - floor_z) / 2.0]
    return {
        "frame": "world",
        "center": [round(float(v), 4) for v in center],
        "half_extents": [round(float(v), 4)
                         for v in _world_axis_halves(half, yaw)],
        "yaw": round(float(yaw), 9),
        "half_extents_measured": [round(float(v), 4) for v in half],
        "n_interior_cells": int(len(mouth)),
        "grid_resolution": int(n),
        "method": "ray_fallback",
    }


# ── The measurement frame and box helpers ────────────────────────────────────


def body_yaw(model, data, body_id: int) -> float:
    """The body's heading about world z, the frame every cavity here is measured in.

    Both grids (the OBB occupancy grid and the depth-ray fallback) sample in
    this frame. On world axes the answer would change with the way the body
    faces, though rotating a body cannot change its interior.

    Only yaw is removed, because gravity fixes z: ``_verify_cavity_floor``
    casts rays straight down, ``cavity_mouth`` checks +z, ``is_inside``
    compares heights, and a pitched or rolled container really holds something
    different (a bin on its side holds nothing).

    Read from ``data.xmat``: the body x axis projected onto the horizontal
    plane. When the x axis is closer to vertical than the y axis (some asset
    libraries bake rotated root frames into upright objects), the y axis is
    used; that is a fixed quarter turn for the asset, so still the same frame
    at every pose."""
    R = np.asarray(data.xmat[int(body_id)], float).reshape(3, 3)
    v = R[:2, 0]
    if float(np.hypot(v[0], v[1])) < float(np.hypot(R[0, 1], R[1, 1])):
        v = R[:2, 1]
    return float(np.arctan2(v[1], v[0]))


def geom_world_obbs_raw(model, data, geom_ids) -> list:
    """``[(world_center, world_rot 3x3, half_size 3), ...]`` for the given geom ids.

    The raw-handle counterpart of RoboEval's bind-based OBB read."""
    obbs = []
    for g in geom_ids:
        try:
            local = np.asarray(model.geom_aabb[g], float)
            c, s = local[:3], local[3:]
            rot = np.asarray(data.geom_xmat[g], float).reshape(3, 3)
            ctr = np.asarray(data.geom_xpos[g], float) + rot.dot(c)
            obbs.append((ctr, rot, np.asarray(s, float)))
        except Exception:
            continue
    return obbs


def _obbs_aabb(obbs):
    """``(min, max)`` over the OBB corners, in the OBBs' own frame; None if empty."""
    mn = np.array([np.inf] * 3)
    mx = -mn
    for ctr, rot, s in obbs:
        cor = np.array([
            [sx * s[0], sy * s[1], sz * s[2]]
            for sx in (-1, 1) for sy in (-1, 1) for sz in (-1, 1)
        ])
        wc = cor.dot(rot.T) + ctr
        mn = np.minimum(mn, wc.min(0))
        mx = np.maximum(mx, wc.max(0))
    if not np.all(np.isfinite(mn)) or np.any(mx <= mn):
        return None
    return mn, mx


def _world_axis_halves(half, yaw: float) -> list:
    """Halves ``[p, q, hz]`` of the largest world-axis box inside the yaw-frame box ``half``.

    Consumers read ``half_extents`` as world-axis halves. With c=|cos yaw| and
    s=|sin yaw|, (p, q) fits iff ``p*c + q*s <= a`` and ``p*s + q*c <= b``; the
    best of the constraint intersection and each single-constraint optimum
    wins. Every candidate is shrunk onto the feasible set first, so the result
    never over-claims, even near 45 deg where ``det`` is float noise."""
    a, b, hz = (float(v) for v in half)
    c, s = abs(float(np.cos(yaw))), abs(float(np.sin(yaw)))

    def _fit(p, q):
        if p < 0.0 or q < 0.0:
            return None
        d1, d2 = p * c + q * s, p * s + q * c
        t = 1.0
        if d1 > a:
            t = min(t, a / d1)
        if d2 > b:
            t = min(t, b / d2)
        return (t * t * p * q, t * p, t * q)

    det = c * c - s * s
    cands = [
        _fit((a * c - b * s) / det, (b * c - a * s) / det) if det else None,
        _fit(a / (2 * c) if c else 0.0, a / (2 * s) if s else 0.0),
        _fit(b / (2 * s) if s else 0.0, b / (2 * c) if c else 0.0),
        _fit(a, b),  # the yawed box itself, shrunk — always feasible
    ]
    _, p, q = max(x for x in cands if x is not None)
    return [p, q, hz]


def _rotz(yaw: float) -> np.ndarray:
    c, s = np.cos(yaw), np.sin(yaw)
    return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])


# ── The last measured cavity ─────────────────────────────────────────────────


# Last measured cavity per (id(model), body_id), for the goal snapshot: it
# re-binds the container by name, and a re-measure can be occupant-shadowed.
# A model fingerprint guards against a freed model's id being reused.
# Process-lifetime dict; move onto the scene session if models
# ever churn per-process.
_LAST_CAVITY: Dict[tuple, tuple] = {}


def _model_fingerprint(model) -> Optional[tuple]:
    """Cheap identity beyond id(): structure sizes + scene extent."""
    try:
        return (int(model.nbody), int(model.nq),
                round(float(model.stat.extent), 6))
    except Exception:
        return None


def remember_cavity(model, body_id, cavity) -> None:
    """Store the last measured cavity for (model, body), as the goal snapshot's fallback."""
    with suppress(Exception):
        if model is not None and cavity is not None:
            _LAST_CAVITY[(id(model), int(body_id))] = (
                _model_fingerprint(model), dict(cavity))


def recall_cavity(model, body_id) -> Optional[Dict[str, Any]]:
    """The last cavity ``remember_cavity`` stored, or None.

    A fingerprint mismatch (a different model reusing the freed address)
    counts as none."""
    if model is None:
        return None
    try:
        ent = _LAST_CAVITY.get((id(model), int(body_id)))
        if ent is None or ent[0] != _model_fingerprint(model):
            return None
        return ent[1]
    except Exception:
        return None


def cavity_absence_detail(container) -> tuple:
    """Whether a cavity was measured earlier for ``container``, plus evidence text.

    Returns ``(known, evidence)``. A failed measurement does not prove the
    asset has no interior: the selected body may be one part of it, or the
    measurement incomplete.
    """
    try:
        from robocommons.core import control
        from robocommons.core.placement_ops._shared import _raw_handles_of
        m, _, bid = _raw_handles_of(container)
        known = (getattr(container, "_last_cavity", None)
                 or recall_cavity(m, bid)) is not None
        if m is None or bid is None or int(bid) < 0:
            return known, ""
        n = sum(1 for g in control.body_geom_ids(m, int(bid))
                if m.geom_contype[g] != 0 or m.geom_conaffinity[g] != 0)
    except Exception:
        return False, ""
    if known:
        return True, (f" MEASURED: {n} collidable geoms in this body's "
                      "subtree; a cavity was measured earlier this process. "
                      "Compare the current binding, joint state and occlusion "
                      "with that evidence; the previous volume may be stale.")
    return False, (f" MEASURED: {n} collidable geoms in this body's subtree "
                   "and no interior measured at this state. Inspect the "
                   "assembly/interior binding and native region utilities, "
                   "then cross-check geometry and a render. This does not "
                   "prove physical infeasibility or authorize changing 'inside' "
                   "to 'on'.")
