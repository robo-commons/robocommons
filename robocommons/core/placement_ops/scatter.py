"""Verbs that place groups of props, and the settling they end with.

Each verb seats every prop without settling (through ``place_on``, or
``place_inside`` for ``scatter_in``), then, with ``settle=True`` (the
default), settles the whole set together, since settling props one at a
time re-excites their neighbors. ``scatter_on(..., overflow=True)`` moves
props that do not fit, or land out of view or reach, to sibling surfaces.

Sections, in order:

- Scattering props: ``scatter_on``, ``scatter_in``, ``scatter_around``.
- Grids, lines and clusters: ``place_in_grid``, ``place_in_line``,
  ``arrange_clusters``.
- Settling a group and the at-rest check: ``quiesce_props`` and
  ``is_released``, which task code can also call directly.
- Seating a set on one surface: sampling and seating without settling.
- View and reach checks: whether a seat is reachable and seen by the rig
  camera (re-exported as ``in_view_in_reach``).
- Overflow to sibling surfaces, including moving native clutter out of reach.
- Measuring a prop's extent: its world-XY size.
"""
from __future__ import annotations

from contextlib import suppress
from typing import Optional

import numpy as np

from robocommons.core.errors import (PlacementSamplingError,
                                PrimitiveResolutionError)
from robocommons.core.stability import REST_DRIFT_TOL_M


# _phys_log is an env-gated trace print; it never affects poses.
from robocommons.core.placement_ops._shared import (
    _context_of,
    _occupied_circles,
    _occupied_seed,
    _phys_log,
    _centroid_reach_ok,
    _prop_band,
    _raw_handles_of,
    _robot_circles,
    _selected_interaction_points,
    reach_disk_radius,
    t0_contact_offenders,
)
from robocommons.core.placement_ops.predicates import (
    _reseat_if_fallen,
)
# place_on is defined in the package __init__ before this submodule is imported.
from robocommons.core.placement_ops import place_on


# ── Scattering props ─────────────────────────────────────────────────────────


def scatter_on(props, surface, *, clearance: float = 0.005,
               margin: float = 0.0, rng=None, settle: bool = True,
               max_attempts: int = 2000, overflow: bool = False,
               require_reachable_view: bool = False) -> None:
    """Scatter ``props`` onto ``surface`` without collisions, then settle them together.

    Poses come from ``sample_placement_poses`` within the surface's free
    region, avoiding the robot and other props, trying each measured free
    rect (nearest the robot first) and 90° yaws; each prop is seated with
    ``place_on``. ``clearance`` (m) is the preferred spacing; ``max_attempts``
    is the per-prop sampling budget (pass a small one for a quick yes/no fit
    test). With no ``rng``, the env's ``np_random`` is used.

    Raises ``PlacementSamplingError`` when the props do not fit on this
    surface or it is out of reach. ``overflow=True`` lets props that do not
    fit, or land out of view or reach, move to other support surfaces; use
    it only when the task allows changing fixtures.
    ``require_reachable_view=True`` raises ``UnreachableLayoutError`` when a
    prop's centroid stays unreachable by IK."""
    props = list(props)
    if not props:
        return
    env = _context_of(props, surface)
    from robocommons.core.errors import PlacementSamplingError
    def _feas_bad(ps, view: bool = True):
        # Props whose seat fails view/reach or centroid IK; None (unmeasurable)
        # passes. view=True is the seat preference, view=False the hard gate.
        return [p for p in ps
                if _in_view_in_reach(env, p, view=view) is False
                or (view and _centroid_reach_ok(env, p) is False)]

    try:
        _seat_set(env, surface, props, clearance=clearance, margin=margin,
                  rng=rng, max_attempts=max_attempts)
    except PlacementSamplingError as err:
        if not overflow:
            raise
        _overflow_to_siblings(env, surface, props, err, clearance=clearance,
                              margin=margin, rng=rng,
                              max_attempts=max_attempts)
    else:
        # A relaxed draw can seat a prop out of view or reach. Settle first so
        # the check sees the rest state, then route failures to siblings.
        if overflow:
            if settle:
                _settle_scene(props)
            _bad = _feas_bad(props)
            # Rescue on each prop's current support at the pixel-verified visible spot.
            if _bad:
                for p in list(_bad):
                    if not _rescue_visible_seat(env, p, surface, props):
                        break
                _bad = _feas_bad(_bad)
            if _bad:
                with suppress(PlacementSamplingError):  # no sibling fits: keep the primary seat
                    _overflow_to_siblings(
                        env, surface, _bad,
                        PlacementSamplingError(
                            f"{len(_bad)} prop(s) seated outside the rig "
                            f"view/reach disk on {type(surface).__name__}"),
                        clearance=clearance, margin=margin, rng=rng,
                        max_attempts=max_attempts, skip_primary=True)
    # Seats are checked one at a time, so a later move or the settle can
    # invalidate an earlier one. Up to two rounds: settle, re-check all, and
    # re-route failures at the gripper's clearance. Unfixable seats stay.
    if overflow:
        clr = clearance
        with suppress(Exception):
            from robocommons.core import control as _gctl
            _rg = _gctl.gripper_envelope_radius(
                env.model, env.data,
                int(getattr(env, "_robot_base_cache")))
            if _rg:
                clr = max(clr, float(_rg))
        for _round in range(2):
            if settle:
                _settle_scene(props)
            bad = _feas_bad(props)
            if not bad:
                break
            import sys as _sys
            print("[scatter_verify] round", _round + 1, "invalid:",
                  [(str(getattr(p, "body_id", "?")),
                    "view" if _in_view_in_reach(env, p) is False
                    else "grasp") for p in bad],
                  file=_sys.stderr, flush=True)
            # Route one prop at a time: a batch call stops at the first decline.
            # A declined prop keeps its seat.
            _stuck = 0
            for _p in bad:
                try:
                    _overflow_to_siblings(
                        env, surface, [_p],
                        PlacementSamplingError(
                            f"seat invalidated at the settled state "
                            f"(round {_round + 1})"),
                        clearance=clr, margin=margin, rng=rng,
                        max_attempts=max_attempts, skip_primary=True)
                except PlacementSamplingError:
                    _stuck += 1
            if _stuck == len(bad):
                break  # nobody moved; no progress possible
    # With require_reachable_view (set only by compiler_render), an unreachable
    # prop fails construction here rather than later in validation's constraint
    # check: move each residual to its deterministic visible spot, re-check, and
    # raise only if centroid IK still fails.
    if require_reachable_view:
        # Route with view=True, then hard-gate on centroid IK only: camera
        # framing is advisory.
        _resid = _feas_bad(props)
        if _resid:
            for _p in _resid:
                _rescue_visible_seat(env, _p, surface, props)
            if settle:
                _settle_scene(props)
            _hard = _feas_bad(props, view=False)  # centroid IK only
            if _hard:
                _diag_gate_breakdown(env, surface, _hard)  # names view/centroid IK
                # Re-authorable, not terminal: base retries are exhausted, so
                # ask for a reachable layout. The distinct error type keeps it
                # apart from the terminal MeasuredInfeasibilityError.
                from robocommons.core.errors import UnreachableLayoutError
                _nm = ", ".join(sorted(
                    str(getattr(p, "body_id", None) or type(p).__name__)
                    for p in _hard))
                _br = getattr(env, "_reach_base_and_radius", lambda: None)()
                _rctx = (f" base=({_br[0]:.2f},{_br[1]:.2f}) reach={_br[2]:.2f}m"
                         if _br else "")
                raise UnreachableLayoutError(
                    f"{len(_hard)} interactable(s) [{_nm}] have no "
                    f"reachable+graspable seat on "
                    f"{type(surface).__name__} from the current robot base"
                    f"{_rctx} — retry a collision-free robot stance, then "
                    f"resample the free regions and fitting orientations of "
                    f"this same support fixture")
    # A scatter is a re-draw: drop stale episode-t0 captures (the loops above
    # quiesce before the final seats) so the next quiesce captures the reset pose.
    from robocommons.core.placement_ops._shared import invalidate_episode_t0
    invalidate_episode_t0(props)
    if settle:
        _settle_scene(props)


def scatter_in(props, container, *, clearance: float = 0.005,
               rng=None, settle: bool = True,
               max_attempts: int = 2000) -> None:
    """Scatter ``props`` on the floor of ``container``'s measured cavity, then settle.

    For a sink basin, an open drawer or a microwave. Samples in the first
    interior free rect that fits every prop in some 90° yaw, avoiding props
    already in the cavity, and seats each with ``place_inside(position=...)``.
    If sampling fails, each prop is placed with ``place_inside``'s own
    packing, which seats even a prop that does not fit. Raises when the
    container has no measured cavity. Props never overflow to other
    containers."""
    from robocommons.core.errors import PlacementSamplingError
    from robocommons.core.placement_ops._shared import _cavity_occupied_circles
    from robocommons.core.placement_ops.arrange_rel import place_inside
    from robocommons.core.placement_sampling import sample_placement_poses

    props = list(props)
    if not props:
        return
    env = _context_of(props, container)
    # The interior resolver lives on SceneContext; framework envs lack it.
    _fn = getattr(env, "_resolve_interior_placement_regions", None)
    if not callable(_fn):
        from robocommons.core.scene_context import SceneContext
        m, d, _bid = _raw_handles_of(container)
        _fn = SceneContext(m, d)._resolve_interior_placement_regions
    rects = _fn(container)  # missing cavity raises here (set_state guidance)
    from robocommons.core.cavity import interior_cavity_of
    cavity = interior_cavity_of(container)

    # first (largest) rect that fits every prop in some 90° yaw
    region = rects[0]
    exts = [_xy_extent(p) for p in props]
    for (rx0, rx1), (ry0, ry1) in rects:
        sx, sy = float(rx1 - rx0), float(ry1 - ry0)
        if all((sx >= ex and sy >= ey) or (sx >= ey and sy >= ex)
               for ex, ey in exts):
            region = ((rx0, rx1), (ry0, ry1))
            break
    ids = {_raw_handles_of(p)[2] for p in props}
    occ = _cavity_occupied_circles(container, cavity, exclude_ids=ids)
    try:
        poses = sample_placement_poses(
            env, container, props, region=region, clearance=clearance,
            rng=rng, max_attempts=max_attempts, occupied=occ or None)
    except PlacementSamplingError:
        poses = None
    if poses is None:
        for p in props:
            place_inside(p, container, settle=False)
    else:
        for p, pose in zip(props, poses):
            # sampler z is the exterior top; place_inside sets the interior z
            place_inside(p, container,
                         position=(float(pose[0]), float(pose[1])),
                         settle=False)
    # re-draw: drop stale episode-t0 baselines (see scatter_on)
    from robocommons.core.placement_ops._shared import invalidate_episode_t0
    invalidate_episode_t0(props)
    if settle:
        _settle_scene(props)


def scatter_around(props, anchor, *, surface=None, mode="around", rng=None,
                   settle=True, max_attempts=200, radius_scale=1.0) -> list:
    """Scatter clutter props around ``anchor``, or on its top with ``mode="covering"``.

    Each prop is drawn from an annulus around the anchor, or the anchor's top
    face; the radii come from the anchor's and the prop's measured XY
    extents, and the outer radius grows by one prop half-extent every
    ``max_attempts // 10`` attempts. ``radius_scale`` scales the annulus
    width. A seat is accepted only if the prop penetrates nothing but its
    support at that moment (``t0_contact_offenders``). A prop with no clean
    seat goes back to its prior pose and is left out of the result, so
    clutter density never fails a task. After the final settle, props
    penetrating more than 5 mm are reverted. Returns the props seated.

    ``surface`` defaults to the anchor's recorded support, else the body a
    ray cast down from the anchor hits; raises ``PrimitiveResolutionError``
    if there is none. With no ``rng``, draws come from the env's per-episode
    ``np_random``; a fixed ``default_rng(k)`` at the call site would make
    every episode identical."""
    # No robot purge after homing; the robot is already posed, so the
    # per-seat gate rejects robot penetration.
    props = list(props)
    if not props:
        return []
    if mode not in ("around", "covering"):
        raise PrimitiveResolutionError(
            f"scatter_around: unknown mode {mode!r} (around|covering)")
    env = _context_of(props, anchor)
    if surface is None and mode == "around":
        surface = getattr(anchor, "_support_surface", None)
        if surface is None:
            # _support_surface does not survive stage rebuilds, so raycast down
            # from the anchor: the first non-self body hit is the support.
            try:
                import mujoco

                from robocommons.core.control import (_subtree_body_ids,
                                                 body_world_aabb)
                from robocommons.core.measured_prop import MeasuredProp
                m0, d0, ab = _raw_handles_of(anchor)
                if m0 is not None and ab >= 0:
                    bb = body_world_aabb(m0, d0, int(ab))
                    own = set(_subtree_body_ids(m0, int(ab)))
                    # Cast from the anchor center: mj_ray skips geoms that
                    # contain the origin, so a start below the AABB would pass
                    # through the support. The world body (0) is never a support.
                    org = np.array([
                        0.5 * (bb[0][0] + bb[1][0]),
                        0.5 * (bb[0][1] + bb[1][1]),
                        0.5 * (float(bb[0][2]) + float(bb[1][2]))])
                    gid = np.zeros(1, dtype=np.int32)
                    down = np.array([0.0, 0.0, -1.0])
                    for _hop in range(6):
                        # Exclude the anchor body: stepping past it by eps
                        # would start inside a flush support.
                        dist = mujoco.mj_ray(m0, d0, org, down, None, 1,
                                             int(ab), gid)
                        if dist < 0 or int(gid[0]) < 0:
                            break
                        hb = int(m0.geom_bodyid[int(gid[0])])
                        if hb == 0:
                            break  # bare floor plane — not a usable surface
                        if hb not in own:
                            surface = MeasuredProp(m0, d0, hb)
                            surface._env = getattr(anchor, "_env", None)
                            break
                        org = org + down * (float(dist) + 1e-4)
            except Exception:
                surface = None
        if surface is None:
            raise PrimitiveResolutionError(
                "scatter_around: could not measure a support under the "
                "anchor — place_on the anchor first or pass surface=")
    # Prefer the env's per-episode generator so draws replay at the episode seed.
    rng = rng if rng is not None else (
        getattr(env, "np_random", None) or np.random.default_rng())
    from robocommons.core import control
    aex, aey = _xy_extent(anchor)
    a_half = 0.5 * max(aex, aey)
    kept, priors = [], {}
    for p in props:
        m, d, _pb = _raw_handles_of(p)
        prior = (np.asarray(p.body.get_position(), float).copy(),
                 np.asarray(p.body.get_quaternion(), float).copy())
        priors[id(p)] = prior
        pex, pey = _xy_extent(p)
        p_half, p_diam = 0.5 * max(pex, pey), max(pex, pey, 1e-3)
        r_lo = a_half + p_half + 0.005  # drop-clearance margin, solver-scale
        r_hi = r_lo + float(radius_scale) * p_diam
        seat = anchor if mode == "covering" else surface
        rob = _robot_circles(env, seat, z_extent=_prop_band([p]))
        ax, ay = np.asarray(anchor.body.get_position(), float)[:2]
        step = max(int(max_attempts) // 10, 1)
        seated = False
        # place_on is too slow per attempt: the first candidate runs it to learn
        # the seat z and quat, later ones set_pose there. Candidates off the
        # seat's XY AABB are skipped, since place_on would have clamped them.
        learned_z = None
        seat_quat = None
        try:
            from robocommons.core.placement_sampling import _prop_world_aabb
            _sb = _prop_world_aabb(seat)
        except Exception:
            _sb = None
        for att in range(int(max_attempts)):
            if att and att % step == 0:
                r_hi += p_half  # measured escalation (one half-extent per tenth)
            if mode == "covering":
                x = float(ax + rng.uniform(-a_half, a_half))
                y = float(ay + rng.uniform(-a_half, a_half))
            else:
                r = float(rng.uniform(r_lo, r_hi))
                th = float(rng.uniform(0.0, 2.0 * np.pi))
                x = float(ax + r * np.cos(th))
                y = float(ay + r * np.sin(th))
            if any((x - cx) ** 2 + (y - cy) ** 2 < cr * cr
                   for cx, cy, cr in rob):
                continue
            if _sb is not None and not (
                    float(_sb[0][0]) <= x <= float(_sb[1][0])
                    and float(_sb[0][1]) <= y <= float(_sb[1][1])):
                continue  # off the seat surface — the clamp would move it
            try:
                if learned_z is None:
                    place_on(p, seat, position=(x, y), settle=False)
                    learned_z = float(getattr(p, "_placed_z", None)
                                      or p.body.get_position()[2])
                    seat_quat = np.asarray(
                        p.body.get_quaternion(), float).copy()
                else:
                    p.set_pose(position=np.array([x, y, learned_z]),
                               quat=seat_quat)
            except Exception:
                continue
            allowed = (seat,) if mode == "covering" else (surface,)
            if not t0_contact_offenders([p], allowed_bodies=allowed):
                seated = True
                break
        if not seated:
            p.set_pose(position=prior[0], quat=prior[1])
        if seated:
            kept.append(p)
            # No per-prop settle (it steps the whole scene each time).
            # Seats hover ~5 mm at drop clearance; the final settle and purge
            # below own correctness.
        else:
            _phys_log(
                f"[physics][scatter_around] {type(p).__name__} found no "
                f"clean seat in {max_attempts} attempts — dropped "
                f"(fail-open clutter)")
    if settle and kept:
        m, d, _ = _raw_handles_of(kept[0])
        if m is not None and d is not None:
            control.settle_raw(m, d, max_steps=600)
        # Resting contact is expected; only penetration deeper than 5 mm reverts.
        for p in t0_contact_offenders(kept, dist_tol=5e-3):
            pr = priors[id(p)]
            p.set_pose(position=pr[0], quat=pr[1])
            kept = [q for q in kept if q is not p]
            _phys_log(
                f"[physics][scatter_around] {type(p).__name__} deep-"
                f"penetrating after settle — reverted (purge)")
        if m is not None and d is not None:
            control.settle_raw(m, d, max_steps=300)
    return kept


# ── Grids, lines and clusters ────────────────────────────────────────────────


def place_in_grid(props, surface, *, rows: Optional[int] = None,
                  cols: Optional[int] = None, clearance: float = 0.01,
                  margin: float = 0.0, settle: bool = True) -> None:
    """Place ``props`` row by row in a grid centered in the surface's placement region.

    Cell pitch is the largest per-axis XY extent in the set plus
    ``clearance`` (m). ``rows`` and ``cols`` default to a near-square grid;
    ``margin`` (m) must stay free at the region edges. Raises
    ``PlacementError`` when the grid has too few cells or does not fit the
    region."""
    from robocommons.core.errors import PlacementError
    from robocommons.core.placement_sampling import _prop_world_aabb
    props = list(props)
    if not props:
        return
    env = _context_of(props, surface)
    (x0, x1), (y0, y1) = env._resolve_placement_region(surface)
    n = len(props)
    if cols is None:
        cols = (int(np.ceil(np.sqrt(n))) if rows is None
                else int(np.ceil(n / max(1, int(rows)))))
    cols = max(1, int(cols))
    if rows is None:
        rows = int(np.ceil(n / cols))
    rows = max(1, int(rows))
    if rows * cols < n:
        raise PlacementError(
            f"place_in_grid: {rows}x{cols} grid holds {rows * cols} < {n} props")
    hx = hy = 0.0
    for p in props:
        r = float(getattr(p, "footprint_radius", 0.0) or 0.0)
        phx = phy = r
        bb = _prop_world_aabb(p)
        if bb is not None:
            ext = np.asarray(bb[1], float) - np.asarray(bb[0], float)
            if np.all(np.isfinite(ext[:2])) and ext[0] > 0 and ext[1] > 0:
                phx, phy = float(ext[0]) / 2.0, float(ext[1]) / 2.0
        hx, hy = max(hx, phx), max(hy, phy)
    pitch_x = 2.0 * hx + float(clearance)
    pitch_y = 2.0 * hy + float(clearance)
    need_x = cols * pitch_x - float(clearance) + 2.0 * float(margin)
    need_y = rows * pitch_y - float(clearance) + 2.0 * float(margin)
    if need_x > (x1 - x0) + 1e-9 or need_y > (y1 - y0) + 1e-9:
        raise PlacementError(
            f"place_in_grid: {rows}x{cols} grid needs "
            f"{need_x:.3f}x{need_y:.3f} m but region is "
            f"{x1 - x0:.3f}x{y1 - y0:.3f} m — widen region or shrink grid")
    cx, cy = (x0 + x1) / 2.0, (y0 + y1) / 2.0
    sx = cx - (cols - 1) * pitch_x / 2.0
    sy = cy - (rows - 1) * pitch_y / 2.0
    for i, p in enumerate(props):
        r, c = divmod(i, cols)
        place_on(p, surface,
                 position=(sx + c * pitch_x, sy + r * pitch_y, 0.0),
                 settle=False)
    if settle:
        _settle_scene(props)


def place_in_line(props, surface, *, axis: str = "x", clearance: float = 0.01,
                  margin: float = 0.0, settle: bool = True) -> None:
    """Place ``props`` in a line along ``axis`` (``'x'`` or ``'y'``).

    A one-row or one-column :func:`place_in_grid`."""
    n = len(list(props))
    rows, cols = (1, n) if str(axis).lower() == "x" else (n, 1)
    place_in_grid(props, surface, rows=rows, cols=cols,
                  clearance=clearance, margin=margin, settle=settle)


def arrange_clusters(groups, surface, *, clearance: float = 0.005,
                     rng=None, settle: bool = True) -> None:
    """Arrange each group of props as its own cluster.

    The placement region is split into a near-square grid of equal cells, one
    per group, and each group is scattered within its cell."""
    groups = [list(g) for g in groups if g]
    if not groups:
        return
    flat = [p for g in groups for p in g]
    env = _context_of(flat, surface)
    (x0, x1), (y0, y1) = env._resolve_placement_region(surface)
    k = len(groups)
    ncols = int(np.ceil(np.sqrt(k)))
    nrows = int(np.ceil(k / ncols))
    dx, dy = (x1 - x0) / ncols, (y1 - y0) / nrows
    from robocommons.core.placement_sampling import sample_placement_poses
    seed = _occupied_seed(flat, surface, env)
    for gi, group in enumerate(groups):
        r, c = divmod(gi, ncols)
        cell = ((x0 + c * dx, x0 + (c + 1) * dx),
                (y0 + r * dy, y0 + (r + 1) * dy))
        poses = sample_placement_poses(
            env, surface, group, region=cell, clearance=clearance, rng=rng,
            occupied=seed or None)
        for p, pose in zip(group, poses):
            place_on(p, surface, position=pose, settle=False)
    if settle:
        _settle_scene(flat)


# ── Settling a group and the at-rest check ───────────────────────────────────


def _settle_scene(props) -> None:
    """Settle all props together, record rest orientations, then quiesce.

    Per-prop settles would re-excite siblings."""
    m = getattr(props[0], "model", None)
    d = getattr(props[0], "data", None)
    if m is not None and d is not None:
        from robocommons.core import control
        control.settle_raw(m, d)
    else:
        for p in props:
            if hasattr(p, "settle_until_static"):
                p.settle_until_static()
    for p in props:
        _reseat_if_fallen(p)  # bounded recovery from the recorded seats
        rec = getattr(p, "_record_rest_orientation", None)
        if callable(rec):
            rec()
    quiesce_props(props)


def quiesce_props(props, *, steps: int = 3, drift_tol: float = REST_DRIFT_TOL_M) -> None:
    """Bring props to rest together, as the last step of a settle.

    Takes ``steps`` physics steps, then zeroes the free-joint velocity of
    every prop that moved less than ``drift_tol`` (m) and is in contact, all
    at once, followed by one ``mj_forward``. Props still moving or not in contact are
    left alone. Nonconvex meshes can rock in a contact limit cycle, holding
    their pose to sub-mm while each step re-injects velocity, so settling
    props one at a time never brings a multi-prop scene to rest.

    Also records the episode-reset baseline (``capture_episode_t0``) and adds
    the props to the env's declared movables. Props without raw
    ``model``/``data`` handles are skipped."""
    import mujoco

    from robocommons.core import control
    props = [p for p in props
             if getattr(p, "model", None) is not None
             and getattr(p, "data", None) is not None]
    if not props:
        return
    # Every generated layout ends with quiesce_props, so it records
    # the declared movables the seed-variation check (_p6_seed_verdict) expects
    # to re-draw. Ceiling: a caller passing a filtered list records a smaller
    # set (the check then only requires that some prop varies), and a declared
    # but never-scattered receptacle is still checked (only is_welded screens
    # it). Upgrade: also record the drawn set and check declared-and-drawn.
    for _p in props:
        _dm = getattr(getattr(_p, "_env", None), "_declared_movables", None)
        if _dm is not None and int(_p.body_id) not in _dm:
            _dm.append(int(_p.body_id))
    m, d = props[0].model, props[0].data
    start_time = float(d.time)
    p0 = {id(p): np.asarray(p.body.get_position(), float).copy() for p in props}
    q0 = {id(p): np.asarray(d.xquat[p.body_id], float).copy() for p in props}
    dofs = {id(p): control._free_dofadr(m, p.body_id) for p in props}
    initial_velocity = {id(p): float(np.linalg.norm(d.qvel[dofs[id(p)]:dofs[id(p)] + 6]))
                        if dofs[id(p)] is not None else 0. for p in props}
    for _ in range(int(steps)):
        mujoco.mj_step(m, d)
    adopted = False
    receipts = []
    for p in props:
        pre_velocity = (float(np.linalg.norm(d.qvel[dofs[id(p)]:dofs[id(p)] + 6]))
                        if dofs[id(p)] is not None else 0.)
        before_zero = (np.asarray(p.body.get_position(), float).copy(),
                       np.asarray(d.xquat[p.body_id], float).copy())
        drift = float(np.linalg.norm(
            np.asarray(p.body.get_position(), float) - p0[id(p)]))
        mode = "quiesce_not_adopted"
        receipts.append((p, pre_velocity, before_zero, mode))
        if drift >= float(drift_tol):
            continue
        try:
            if not p._in_any_contact():
                continue
        except Exception:
            continue
        dof = control._free_dofadr(p.model, p.body_id)
        if dof is not None:
            p.data.qvel[dof:dof + 6] = 0.0
            adopted = True
            receipts[-1] = (p, pre_velocity, before_zero, "pose_window_quiesced")
    if adopted:
        mujoco.mj_forward(m, d)
    for p, pre_velocity, before_zero, mode in receipts:
        control.record_settle_evidence(m, d, source="quiesce_props", mode=mode,
            steps=steps, start_time=start_time, initial_qvel_norm=initial_velocity[id(p)],
            pre_qvel_norm=pre_velocity, window=[(p0[id(p)], q0[id(p)]), before_zero],
            body_id=p.body_id, contact_required=True, window_steps=steps,
            window_measurement="endpoints")
    # Pin each prop's post-settle quat as the orientation-check baseline. Draw
    # verbs invalidate it first, so a later goal-layout quiesce keeps the
    # initial-stage baseline.
    from robocommons.core.placement_ops._shared import capture_episode_t0
    capture_episode_t0(props)


def is_released(prop, *, atol: float = 0.05) -> bool:
    """Whether the prop is at rest and not touching the robot.

    At rest means the prop's ``is_static(atol)`` holds or, without that
    method, every free-joint velocity component is within ``atol``. The robot
    is the actuated kinematic tree; with no robot in the scene a static prop
    counts as released. False when the velocity cannot be read.
    """
    m, d, bid = _raw_handles_of(prop)
    # Prefer the prop's own is_static(atol); fall back to the raw qvel norm.
    static = None
    fn = getattr(prop, "is_static", None)
    if callable(fn):
        try:
            static = bool(fn(atol))
        except Exception:
            static = None
    if static is None:
        if m is None or d is None or bid < 0:
            return False  # no velocity evidence: fail closed
        from robocommons.core import control
        dof = control._free_dofadr(m, bid)
        static = (dof is None or bool(np.allclose(
            np.asarray(d.qvel[dof:dof + 6], float), 0.0, atol=atol)))
    if not static:
        return False
    if m is None or d is None or bid < 0:
        return True  # static, and no handles to read contacts from
    from types import SimpleNamespace

    from robocommons.core import control, stability
    from robocommons.core.scene_context import _actuated_tree_bodies
    robot_bodies = _actuated_tree_bodies(m)
    if not robot_bodies:
        return True  # no robot in the scene — vacuously released
    with suppress(Exception):
        import mujoco
        mujoco.mj_forward(m, d)
    robot_geoms: set = set()
    for b in robot_bodies:
        gadr, gnum = int(m.body_geomadr[b]), int(m.body_geomnum[b])
        robot_geoms.update(range(gadr, gadr + gnum))
    return not stability.contact_between(
        SimpleNamespace(data=d), control.body_geom_ids(m, bid), robot_geoms)


# ── Seating a set on one surface ─────────────────────────────────────────────


def _seat_set(env, surface, props, *, clearance, margin, rng,
              max_attempts) -> None:
    """Sample and seat ``props`` on one surface without settling.

    Raises PlacementSamplingError when no reachable, contact-free seats are found."""
    from robocommons.core.placement_sampling import sample_placement_poses

    # A cluttered surface's free space is several rects: keep each rect that
    # fits every prop in some 90° yaw. None left = the sampler's primary region.
    regions = []
    _all_rects = []
    _rects_fn = getattr(env, "_resolve_placement_regions", None)
    if callable(_rects_fn):
        exts = [_xy_extent(p) for p in props]
        try:
            for (rx0, rx1), (ry0, ry1) in _rects_fn(surface):
                _all_rects.append(((float(rx0), float(rx1)),
                                   (float(ry0), float(ry1))))
                sx, sy = float(rx1 - rx0), float(ry1 - ry0)
                if all((sx >= ex and sy >= ey) or (sx >= ey and sy >= ex)
                       for ex, ey in exts):
                    regions.append(((rx0, rx1), (ry0, ry1)))
        except Exception:
            regions = []
            _all_rects = []
    # Try rects nearest the robot base first; the stable sort keeps area order on ties.
    _br = getattr(env, "_reach_base_and_radius", lambda: None)()
    if _br is not None and len(regions) > 1:
        bx, by, _ = _br

        def _rect_d(r):
            (rx0, rx1), (ry0, ry1) = r
            dx = max(rx0 - bx, 0.0, bx - rx1)
            dy = max(ry0 - by, 0.0, by - ry1)
            return dx * dx + dy * dy
        regions.sort(key=_rect_d)
    _occ = _occupied_seed(props, surface, env) or None

    # Contact veto inside the sampler's attempt budget (probe-seat, forward,
    # restore): catches welded geometry the occupancy seeds miss. Fails open.
    def _t0_ok(p, xyz):
        try:
            pr = (np.asarray(p.body.get_position(), float).copy(),
                  np.asarray(p.body.get_quaternion(), float).copy())
            p.set_pose(position=np.asarray(xyz, float), quat=pr[1])
            bad = t0_contact_offenders([p], allowed_bodies=(surface,))
            p.set_pose(position=pr[0], quat=pr[1])
            return not bad  # Centroid IK is checked at final seat admission.
        except Exception:
            return True

    # Skip rects whose nearest point is out of reach; if none remain, raise
    # rather than fall back to the primary rect.
    br = getattr(env, "_reach_base_and_radius", lambda: None)()
    _has_exact_part = any(
        _selected_interaction_points(env, p) for p in props)
    if br is not None and regions and not _has_exact_part:
        _bx, _by, _rr = br
        # Use the sampler's own reach disk for the smallest footprint, so every
        # kept rect is one the draws can seat.
        _rr = reach_disk_radius(_rr, min(
            float(getattr(p, "footprint_radius", 0.0) or 0.0) for p in props))
        _kept_r = []
        for (rx0, rx1), (ry0, ry1) in regions:
            ndx = max(rx0 - _bx, 0.0, _bx - rx1)
            ndy = max(ry0 - _by, 0.0, _by - ry1)
            if (ndx * ndx + ndy * ndy) <= _rr * _rr:
                _kept_r.append(((rx0, rx1), (ry0, ry1)))
        if not _kept_r:
            raise PlacementSamplingError(
                f"every measured rect of {type(surface).__name__} lies "
                f"wholly beyond the arm's reach ({_rr:.2f} m from "
                f"({_bx:.2f},{_by:.2f})) — the surface is robot-"
                f"infeasible from the current stance; retry a collision-free "
                f"robot stance and resample this surface's regions")
        regions = _kept_r
    # No rect fits the whole set: give each prop (largest first) the nearest
    # rect it fits and recurse per group. Each group fits its rect, so the
    # recursion does not partition again. Props that fit no rect go alone.
    if not regions and _all_rects and len(props) > 1:
        _order = list(_all_rects)
        if _br is not None:
            _pbx, _pby, _ = _br

            def _rd(r):
                (rx0, rx1), (ry0, ry1) = r
                dx = max(rx0 - _pbx, 0.0, _pbx - rx1)
                dy = max(ry0 - _pby, 0.0, _pby - ry1)
                return dx * dx + dy * dy
            _order.sort(key=_rd)
        _groups: dict = {}
        _unfit = []
        for p in sorted(props,
                        key=lambda q: -float(np.prod(_xy_extent(q)))):
            ex, ey = _xy_extent(p)
            for _ri, ((rx0, rx1), (ry0, ry1)) in enumerate(_order):
                sx, sy = float(rx1 - rx0), float(ry1 - ry0)
                if (sx >= ex and sy >= ey) or (sx >= ey and sy >= ex):
                    _groups.setdefault(_ri, []).append(p)
                    break
            else:
                _unfit.append(p)
        if _groups:
            for _ri in sorted(_groups):
                _seat_set(env, surface, _groups[_ri], clearance=clearance,
                          margin=margin, rng=rng, max_attempts=max_attempts)
            for p in _unfit:
                _seat_set(env, surface, [p], clearance=clearance,
                          margin=margin, rng=rng, max_attempts=max_attempts)
            return
    _last = None
    poses = None
    _region = None
    for region in (regions or [None]):
        try:
            poses = sample_placement_poses(
                env, surface, props, region=region, clearance=clearance,
                margin=margin, rng=rng, max_attempts=max_attempts,
                occupied=_occ, accept_fn=_t0_ok)
            _region = region
            break
        except PlacementSamplingError as e:
            _last = e
            continue
    if poses is None:
        raise _last
    for p, pose in zip(props, poses):
        place_on(p, surface, position=pose, settle=False)
    # The sampler cannot see concave fixtures or the robot's true shape: check
    # real contacts, re-sample only offenders, and raise on exhaustion. These
    # are task props, so never fail open.
    bad = []
    for _round in range(4):
        bad = t0_contact_offenders(props, allowed_bodies=(surface,))
        if not bad or _round == 3:
            break
        clean_occ = list(_occ or [])
        for p in props:
            if any(p is b for b in bad):
                continue
            pos = np.asarray(p.body.get_position(), float)
            clean_occ.append((float(pos[0]), float(pos[1]),
                              float(getattr(p, "footprint_radius", 0.0)
                                    or 0.0)))
        try:
            re_poses = sample_placement_poses(
                env, surface, bad, region=_region, clearance=clearance,
                margin=margin, rng=rng, max_attempts=max_attempts,
                occupied=clean_occ or None, accept_fn=_t0_ok)
        except PlacementSamplingError:
            break
        for p, pose in zip(bad, re_poses):
            place_on(p, surface, position=pose, settle=False)
    if bad:
        _det = "; ".join(
            f"{o[0]} penetrates {o[1]} by {o[2] * 1000:.1f} mm"
            for o in (getattr(p, "_t0_offense", None) for p in bad) if o)
        raise PlacementSamplingError(
            f"t0 contact gate: {len(bad)} prop(s) seated in penetration on "
            f"{type(surface).__name__} after re-sample rounds: "
            f"{_det or [type(p).__name__ for p in bad]} — the region "
            f"overlaps geometry the occupancy seed cannot see; prefer a "
            f"different region on the same surface or an explicit clear "
            f"position")


# ── View and reach checks ────────────────────────────────────────────────────


def _in_view_in_reach(env, prop, view: bool = True):
    """Whether the prop's seat is within the reach disk and seen by the rig camera.

    None when there is no camera or robot to judge against; callers treat
    None as no objection. View is judged by rendered pixels when a renderer
    is available, since a seat inside the camera frustum can still be hidden
    by the robot's arm; headless, it falls back to a frustum test.

    ``view=False`` checks only centroid IK (``_centroid_reach_ok``), the hard
    requirement. Framing is a preference when choosing seats: a reachable
    seat the camera does not frame is kept, not failed."""
    try:
        from robocommons.core.control import camera_basis, point_in_frustum
        if not view:
            return _centroid_reach_ok(env, prop)
        # Camera framing is a sampling preference, never a mechanical veto.
        from robocommons.core.reachability import centroid_position
        rm, rd, bid = _raw_handles_of(prop)
        positions = [centroid_position(rm, rd, bid).tolist()]
        m = getattr(env, "model", None)
        d = getattr(env, "data", None)
        cam = getattr(env, "_rig_cam", None)
        basis = (camera_basis(m, d, cam)
                 if m is not None and d is not None else None)
        br = getattr(env, "_reach_base_and_radius", lambda: None)()
        if basis is None and br is None:
            return None
        if br is not None:
            bx, by, reach = br
            from robocommons.core.placement_ops._shared import reach_disk_radius
            _rr = reach_disk_radius(reach, getattr(prop, "footprint_radius", 0.0))
            if any((pos[0] - bx) ** 2 + (pos[1] - by) ** 2 > _rr ** 2
                   for pos in positions):
                return False
        if view and cam and m is not None and d is not None:
            # Pixels decide when a renderer works: a center-point frustum test
            # misjudges props near the frame edge.
            with suppress(Exception):  # headless: fall through to the frustum verdict
                from robocommons.core.control import _subtree_body_ids
                from robocommons.core.scene_assembly import rig_visibility
                vf = rig_visibility(
                    m, d, str(cam),
                    [int(b) for b in _subtree_body_ids(
                        m, int(prop.body_id))])
                return vf > 0.0
            if basis is not None and not any(
                    point_in_frustum(basis, pos) for pos in positions):
                return False
        return True
    except Exception:
        return None


def _visible_spot_on(env, surface, prop=None):
    """A free, reachable (x, y) on ``surface`` whose own pixel the rig camera sees.

    One segmentation render: the point's pixel must belong to the surface, so
    occluders count. Prefers the best-framed point, then the one nearest the
    base. Returns None when there is no such point or it cannot be judged."""
    try:
        import mujoco
        import numpy as _np

        from robocommons.core.control import (_subtree_body_ids, camera_basis)
        m = getattr(env, "model", None)
        d = getattr(env, "data", None)
        cam = getattr(env, "_rig_cam", None)
        if m is None or d is None or not cam:
            return None
        basis = camera_basis(m, d, cam)
        br = getattr(env, "_reach_base_and_radius", lambda: None)()
        if basis is None or br is None:
            return None
        cpos, R, half = basis
        bx, by, reach = br
        cid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_CAMERA, str(cam))
        W, H = 160, 120
        # Shared per-model renderer; the cache owns it, so do not close it here.
        from robocommons.core.robot_attach import _rig_renderer
        r = _rig_renderer(m, (W, H))
        r.update_scene(d, camera=cid)
        seg = r.render()[:, :, 0].astype(int)
        sgeoms = set()
        for b in _subtree_body_ids(m, int(surface.body_id)):
            ga = int(m.body_geomadr[b])
            sgeoms.update(range(ga, ga + int(m.body_geomnum[b])))
        z = float(env._resolve_surface_top_z(surface, ()))
        # fovy bounds the vertical half-extent; horizontal scales by aspect
        fy = (H / 2.0) / half
        # Grid the region place_on clamps into, inset by the prop's footprint
        # so the clamp does not snap the point back.
        _pr = float(getattr(prop, "footprint_radius", 0.0) or 0.0)
        _pex, _pey = _xy_extent(prop) if prop is not None else (0.0, 0.0)
        _phx = max(0.5 * _pex, _pr) if prop is not None else 0.0
        _phy = max(0.5 * _pey, _pr) if prop is not None else 0.0
        _m = max(0.05, _pr + 0.005)
        from robocommons.core.placement_ops._shared import reach_disk_radius
        _rr = min(reach_disk_radius(reach, _pr), 0.9 * float(reach))
        # Reject points whose per-axis footprint overlaps any sibling or robot
        # bound, matching sample_placement_poses and audit_pairwise_separation.
        _occ = (_occupied_seed([prop], surface, env, per_axis=True)
                if prop is not None else [])
        _occ_rects = [
            (float(ox), float(oy),
             float(oext[0]), float(oext[1] if len(oext) == 2 else oext[0]))
            for ox, oy, *oext in _occ if oext
        ]
        _regs = []
        if hasattr(env, "_resolve_placement_regions"):
            with suppress(Exception):
                _regs = list(env._resolve_placement_regions(
                    surface, surface_z=z) or [])
        if not _regs:
            try:
                _regs = [env._resolve_placement_region(surface, surface_z=z)]
            except Exception:
                _regs = list(env._resolve_placement_regions(surface))
        best = None
        for (x0, x1), (y0, y1) in _regs:
            for x in _np.arange(x0 + _m, x1 - _m + 1e-9, 0.06):
                for y in _np.arange(y0 + _m, y1 - _m + 1e-9, 0.06):
                    dd = (x - bx) ** 2 + (y - by) ** 2
                    if dd > _rr ** 2:
                        continue
                    if any(abs(x - ox) < ohx + _phx + 0.008
                           and abs(y - oy) < ohy + _phy + 0.008
                           for ox, oy, ohx, ohy in _occ_rects):
                        continue
                    v = _np.array([x, y, z], float) - cpos
                    depth = float(-R[:, 2] @ v)
                    if depth <= 1e-6:
                        continue
                    u = int(W / 2.0 + fy * float(R[:, 0] @ v) / depth)
                    vv = int(H / 2.0 - fy * float(R[:, 1] @ v) / depth)
                    if not (0 <= u < W and 0 <= vv < H):
                        continue
                    if int(seg[vv, u]) not in sgeoms:
                        continue  # occluded: another geom owns this pixel
                    # Maximize margin to the frame edge (an edge seat is
                    # clipped); nearest-to-base breaks ties.
                    _mg = min(u, W - 1 - u, vv, H - 1 - vv)
                    if best is None or (_mg, -dd) > (best[0], -best[1]):
                        best = (_mg, dd, float(x), float(y))
        return None if best is None else (best[2], best[3])
    except Exception:
        return None


def _rescue_visible_seat(env, prop, default_surface, siblings=()) -> bool:
    """Move ``prop`` to a visible, collision-free spot on its support, else revert."""
    surf = getattr(prop, "_support_surface", None) or default_surface
    spot = _visible_spot_on(env, surf, prop=prop)
    if spot is None:
        return False
    prior = (np.asarray(prop.body.get_position(), float).copy(),
             np.asarray(prop.body.get_quaternion(), float).copy())
    try:
        place_on(prop, surf, position=spot, settle=False)
    except Exception:
        prop.set_pose(position=prior[0], quat=prior[1])
        return False
    if t0_contact_offenders([prop], allowed_bodies=(surf,)):
        prop.set_pose(position=prior[0], quat=prior[1])
        return False
    px, py, pz = (float(v) for v in prop.body.get_position())
    pex, pey = _xy_extent(prop)
    phx, phy = 0.5 * pex, 0.5 * pey
    prz = float(getattr(prop, "footprint_radius_z", 0.02) or 0.02)
    for sib in siblings:
        if sib is prop:
            continue
        try:
            sx, sy, sz = (float(v) for v in sib.body.get_position())
            srz = float(getattr(sib, "footprint_radius_z", 0.02) or 0.02)
            if abs(pz - sz) > prz + srz + 0.02:
                continue
            sex, sey = _xy_extent(sib)
            if (abs(px - sx) < phx + 0.5 * sex + 0.005
                    and abs(py - sy) < phy + 0.5 * sey + 0.005):
                prop.set_pose(position=prior[0], quat=prior[1])
                return False
        except Exception:
            continue
    if _centroid_reach_ok(env, prop) is False:
        prop.set_pose(position=prior[0], quat=prior[1])
        return False
    return True


def _diag_gate_breakdown(env, surface, hard) -> None:
    """Report centroid IK separately from radius and framing preferences.

    A failed finite seat search does not establish global infeasibility.
    This diagnostic prints only; it never changes the mechanical verdict.
    """
    import sys as _sys
    try:
        br = getattr(env, "_reach_base_and_radius", lambda: None)()
        cam = getattr(env, "_rig_cam", None)
        _spot = _visible_spot_on(env, surface, prop=hard[0])
        for p in hard:
            try:
                pos = [float(v) for v in p.body.get_position()]
            except Exception:
                pos = None
            reach_ok = None
            if br is not None and pos is not None:
                bx, by, reach = br
                from robocommons.core.placement_ops._shared import reach_disk_radius
                _rr = reach_disk_radius(
                    reach, getattr(p, "footprint_radius", 0.0))
                _dist = ((pos[0] - bx) ** 2 + (pos[1] - by) ** 2) ** 0.5
                reach_ok = _dist <= _rr
            iv = _in_view_in_reach(env, p)
            gk = _centroid_reach_ok(env, p)
            print(f"[scatter_decline] body={getattr(p,'body_id','?')} "
                  f"pos={None if pos is None else [round(v,3) for v in pos]} "
                  f"reach_ok={reach_ok} view∩reach={iv} centroid_ik={gk} "
                  f"| base={None if br is None else [round(br[0],2),round(br[1],2)]} "
                  f"reach_r={None if br is None else round(br[2],3)} rig_cam={cam!r}",
                  file=_sys.stderr, flush=True)
        print(f"[scatter_decline] deterministic _visible_spot_on(surface)="
              f"{None if _spot is None else [round(v,3) for v in _spot]} "
              f"(None ⇒ search did not establish a framed seat on "
              f"{type(surface).__name__})", file=_sys.stderr, flush=True)
    except Exception as _e:
        print(f"[scatter_decline] diag failed: {_e}", file=_sys.stderr,
              flush=True)


# ── Overflow to sibling surfaces ─────────────────────────────────────────────


def _overflow_to_siblings(env, surface, props, err, *, clearance, margin,
                          rng, max_attempts, skip_primary=False) -> None:
    """Seat what fits on ``surface`` and move the rest to sibling surfaces.

    Largest props are peeled off first. Before siblings, it tries a visible
    clamp seat on the primary and relocating native clutter. ``skip_primary``
    sends every prop straight to siblings. Re-raises ``err`` when nothing holds."""
    import mujoco

    from robocommons.core.errors import PlacementSamplingError
    from robocommons.core.measured_prop import MeasuredProp
    from robocommons.core.scene_assembly import _surface_bodies_by_footprint

    # Greedy largest-first peel; bin-pack if peel order ever matters.
    # skip_primary: the caller already found these seats out of view or reach.
    remaining, overflow = ([], list(props)) if skip_primary \
        else (list(props), [])
    while remaining:
        try:
            _seat_set(env, surface, remaining, clearance=clearance,
                      margin=margin, rng=rng, max_attempts=max_attempts)
            break
        except PlacementSamplingError:
            big = max(remaining, key=lambda p: float(np.prod(_xy_extent(p))))
            remaining.remove(big)
            overflow.append(big)
    # Primary seats out of view or reach would fail later; overflow them too.
    overflow.extend(p for p in remaining
                    if _in_view_in_reach(env, p) is False
                    or _centroid_reach_ok(env, p) is False)
    if not overflow:
        return
    m = getattr(surface, "model", None)
    d = getattr(surface, "data", None)
    if m is None or d is None:
        raise err  # no raw handles → no sibling enumeration possible

    # Before siblings, try one visible, reachable, free point on the primary:
    # the sampler can refuse a cluttered surface that still fits the prop.
    # skip_primary props already failed this in scatter_on.
    if not skip_primary:
        from robocommons.core import control as _sctl
        from robocommons.core.placement_ops import is_on as _is_on
        for p in list(overflow):
            _spot = _visible_spot_on(env, surface, prop=p)
            if _spot is None:
                continue
            pp = ([float(v) for v in p.body.get_position()],
                    [float(v) for v in p.body.get_quaternion()])
            try:
                place_on(p, surface, position=_spot, settle=False)
                _sctl.settle_raw(m, d)
            except Exception:
                p.set_pose(position=pp[0], quat=pp[1])
                continue
            # Every seating path checks real contacts, so a rescue cannot seat
            # one prop inside another.
            if (_is_on(p, surface)
                    and not t0_contact_offenders(
                        [p], allowed_bodies=(surface,))
                    and _in_view_in_reach(env, p) is not False
                    and _centroid_reach_ok(env, p) is not False):
                overflow.remove(p)
            else:
                p.set_pose(position=pp[0], quat=pp[1])
    # When native residents fill the reachable region, move them out and
    # retry the peel once before using siblings.
    if overflow and not skip_primary:
        if _relocate_native_clutter(env, surface, overflow):
            remaining = list(overflow)
            overflow = []
            while remaining:
                try:
                    _seat_set(env, surface, remaining, clearance=clearance,
                              margin=margin, rng=rng,
                              max_attempts=max_attempts)
                    break
                except PlacementSamplingError:
                    big = max(remaining,
                              key=lambda p: float(np.prod(_xy_extent(p))))
                    remaining.remove(big)
                    overflow.append(big)
            # Same view/reach check as above; failures go to siblings.
            overflow.extend(
                p for p in remaining
                if _in_view_in_reach(env, p) is False
                or _centroid_reach_ok(env, p) is False)
    if not overflow:
        return

    def _nm(prop):
        try:
            return mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_BODY,
                                     int(prop.body_id))
        except Exception:
            return None

    excl = {n for n in (_nm(x) for x in [surface] + list(props)) if n}
    cands = _surface_bodies_by_footprint(m, d, exclude=excl)
    # Reachable siblings first; the stable sort keeps widest-first within each group.
    try:
        br = getattr(env, "_reach_base_and_radius", lambda: None)()
    except Exception:
        br = None
    with suppress(Exception):
        if br is not None:
            bx, by, reach = br
            from robocommons.core import control as _rctl

            def _reachable(cn):
                b2 = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, cn)
                if b2 < 0:
                    return False
                ab = MeasuredProp(m, d, b2)._aabb()
                rect = ((float(ab[0][0]), float(ab[1][0])),
                        (float(ab[0][1]), float(ab[1][1])))
                return _rctl.reach_clamped_rect(
                    rect, (bx, by), reach) is not None

            cands = sorted(cands, key=lambda cn: 0 if _reachable(cn) else 1)
    for p in overflow:
        seated_on = None
        _fails = []  # (candidate, reason) — every decline keeps its reason
        # Snapshot so a declined sibling trial does not leave the prop there.
        try:
            _p = ([float(v) for v in p.body.get_position()],
                   [float(v) for v in p.body.get_quaternion()])
            _missing = object()
            placement = {
                name: (list(value) if isinstance(value, list) else value)
                for name in ("_support_surface", "_placed_xy", "_placed_z",
                             "_placed_quat", "_placement_flags",
                             "_measured_rest_quats")
                if (value := getattr(p, name, _missing)) is not _missing
            }
        except Exception:
            _p = None
            placement = {}

        def _restore_p():
            if _p is not None:
                with suppress(Exception):
                    p.set_pose(position=_p[0], quat=_p[1])
                    for name in ("_support_surface", "_placed_xy", "_placed_z",
                                 "_placed_quat", "_placement_flags",
                                 "_measured_rest_quats"):
                        if name in placement:
                            setattr(p, name, placement[name])
                        elif hasattr(p, name):
                            delattr(p, name)

        for cand_name in cands:
            bid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, cand_name)
            if bid < 0:
                continue
            cand = MeasuredProp(m, d, bid,
                                env=getattr(surface, "_env", None))
            # Three draws per candidate: with a pixel view check, one draw is
            # an occlusion lottery.
            _reason = None
            _hold = None  # last seat that held (is_on); the fallback
            for _try in range(3):
                try:
                    # Try 0 uses the pixel-verified visible spot; later tries sample.
                    _vs = (_visible_spot_on(env, cand, prop=p)
                           if _try == 0 else None)
                    if _vs is not None:
                        place_on(p, cand, position=_vs, settle=False)
                    else:
                        _seat_set(env, cand, [p], clearance=clearance,
                                  margin=margin, rng=rng,
                                  max_attempts=max_attempts)
                except Exception as _ce:
                    _reason = f"{type(_ce).__name__}: {str(_ce)[:90]}"
                    _restore_p()
                    break  # sampling error will not change with retries
                # A compound assembly's region can have no support under the
                # sampled XY, so check the prop still holds after settling.
                with suppress(Exception):
                    from robocommons.core import control
                    control.settle_raw(m, d)
                from robocommons.core.placement_ops import is_on
                if not is_on(p, cand):
                    _reason = "seated but is_on=False"
                    _restore_p()
                    continue
                # The try-0 seat bypasses _seat_set's contact gate; check it here.
                if t0_contact_offenders([p], allowed_bodies=(cand,)):
                    _reason = "held but penetrating a sibling body"
                    _restore_p()
                    continue
                # Reach is binding (an unreachable seat fails later anyway);
                # view stays a preference.
                if br is not None:
                    _px, _py = (float(v)
                                for v in p.body.get_position()[:2])
                    import math as _math
                    if _math.hypot(_px - br[0], _py - br[1]) > float(br[2]):
                        _reason = "held but beyond measured reach"
                        _restore_p()
                        continue
                # Centroid IK is binding too; None (unmeasurable) is not.
                if _centroid_reach_ok(env, p) is False:
                    _reason = "held but centroid-IK refused"
                    _restore_p()
                    continue
                # View is a preference: retry for a visible seat, else keep
                # the last seat that held. Under skip_primary the primary seat
                # already held, so an out-of-view sibling seat is declined.
                if _in_view_in_reach(env, p) is False:
                    if _try < 2:
                        _reason = "held but out of rig view — retrying"
                        if not skip_primary:
                            try:
                                _hold = ([float(v) for v in
                                          p.body.get_position()],
                                         [float(v) for v in
                                          p.body.get_quaternion()])
                            except Exception:
                                _hold = None
                        continue
                    if skip_primary:
                        _reason = "sibling seat also out of view/reach"
                        _restore_p()
                        continue
                seated_on = cand_name
                break
            if seated_on is None and _hold is not None:
                # no visible seat in the tries — re-assume the holding one
                with suppress(Exception):
                    p.set_pose(position=_hold[0], quat=_hold[1])
                    seated_on = cand_name
            if seated_on is not None:
                break
            _fails.append((cand_name, _reason or "no clear draw"))
        if seated_on is None:
            _restore_p()
            # Give the refusal measured numbers and a remedy, not just a decline.
            try:
                (gx, _gx), (gy, _gy) = \
                    env._resolve_placement_region(surface)
                _rext = f"{_gx - gx:.3f}x{_gy - gy:.3f} m"
            except Exception:
                _rext = "unresolved"
            _rsum = sum(float(getattr(q, "footprint_radius", 0.0) or 0.0)
                        for q in props)
            _summary = (f"{_nm(p) or 'prop'} declined by ALL {len(_fails)} "
                        f"sibling candidates; first 6: "
                        + "; ".join(f"{c}: {r}" for c, r in _fails[:6])
                        + f" | measured: bound region {_rext}, summed "
                        f"footprint radii of the set {_rsum:.3f} m, refused "
                        f"prop Ø{2 * float(getattr(p, 'footprint_radius', 0.0) or 0.0):.3f} m"
                        f"; remedy: bind a wider reachable surface, reduce "
                        f"the prop set, or retry attach from "
                        f"env._robocommons_base_candidates")
            import sys as _sys
            print(f"[scatter_overflow] {_summary}",
                  file=_sys.stderr, flush=True)
            # Carry the per-candidate reasons on the raised error, not only stderr.
            with suppress(Exception):
                err.args = ((f"{err.args[0]} | scatter_overflow: {_summary}"
                             if err.args else f"scatter_overflow: {_summary}"),
                            *err.args[1:])
            raise err  # nothing in the scene holds it
        with suppress(Exception):
            from robocommons.core.session.telemetry import emit_raw
            emit_raw(f"[scatter_overflow] {_nm(p) or 'prop'} -> {seated_on} "
                     f"(bound surface full; measured sibling, widest-first)")
        # Record the surface change on the env, not only in telemetry.
        with suppress(Exception):
            if not hasattr(env, "_robocommons_overflow_relocations"):
                env._robocommons_overflow_relocations = []
            env._robocommons_overflow_relocations.append({
                "prop": _nm(p) or "prop",
                "from": _nm(surface) or "surface",
                "to": seated_on,
                "reason": "bound surface full",
            })


def _relocate_native_clutter(env, surface, props) -> int:
    """Move native residents out of the reach disk so task props can use it.

    Each resident moves to a row just beyond the reach disk, on the far side of
    the same surface. Task props (aliases), ``props`` and welded bodies never
    move; with no alias map nothing moves. Returns the number moved.

    Moves every resident in the disk; pack a minimal blocking set if
    that proves too disruptive."""
    import math

    import mujoco

    from robocommons.core.measured_prop import MeasuredProp
    try:
        br = getattr(env, "_reach_base_and_radius", lambda: None)()
    except Exception:
        br = None
    m = getattr(surface, "model", None)
    d = getattr(surface, "data", None)
    if br is None or m is None or d is None:
        return 0
    bx, by = float(br[0]), float(br[1])
    # Seats are drawn inside the sampler's reach disk, so only residents within
    # that disk (plus their own radius) can block a draw.
    reach = reach_disk_radius(float(br[2]), max(
        (float(getattr(p, "footprint_radius", 0.0) or 0.0) for p in props),
        default=0.0))
    als = getattr(env, "_alias_bodies", None)
    if not als:
        for _o in (env, getattr(env, "_env", None)):
            als = getattr(getattr(_o, "object_manager", None),
                          "_aliases", None)
            if als:
                break
    if not als:
        return 0
    keep = {int(p.body_id) for p in props}
    for _b in set(als.values()):
        bid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, str(_b))
        if bid >= 0:
            keep.add(int(bid))
    sx, sy = (float(v) for v in d.xpos[int(surface.body_id)][:2])
    _n = math.hypot(sx - bx, sy - by) or 1.0
    ux, uy = (sx - bx) / _n, (sy - by) / _n     # away-from-base direction
    px_, py_ = -uy, ux                          # row axis, perpendicular
    moved, cursor, side = 0, 0.0, 1
    for b, (cx, cy, r) in _occupied_circles(props[0], surface,
                                            with_body=True):
        if b in keep:
            continue
        if math.hypot(cx - bx, cy - by) > reach + r:
            continue  # already clear of the disk
        res = MeasuredProp(m, d, int(b), env=getattr(surface, "_env", None))
        if getattr(res, "is_welded", False):
            continue
        _t = (bx + ux * (reach + r + 0.05) + px_ * side * cursor,
              by + uy * (reach + r + 0.05) + py_ * side * cursor)
        try:
            place_on(res, surface, position=_t, settle=False)
        except Exception:
            continue
        nx, ny = (float(v) for v in res.body.get_position()[:2])
        if math.hypot(nx - bx, ny - by) <= reach:
            continue  # clamped back into reach; leave it
        moved += 1
        if side < 0:
            cursor += 2.0 * r + 0.05
        side = -side
    if moved:
        with suppress(Exception):
            from robocommons.core import control
            control.settle_raw(m, d)
        import sys as _sys
        print(f"[scatter_relocate] moved {moved} native resident(s) beyond "
              f"the reach disk on {type(surface).__name__} — policy: "
              f"clutter yields the reachable workspace to task props",
              file=_sys.stderr, flush=True)
    return moved


# ── Measuring a prop's extent ────────────────────────────────────────────────


def _xy_extent(p) -> tuple:
    """Measured world-XY extent of a prop (AABB; footprint-circle fallback)."""
    from robocommons.core.placement_sampling import _prop_world_aabb
    ex = ey = 2.0 * float(getattr(p, "footprint_radius", 0.0) or 0.0)
    with suppress(Exception):
        bb = _prop_world_aabb(p)
        if bb is not None:
            dd = np.asarray(bb[1], float) - np.asarray(bb[0], float)
            if np.all(np.isfinite(dd[:2])) and dd[0] > 0 and dd[1] > 0:
                ex, ey = float(dd[0]), float(dd[1])
    return ex, ey
