"""``place_on`` and the affordance-orientation helpers.

The verbs are free functions that take the prop, surface and env as
duck-typed arguments, so a framework uses them by supplying these
attributes. Seat offset, settling and rest orientation stay on the prop and
are called through it.

  Prop:    ``body.get_position()`` / ``body.get_quaternion()``, ``set_pose(position=, quat=)``,
           ``footprint_radius``, ``footprint_radius_z``, ``_seat_offset_z()``,
           ``settle_until_static()``, ``_record_rest_orientation()``,
           ``_env`` (optional); ``place_on`` writes the placement record (``record_placement``)
  Surface: ``body.get_position()``, ``get_affordance(name)`` (optional), ``surface_z``
  Env:     ``_resolve_placement_region`` / ``_resolve_free_placement_region`` (optional)

Sections, in order:

- Placing a prop on a surface: ``place_on``.
- Seat height and rim checks: helpers ``place_on`` uses to lift a seated
  prop out of penetration and to judge whether a rim holds it.
- Clamping a default seat into the compiled seat rect.
- Turning an affordance toward the robot base: ``orient_affordance_to_base``
  and its check ``affordance_faces_base``.
- Setting a quaternion in place: ``set_quaternion_in_place``.
"""
from __future__ import annotations

from contextlib import suppress

import numpy as np
from pyquaternion import Quaternion

from robocommons.core.cavity import interior_cavity_of
from robocommons.core.errors import PlacementSamplingError, PrimitiveResolutionError
from robocommons.core.placement import clamp_xy_into_region
from robocommons.core.snapshot_integrity import RESTING_TOL


# _phys_log is an env-gated trace print; it never affects poses.
from robocommons.core.placement_ops._shared import (  # noqa: F401
    _PHYSICS_TRACE,
    _WORLD_DIRECTIONS,
    _context_of,
    _free_default_xy,
    _occupied_circles,
    _occupied_seed,
    _phys_log,
    _prop_band,
    _raw_handles_of,
    _robot_circles,
    record_placement,
)


# ── Placing a prop on a surface ──────────────────────────────────────────────


def place_on(prop, surface, *, position=None, gap: str = "safe",
             settle: bool = True, quat=None) -> None:
    """Place ``prop`` on ``surface`` (a table, fixture or another prop) and settle it.

    ``position`` gives the XY; z always comes from the surface. An explicit XY
    is clamped into the surface's measured free region. With
    ``position=None`` the prop goes to a visible, reachable spot on the
    surface (else its center), moved to a free spot if a sibling occupies it.
    ``quat`` seats the prop in that orientation (e.g. a measured stable
    orientation); None uses the yaw the placement sampler fitted, then the
    prop's ``spawn_quat`` (its model-declared pose), then identity.

    The top plane is ``surface.get_affordance("top_surface")`` when present,
    else ``surface.surface_z``, refined by downward rays (a recess floor, a
    raised rim). If neither ``position`` nor ``quat`` is given and the prop
    already rests on the surface, it stays put; with only ``quat``, a prop
    already resting there in reach keeps its XY. With ``settle=True``, a
    default seat the arm cannot reach is re-placed once at another free spot.

    Raises ``PlacementSamplingError`` when no supported seat exists, and
    ``PrimitiveResolutionError`` when the plane lies inside the surface's
    cavity and the rim cannot hold the prop (use ``place_inside``)."""
    region_env = getattr(prop, "_env", None)
    selected = None
    if (hasattr(region_env, "_selected_region_for")
            and region_env._selected_region_for(surface) is not None):
        selected = region_env.workspace_bounds_for(surface)
    _r_fp = float(getattr(prop, "footprint_radius", 0.0) or 0.0)
    _he_in = getattr(prop, "half_extents_xy", None) if quat is None else None
    _inset_xy = (
        (float(_he_in[0]), float(_he_in[1]))
        if isinstance(_he_in, (list, tuple)) and len(_he_in) >= 2
        else (_r_fp, _r_fp)
    )
    current_in_selection = True
    if selected is not None:
        current_in_selection = all(
            lo + ins <= value <= hi - ins
            for value, (lo, hi), ins in zip(
                prop.body.get_position()[:2], selected, _inset_xy))
    # Idempotent 'on': re-asserting a relation that already holds is a no-op, so
    # the goal stage cannot wreck a valid initial seat. An explicit position or
    # quat always moves.
    if position is None and quat is None and current_in_selection:
        with suppress(Exception):
            # use-site import: predicates imports place_on from the package,
            # so a module-top import here would be circular
            from robocommons.core.placement_ops.predicates import is_on
            if is_on(prop, surface):
                return
    # Prefer the "top_surface" affordance (XML site, or the measured plane on
    # MeasuredProps) over the calibrated surface_z.
    top_site = (
        surface.get_affordance("top_surface")
        if hasattr(surface, "get_affordance")
        else None
    )
    if position is not None:
        xy = np.asarray(position)[:2]
    else:
        # Preserve-if-reachable: the goal layout re-runs the initial one, so keep
        # the current XY when it is over this surface's footprint and in reach;
        # a fresh default could move the prop to the reach edge.
        _vs_env = getattr(prop, "_env", None)
        xy = None
        if _vs_env is not None:
            with suppress(Exception):
                from robocommons.core.placement_ops.scatter import _in_view_in_reach
                _cur = np.asarray(prop.body.get_position(), float)[:2]
                _sc = np.asarray(surface.body.get_position(), float)[:2]
                _fr = getattr(surface, "footprint_radius", None)
                if _fr is None:
                    _sab = getattr(surface, "_aabb", None)
                    _sab = _sab() if callable(_sab) else None
                    _fr = (max(float(_sab[1][0] - _sab[0][0]),
                               float(_sab[1][1] - _sab[0][1])) / 2.0
                           if _sab is not None else None)
                _over = (_fr is not None
                         and abs(float(_cur[0]) - float(_sc[0])) <= float(_fr)
                         and abs(float(_cur[1]) - float(_sc[1])) <= float(_fr))
                # Room-scale fixtures have an unreliable surface_z, so being over
                # the footprint counts as on; smaller stack bases use is_on, which
                # rejects a prop merely beside them.
                # 1.0 m separates the two; widen if a >1 m movable
                # prop ever becomes a stack base.
                _already = False
                if _over and _fr is not None:
                    if float(_fr) > 1.0:
                        _already = True
                    else:
                        from robocommons.core.placement_ops.predicates import is_on
                        _already = bool(is_on(prop, surface))
                if _already and current_in_selection and _in_view_in_reach(
                        _vs_env, prop, view=False) is True:
                    if quat is not None:
                        # Change orientation in place.  This is how an initial
                        # scatter keeps its seeded XY when place_flat follows.
                        xy = _cur
                    else:
                        # Already reachably seated here; do not re-seat at a
                        # stale declared plane.
                        return
        if xy is None:
            # Anchor at the affordance's XY when it has one: a compound
            # fixture's body center can sit off its placeable plateau.
            center = (np.asarray(top_site, float)[:2]
                      if top_site is not None and len(top_site) >= 3
                      else np.asarray(surface.body.get_position())[:2])
            # A room-scale surface's center can be far from base and camera, so
            # prefer the visible, reachable spot. Only reached on a first placement.
            if _vs_env is not None:
                with suppress(Exception):
                    from robocommons.core.placement_ops.scatter import (
                        _visible_spot_on)
                    _vs = _visible_spot_on(_vs_env, surface, prop=prop)
                    if _vs is not None:
                        center = np.asarray(_vs, float)
            # Honor a compiled seat_rect (initial stage only; live reach wins).
            center = _binding_seat_clamp(_vs_env, surface, center)
            xy = _free_default_xy(prop, surface, center)

    if top_site is not None:
        surface_top_z = float(top_site[2])
        z_src = "top_surface"
    else:
        surface_top_z = float(surface.surface_z)
        z_src = "surface_z"
    # Native shelves can sit above the default two-meter ray origin.
    _support_probe_z = max(2.0, surface_top_z + 0.02)

    # Rimmed supports: the AABB top is the rim, and seating there drops the
    # prop. Refine with a downward ray at the target XY, accepted only within
    # the support's own z-band; fails open to the AABB top.
    _m, _d, _pb = _raw_handles_of(prop)
    # A top_surface site is authoritative; the ray refines only site-less
    # supports (past a counter edge a ray can hit the floor inside the band).
    if top_site is None and _m is not None and _d is not None and _pb >= 0:
        with suppress(Exception):
            from robocommons.core import control as _control
            _ray = _control.support_top_z(
                _m, _d, (float(xy[0]), float(xy[1])),
                exclude_body=int(_pb), z_start=_support_probe_z,
                collidable_only=True)
            _sab = getattr(surface, "_aabb", None)
            _sab = _sab() if callable(_sab) else None
            if (_ray is not None and _sab is not None
                    and float(_sab[0][2]) - 0.01 <= float(_ray)
                    <= surface_top_z + 0.01
                    and float(_ray) < surface_top_z - 0.005):
                surface_top_z = float(_ray)
                z_src = "ray_support"
    # With a site, the authored plane can be the rim (a plate's raised edge)
    # above the real floor. Ray down at the target XY and accept only hits on
    # the support's own subtree below the site.
    elif _m is not None and _d is not None and _pb >= 0:
        with suppress(Exception):
            from robocommons.core import control as _control
            _, _, _sb = _raw_handles_of(surface)
            _sg = (_control.body_geom_ids(_m, _sb) if _sb >= 0 else set())
            pg = _control.body_geom_ids(_m, int(_pb))
            _pab = _control.geoms_world_aabb(_m, _d, sorted(pg))

            def _cast(_cx, _cy):
                # mj_ray's bodyexclude skips one body, not the subtree, so re-cast
                # past a self-hit. collidable_only: a visual plate masks the recess.
                _h = _control.support_top_hit(
                    _m, _d, (float(_cx), float(_cy)), exclude_body=int(_pb),
                    z_start=_support_probe_z, collidable_only=True)
                if _h is not None and _h[1] in pg:
                    _h = _control.support_top_hit(
                        _m, _d, (float(_cx), float(_cy)),
                        exclude_body=int(_pb), z_start=float(_h[0]) - 1e-4,
                        collidable_only=True)
                return _h

            _hits = None
            if _sg and _pab is not None:
                _hx = (float(_pab[1][0]) - float(_pab[0][0])) / 2.0
                _hy = (float(_pab[1][1]) - float(_pab[0][1])) / 2.0
                _pz_ext = float(_pab[1][2]) - float(_pab[0][2])
                _pts = [(float(xy[0]) + dx, float(xy[1]) + dy)
                        for dx, dy in ((0.0, 0.0), (_hx, 0.0), (-_hx, 0.0),
                                       (0.0, _hy), (0.0, -_hy))]
                _hits = [_cast(_px, _py) for _px, _py in _pts]
                # A dish's convex hulls meet at its center, leaving a gap a ray
                # can fall through. For an off-subtree sample, adopt the highest
                # below-rim hit of its ±2 cm cross when at least 3 of 4 agree.
                for _i, ((_px, _py), _h) in enumerate(zip(_pts, _hits)):
                    if _h is not None and _h[1] in _sg:
                        continue
                    _n = [_cast(_px + dx, _py + dy)
                          for dx, dy in ((0.02, 0.0), (-0.02, 0.0),
                                         (0.0, 0.02), (0.0, -0.02))]
                    _good = [_g for _g in _n
                             if _g is not None and _g[1] in _sg
                             and float(_g[0]) < surface_top_z - 0.005]
                    if len(_good) >= 3:
                        _hits[_i] = max(_good, key=lambda g: float(g[0]))
            # Use the recess floor only if the prop fits it: every footprint ray
            # hits the support below the rim, and the recess is shallower than
            # the prop (deeper is place_inside). Seat on the highest floor point
            # so a curved well seats touching first.
            if _hits is not None and all(
                    _h is not None and _h[1] in _sg
                    and float(_h[0]) < surface_top_z - 0.005
                    for _h in _hits):
                _floor = max(float(_h[0]) for _h in _hits)
                if surface_top_z - _floor <= _pz_ext:
                    surface_top_z = _floor
                    z_src = "interior_floor"

    # Keep the whole footprint on the flat surface: an explicit XY over a wall
    # or rim would be ejected on settle. Clamp it into the measured free region,
    # inset by footprint_radius. A selected workspace constrains every XY.
    if position is not None or selected is not None:
        env = getattr(prop, "_env", None)
        region = None
        # Prefer the workspace∩free region when the env exposes it.
        if env is not None and hasattr(env, "_resolve_placement_region"):
            try:
                region = env._resolve_placement_region(
                    surface, surface_z=surface_top_z
                )
            except PlacementSamplingError:
                raise
            except Exception:
                region = None
        elif env is not None and hasattr(env, "_resolve_free_placement_region"):
            try:
                region = env._resolve_free_placement_region(
                    surface, surface_z=surface_top_z
                )
            except Exception:
                region = None
        # Clamp into the measured rect that moves the request least, not always
        # the primary, so a seat sampled in another rect does not snap back.
        if (region is not None
                and hasattr(env, "_resolve_placement_regions")
                and clamp_xy_into_region(xy, region, _inset_xy)
                != (float(xy[0]), float(xy[1]))):
            # ...and only when the primary clamp would move the request.
            with suppress(Exception):
                rects = list(env._resolve_placement_regions(
                    surface, surface_z=surface_top_z) or [])
                _rx9, _ry9 = _inset_xy

                def _disp9(rr):
                    # A rect too small for the footprint returns the input
                    # unchanged (displacement 0); rank it last instead.
                    (a, b), (_c9, d) = rr
                    if b - a < 2 * _rx9 or d - _c9 < 2 * _ry9:
                        return float("inf")
                    cx, cy = clamp_xy_into_region(xy, rr, _inset_xy)
                    return ((cx - float(xy[0])) ** 2
                            + (cy - float(xy[1])) ** 2)
                rects = [rr for rr in rects
                           if _disp9(rr) != float("inf")]
                if rects:
                    region = min(rects, key=_disp9)
        if region is not None:
            r = _r_fp
            _rx_c, _ry_c = _inset_xy
            if selected is not None and (
                    region[0][1] - region[0][0] < 2 * _rx_c
                    or region[1][1] - region[1][0] < 2 * _ry_c):
                raise PlacementSamplingError(
                    f"Prop footprint half-extents ({_rx_c:.3f}, {_ry_c:.3f}) m "
                    f"do not fit selected support region {region!r}; "
                    f"the prop was not moved")
            clamped_x, clamped_y = clamp_xy_into_region(xy, region, _inset_xy)
            if (clamped_x, clamped_y) != (float(xy[0]), float(xy[1])):
                # The reach clamp uses the disk's bounding square, so a clamped
                # corner can be out of reach: walk a point we displaced toward
                # the base to the disk edge. An in-region XY is never moved.
                _brfn = getattr(env, "_reach_base_and_radius", None)
                _br = _brfn() if callable(_brfn) else None
                if _br is not None:
                    _bx, _by, _rr = _br
                    _rmax = 0.9 * float(_rr)   # same margin as the rect clamp
                    # Not _d: that is the MjData used by the detent below.
                    _dist = float(np.hypot(clamped_x - _bx, clamped_y - _by))
                    # nearest-to-base point of the (convex) inset region; it is
                    # in the disk iff any part of the region is reachable
                    _nx, _ny = clamp_xy_into_region(
                        (_bx, _by), region, _inset_xy)
                    _dn = float(np.hypot(_nx - _bx, _ny - _by))
                    if _dist > _rmax > 0.0 and _dn <= _rmax:
                        # walk clamped→nearest (segment stays in-region) to
                        # the exact disk crossing: |c + t(n−c) − b| = rmax
                        _dx, _dy = _nx - clamped_x, _ny - clamped_y
                        _cx, _cy = clamped_x - _bx, clamped_y - _by
                        _A = _dx * _dx + _dy * _dy
                        _B = 2.0 * (_cx * _dx + _cy * _dy)
                        _C = _cx * _cx + _cy * _cy - _rmax * _rmax
                        _disc = _B * _B - 4.0 * _A * _C
                        _t = 1.0
                        if _A > 0.0 and _disc >= 0.0:
                            _t = min(max(
                                (-_B - float(np.sqrt(_disc))) / (2.0 * _A),
                                0.0), 1.0)
                        _qx = clamped_x + _t * _dx
                        _qy = clamped_y + _t * _dy
                        _phys_log(
                            f"[physics][place_on][reach-pull] "
                            f"{type(prop).__name__} clamped XY "
                            f"[{clamped_x:+.3f},{clamped_y:+.3f}] is "
                            f"{_dist:.2f} m from the base (disk {_rmax:.2f}) "
                            f"→ pulled along the region to "
                            f"[{_qx:+.3f},{_qy:+.3f}]"
                        )
                        clamped_x, clamped_y = float(_qx), float(_qy)
                _phys_log(
                    f"[physics][place_on][clamp] {type(prop).__name__} on="
                    f"{type(surface).__name__} requested XY "
                    f"[{float(xy[0]):+.3f},{float(xy[1]):+.3f}] was off the flat "
                    f"placeable region → clamped into measured free region "
                    f"(inset r={r:.3f}) at [{clamped_x:+.3f},{clamped_y:+.3f}]"
                )
                # Record a clamped explicit position so validation names the
                # displaced prop (a re-packed row can fail its own ordering check).
                if position is not None:
                    from robocommons.core.placement_ops._shared import record_relocation
                    record_relocation(
                        prop, (float(xy[0]), float(xy[1])),
                        (clamped_x, clamped_y), "explicit_xy_clamped")
                xy = np.array([clamped_x, clamped_y])

    # Support-verified seat: the declared plane can be a collision phantom (a
    # visual plate wider than its colliders), and the drop can flip articulated
    # state. Collidable rays classify a point as SUP (support at the plane),
    # SHALLOW (support within the prop's height below) or VOID. Accept when the
    # center is SUP on a flat ±2 cm cross and the half-extent probes show no VOID
    # and at most one SHALLOW. Otherwise default-XY seats re-sample, then
    # grid-scan; failing that, adopt the measured support below, or raise.
    if _m is not None and _d is not None and _pb >= 0:
        try:
            from robocommons.core import control as _control
            _, _, sb = _raw_handles_of(surface)
            sg = _control.body_geom_ids(_m, sb) if sb >= 0 else set()
            # A multi-support rest has co-supports besides the named surface;
            # a ray hit on one counts as support.
            for _cs in (getattr(prop, "_support_surfaces", None) or ()):
                with suppress(Exception):
                    _, _, _csb = _raw_handles_of(_cs)
                    if _csb >= 0:
                        sg |= _control.body_geom_ids(_m, int(_csb))
            _pg = _control.body_geom_ids(_m, int(_pb))
            # prop height for the SHALLOW-vs-VOID split (tight read preferred)
            _prz = float(getattr(prop, "footprint_radius_z", 0.0) or 0.0)
            _pz_ext3 = 2.0 * _prz
            if _pz_ext3 <= 0.0:
                pab = _control.geoms_world_aabb(_m, _d, sorted(_pg))
                _pz_ext3 = (float(pab[1][2]) - float(pab[0][2])
                            if pab is not None else 0.1)
            # 0.02 m band = hull/solver margin scale (matches the
            # phantom-penetration thresholds below), not an asset constant
            _BAND = 0.02

            def _decisive_hit(_cx, _cy):
                """First hit below (x, y) that says something about support, or None.

                Skips the prop's own geoms and foreign bodies hovering above the
                plane (a parked gripper)."""
                z = _support_probe_z
                # Bounded by ray progress: each geom is crossed at most twice, so
                # 2 * ngeom casts always suffice (a fixed budget can run out under an arm).
                for _ in range(2 * int(_m.ngeom)):
                    _h = _control.support_top_hit(
                        _m, _d, (float(_cx), float(_cy)),
                        exclude_body=int(_pb), z_start=z,
                        collidable_only=True)
                    if _h is None:
                        return None
                    _hz, _hg = float(_h[0]), int(_h[1])
                    if _hg in _pg or (_hg not in sg
                                       and _hz > float(surface_top_z) + _BAND):
                        z = _hz - 1e-4  # own geom / hovering foreign body
                        continue
                    return _hz, _hg
                return None

            def _probe(_cx, _cy):
                """SUP / SHALLOW / VOID at (x,y) vs the resolved plane."""
                _h = _decisive_hit(_cx, _cy)
                if _h is None:
                    return "VOID"
                _hz, _hg = _h
                if _hg not in sg:
                    return "VOID"
                if _hz >= float(surface_top_z) - _BAND:
                    return "SUP"
                if _hz >= float(surface_top_z) - _pz_ext3:
                    return "SHALLOW"
                return "VOID"

            def _seat_ok(_cx, _cy):
                c = _probe(_cx, _cy)
                # flatness micro-cross at the center (knife-edge rejection)
                _flat = sum(1 for dx, dy in ((0.02, 0.0), (-0.02, 0.0),
                                             (0.0, 0.02), (0.0, -0.02))
                            if _probe(_cx + dx, _cy + dy) == "SUP")
                if c != "SUP":
                    # A dish's hulls meet at its center, so the center ray can
                    # fall through. VOID with SUP on all four sides of the
                    # ±2 cm cross cannot drop the prop.
                    if not (c == "VOID" and _flat == 4):
                        return False
                elif _flat < 3:
                    return False
                # Stability probes at half extents (tight read preferred; the
                # rbound AABB over-claims mesh props ~2x)
                _he = getattr(prop, "half_extents_xy", None)
                if _he is not None and len(_he) >= 2:
                    _hx, _hy = float(_he[0]) / 2.0, float(_he[1]) / 2.0
                else:
                    _r = float(getattr(prop, "footprint_radius", 0.0) or 0.0)
                    if _r <= 0.0:
                        return True
                    _hx = _hy = _r / 2.0
                _shallow = 0
                for dx, dy in ((_hx, 0.0), (-_hx, 0.0),
                               (0.0, _hy), (0.0, -_hy)):
                    _cls = _probe(_cx + dx, _cy + dy)
                    if _cls == "VOID":
                        return False
                    if _cls == "SHALLOW":
                        _shallow += 1
                return _shallow <= 1

            if sg and not _seat_ok(float(xy[0]), float(xy[1])):
                _env3 = getattr(prop, "_env", None)
                _r3 = float(getattr(prop, "footprint_radius", 0.0) or 0.0)
                _newxy = None
                if position is None:  # default-XY seats may move; patterns may not
                    occ = (list(_occupied_circles(prop, surface))
                             + _robot_circles(_env3, surface,
                                              z_extent=_prop_band([prop])))
                    _blocked = [(float(xy[0]), float(xy[1]), _r3)]

                    def _clear3(_cx, _cy):
                        return all((_cx - ox) ** 2 + (_cy - oy) ** 2
                                   >= (_r3 + orr + 0.01) ** 2
                                   for ox, oy, orr in occ)

                    if (_env3 is not None
                            and hasattr(_env3, "sample_placement_poses")):
                        for _ in range(10):
                            try:
                                _pose = _env3.sample_placement_poses(
                                    surface, [prop],
                                    occupied=(occ + _blocked) or None,
                                    rng=getattr(_env3, "np_random", None))[0]
                            except Exception:
                                break
                            if _seat_ok(float(_pose[0]), float(_pose[1])):
                                _newxy = np.array([float(_pose[0]),
                                                   float(_pose[1])])
                                break
                            _blocked.append(
                                (float(_pose[0]), float(_pose[1]), _r3))
                    if _newxy is None:
                        # Center-out grid scan: random draws rarely find a narrow
                        # real strip inside a mostly phantom region.
                        reg = None
                        if (_env3 is not None
                                and hasattr(_env3, "_resolve_placement_region")):
                            try:
                                reg = _env3._resolve_placement_region(
                                    surface, surface_z=surface_top_z)
                            except Exception:
                                reg = None
                        if reg is None:
                            ab = getattr(surface, "_aabb", None)
                            ab = ab() if callable(ab) else None
                            if ab is not None:
                                reg = ((float(ab[0][0]), float(ab[1][0])),
                                         (float(ab[0][1]), float(ab[1][1])))
                        if reg is not None:
                            (_gx0, _gx1), (_gy0, _gy1) = reg
                            # Band-scale inset only: _seat_ok checks support, and a
                            # footprint inset can exclude the only real strip.
                            _gx0, _gx1 = _gx0 + _BAND, _gx1 - _BAND
                            _gy0, _gy1 = _gy0 + _BAND, _gy1 - _BAND
                            if _gx1 > _gx0 and _gy1 > _gy0:
                                _cxs = [_gx0 + (_gx1 - _gx0) * k / 6.0
                                        for k in range(7)]
                                _cys = [_gy0 + (_gy1 - _gy0) * k / 6.0
                                        for k in range(7)]
                                _cc = ((_gx0 + _gx1) / 2.0, (_gy0 + _gy1) / 2.0)
                                _cells = sorted(
                                    ((gx, gy) for gx in _cxs for gy in _cys),
                                    key=lambda p: ((p[0] - _cc[0]) ** 2
                                                   + (p[1] - _cc[1]) ** 2))
                                for _gx, _gy in _cells:
                                    if _clear3(_gx, _gy) and _seat_ok(_gx, _gy):
                                        _newxy = np.array([_gx, _gy])
                                        break
                if _newxy is not None:
                    _phys_log(
                        f"[physics][place_on][support-verify] "
                        f"{type(prop).__name__} on={type(surface).__name__} XY "
                        f"[{float(xy[0]):+.3f},{float(xy[1]):+.3f}] has no "
                        f"stable collidable support at plane "
                        f"z={float(surface_top_z):.3f} (phantom surface/edge) → "
                        f"re-seated at supported XY "
                        f"[{float(_newxy[0]):+.3f},{float(_newxy[1]):+.3f}]")
                    xy = _newxy
                else:
                    # No supported XY (or the caller owns it): adopt the measured
                    # support below the target as the plane. _decisive_hit casts
                    # through hovering foreign bodies.
                    h = _decisive_hit(float(xy[0]), float(xy[1]))
                    if (h is not None and h[1] in sg
                            and float(h[0]) < float(surface_top_z) - _BAND):
                        _phys_log(
                            f"[physics][place_on][support-verify] "
                            f"{type(prop).__name__} on={type(surface).__name__} "
                            f"declared plane z={float(surface_top_z):.3f} has no "
                            f"stable collidable backing at/around the target — "
                            f"adopting MEASURED support z={float(h[0]):.3f} at "
                            f"XY [{float(xy[0]):+.3f},{float(xy[1]):+.3f}]")
                        surface_top_z = float(h[0])
                        z_src = "measured_support"
                    else:
                        # Flag the unsupported seat so validation feedback names it.
                        # use-site import: predicates imports place_on from the package.
                        from robocommons.core.placement_ops.predicates import (
                            _mark_placement_flag)
                        _mark_placement_flag(prop, "unsupported_seat")
                        # is_on can misread a compound surface, so a goal-stage
                        # re-assert could move a resting prop into the void. A
                        # prop at rest and touching this support stays put; a
                        # first placement without support raises instead.
                        skip = False
                        try:
                            from robocommons.core.stability import (
                                QVEL_REST_TOL, contact_between)
                            dof = _control._free_dofadr(_m, int(_pb))
                            if dof is not None and float(np.linalg.norm(
                                    np.asarray(_d.qvel[dof:dof + 6],
                                               float))) <= QVEL_REST_TOL:
                                import mujoco
                                mujoco.mj_forward(_m, _d)
                                skip = contact_between(_d, _pg, sg)
                        except Exception:
                            skip = False
                        if skip:
                            _phys_log(
                                f"[physics][place_on][support-verify] "
                                f"{type(prop).__name__} on="
                                f"{type(surface).__name__} requested XY "
                                f"[{float(xy[0]):+.3f},{float(xy[1]):+.3f}] "
                                f"unsupported at plane "
                                f"z={float(surface_top_z):.3f}, but the prop "
                                f"is already settled in contact with this "
                                f"support — SKIPPING the move (flagged "
                                f"unsupported_seat)")
                            return
                        raise PlacementSamplingError(
                            f"Unsupported seat: prop body={int(_pb)} on support "
                            f"body={int(sb)} at world XY=({float(xy[0]):.3f}, "
                            f"{float(xy[1]):.3f}), plane_z={float(surface_top_z):.3f}; "
                            f"measured support hit={h!r}. No supported seat found. "
                            "Use the native support geometry/placement API or another "
                            "measured region on this fixture; the prop was not moved")
        except PlacementSamplingError:
            raise
        except Exception as _sv_exc:
            # Fail open but log it; this block guards against the phantom-plane drop.
            _phys_log(
                f"[physics][place_on][support-verify] skipped "
                f"({type(_sv_exc).__name__}: {_sv_exc})")

    # Set orientation first so every measurement below (swallow test, rim
    # bearing, seat offset) uses the seated orientation. Priority: explicit quat
    # > sampler fit-yaw (a prop rotated to fit must stay rotated) > spawn quat
    # > identity. The seat never depends on how the prop was lying before.
    seat_quat = (np.asarray(quat, float) if quat is not None
                 else np.asarray(getattr(prop, "_fit_yaw_quat", None)
                                 or getattr(prop, "spawn_quat", None)
                                 or Quaternion().elements, float))
    prop.set_pose(position=np.asarray(prop.body.get_position(), float),
                  quat=seat_quat)

    # "On" is not "in": a container may declare its cavity floor as top_surface
    # (a saucepan), which would seat the prop inside the pot. A prop whose
    # seat (after the lift) is entirely below the cavity rim goes on the rim if
    # the rim bears it, else this raises and names place_inside. A prop poking
    # above the rim (a potato in a shallow pan) is left alone. The AABB check
    # runs first so flat tops skip the cavity measurement.
    _ph = 2.0 * float(getattr(prop, "footprint_radius_z", 0.0) or 0.0)
    sab = None
    if _ph > 0.0:
        _, _, _sb4 = _raw_handles_of(surface)
        if _m is not None and _d is not None and _sb4 >= 0:
            from robocommons.core.control import body_world_aabb as _bwa
            sab = _bwa(_m, _d, int(_sb4))
    _cav = (interior_cavity_of(surface)   # raises on a crashed read, by contract
            if (sab is not None
                and surface_top_z + _ph <= float(sab[1][2])) else None)
    if _cav is not None:
        _ccen = np.asarray(_cav["center"], float)
        _chalf = np.asarray(_cav["half_extents"], float)
        _rim_z = float(_ccen[2] + _chalf[2])
        _over_mouth = (abs(float(xy[0]) - float(_ccen[0])) <= float(_chalf[0])
                       and abs(float(xy[1]) - float(_ccen[1]))
                       <= float(_chalf[1]))
        # Measured at the post-lift seat; see _seat_top_z.
        _seat_top = _seat_top_z(prop, surface, xy, surface_top_z) if _over_mouth \
            else None
        if _seat_top is not None and _seat_top <= _rim_z:
            # The rim must actually bear the prop (see _rim_bears_prop).
            if _rim_bears_prop(prop, surface, xy, _rim_z):
                _phys_log(
                    f"[physics][place_on][on-not-in] {type(prop).__name__} on="
                    f"{type(surface).__name__} plane z={surface_top_z:.4f} is "
                    f"{_rim_z - surface_top_z:.4f} m below the measured cavity "
                    f"rim z={_rim_z:.4f}; seated there the prop tops out at "
                    f"{_seat_top:.4f} — laid on the rim it CONTACTS "
                    f"{type(surface).__name__}, so it seats on the RIM "
                    f"instead of inside")
                surface_top_z = _rim_z
                z_src = "cavity_rim"
            else:
                raise PrimitiveResolutionError(
                    f"place_on({type(prop).__name__}, "
                    f"{type(surface).__name__}): the resolved top plane "
                    f"z={surface_top_z:.4f} lies inside "
                    f"{type(surface).__name__}'s own measured cavity (floor "
                    f"{_ccen[2] - _chalf[2]:.4f}, rim {_rim_z:.4f}), and the "
                    f"prop tops out at {_seat_top:.4f} seated there — ENTIRELY "
                    f"below the rim, which is 'in', not 'on'. Laid ON the rim it "
                    f"touches nothing (measured: zero contacts with "
                    f"{type(surface).__name__}) — its seat patch hangs over "
                    f"the mouth (half extents "
                    f"[{_chalf[0]:.4f},{_chalf[1]:.4f}]), so the rim cannot "
                    f"hold it either. Use place_inside for containment, or "
                    f"place_on a surface with a top face this prop clears.")

    seat_off = prop._seat_offset_z()
    target_z = surface_top_z + seat_off
    target_pos = np.array([xy[0], xy[1], target_z])
    target_pos = _lift_out_of_penetration(prop, surface, target_pos, seat_quat)
    record_placement(prop, surface)
    # Articulated detent (shared with set_state): a commanded joint state must
    # hold by itself through settles.
    if _m is not None and _d is not None and _pb >= 0:
        try:
            from robocommons.core.control import install_state_detent
            _det = install_state_detent(_m, _d, int(_pb))
            if _det:
                _phys_log(
                    f"[physics][place_on][detent] {type(prop).__name__} "
                    f"frictionloss raised to hold state under gravity: {_det}")
        except Exception as _dt_exc:
            _phys_log(
                f"[physics][place_on][detent] skipped "
                f"({type(_dt_exc).__name__}: {_dt_exc})")
    steps = prop.settle_until_static() if settle else 0
    if settle:
        from robocommons.core.placement_ops.predicates import _reseat_if_fallen
        steps += _reseat_if_fallen(prop)
    prop._record_rest_orientation()
    final = prop.body.get_position()
    _phys_log(
        f"[physics][place_on] {type(prop).__name__} on={type(surface).__name__} "
        f"z_src={z_src} surface_top_z={surface_top_z:.4f} seat_off={seat_off:.4f} fpr_z={prop.footprint_radius_z:.4f} "
        f"target=[{target_pos[0]:+.3f},{target_pos[1]:+.3f},{target_pos[2]:+.3f}] "
        f"final=[{final[0]:+.3f},{final[1]:+.3f},{final[2]:+.3f}] "
        f"dz={final[2]-target_pos[2]:+.4f} settle_steps={steps}"
    )
    # Verify physical placement and native centroid reach, not a sampled grasp.
    if settle:
        # Free-form code calls place_on directly, skipping scatter_on's checks,
        # so verify the settled seat here with the same centroid-IK ruler. A
        # default seat gets one re-draw at gripper clearance (the recursive call
        # passes a position, so at most two seats); an explicit XY never moves.
        _env = getattr(prop, "_env", None)
        if _env is not None:
            try:
                from robocommons.core.placement_ops.scatter import (
                    _centroid_reach_ok, _visible_spot_on)
                _bad = _centroid_reach_ok(_env, prop) is False
                if _bad and position is None:
                    from robocommons.core.control import gripper_envelope_radius
                    _clr = 0.0
                    try:
                        if getattr(_env, "_robot_base_cache", None) is None:
                            _env._reach_base_and_radius()
                        _rb = getattr(_env, "_robot_base_cache", None)
                        if _rb is not None:
                            _clr = float(gripper_envelope_radius(
                                _env.model, _env.data, int(_rb)))
                    except Exception:
                        _clr = 0.0
                    _c = _visible_spot_on(_env, surface, prop=prop)
                    _c = (np.asarray(_c, float) if _c is not None
                           else np.asarray(
                               prop.body.get_position(), float)[:2])
                    _xy = _free_default_xy(prop, surface, _c,
                                            clearance=_clr)
                    # No record_relocation: a default seat has no authored XY,
                    # so logging one would fail validation's relocation check.
                    place_on(prop, surface,
                             position=(float(_xy[0]), float(_xy[1])),
                             gap=gap, settle=True, quat=quat)
                    return
                if _bad:
                    import sys as _sys_f
                    print(
                        f"[place_on][feasibility] {type(prop).__name__} "
                        f"seat at [{float(final[0]):+.3f},"
                        f"{float(final[1]):+.3f}] failed centroid position IK; "
                        f"candidate preserved for validation feedback",
                        file=_sys_f.stderr, flush=True)
            except Exception as _fv_exc:
                _phys_log(f"[physics][place_on][feasibility] verify "
                          f"skipped ({type(_fv_exc).__name__}: {_fv_exc})")


# ── Seat height and rim checks ───────────────────────────────────────────────


def _seat_top_z(prop, surface, xy, plane_z):
    """World-AABB top z of ``prop`` at the seat ``place_on`` makes on ``plane_z``, or None.

    Includes the penetration lift, which on a rimmed support can raise the seat
    a lot, so the "on is not in" guard judges the real pose. The prop's pose is
    restored.
    """
    m, d, pb = _raw_handles_of(prop)
    if m is None or d is None or pb < 0:
        return None
    from robocommons.core.control import body_world_aabb as _bwa
    # np.array, not asarray: get_position may return a live view (see above).
    org = np.array(prop.body.get_position(), float)
    quat = np.array(prop.body.get_quaternion(), float)
    seat_z = float(plane_z) + float(prop._seat_offset_z())
    try:
        _lift_out_of_penetration(
            prop, surface,
            np.array([float(xy[0]), float(xy[1]), seat_z]), quat)
        ab = _bwa(m, d, int(pb))
        return None if ab is None else float(ab[1][2])
    finally:
        prop.set_pose(position=org, quat=quat)


def _lift_out_of_penetration(prop, surface, target_pos, quat):
    """Seat ``prop`` at ``target_pos``, lift it out of support penetration, return the position.

    A mesh's convex hull can top out above the seat plane, so the seated prop
    would start inside it and be ejected. Lift by the deepest prop-vs-support
    contact, up to three times. Only prop-support pairs count: the prop's own
    internal contacts move with it, and sibling/robot overlaps are the signal
    re-sampling keys on.
    """
    m, d, pb = _raw_handles_of(prop)
    prop.set_pose(position=target_pos, quat=quat)
    if m is None or d is None or pb < 0:
        return target_pos
    with suppress(Exception):
        import mujoco as _mj
        from robocommons.core.control import body_geom_ids as _bgids
        pg = _bgids(m, int(pb))
        sb = -1 if surface is None else _raw_handles_of(surface)[2]
        if sb < 0:
            # No support object (a beside seat next to a reference that
            # recorded none): the support is whatever the seat rests on.
            from robocommons.core.control import support_top_hit
            hit = support_top_hit(
                m, d, (float(target_pos[0]), float(target_pos[1])),
                z_start=float(target_pos[2]), exclude_body=int(pb),
                collidable_only=True)
            sb = int(m.geom_bodyid[hit[1]]) if hit else -1
        sg = _bgids(m, sb) if sb >= 0 else set()
        for _ in range(3):
            if not sg:
                break
            _mj.mj_forward(m, d)
            deepest = 0.0
            for ci in range(int(d.ncon)):
                c = d.contact[ci]
                g1, g2 = int(c.geom1), int(c.geom2)
                if (g1 in pg and g2 in sg) or (g2 in pg and g1 in sg):
                    deepest = min(deepest, float(c.dist))
            if deepest > -RESTING_TOL:  # resting-scale contact — seat is clean
                break
            target_pos = np.array([target_pos[0], target_pos[1],
                                   float(target_pos[2]) - deepest + 2.5e-4])
            prop.set_pose(position=target_pos, quat=quat)
    return target_pos


def _rim_bears_prop(prop, surface, xy, rim_z) -> bool:
    """Whether the prop, laid on the plane ``rim_z`` at ``xy``, touches the support.

    A footprint wider than the mouth does not mean the prop spans it (a plate's
    foot ring can hang inside a pot's mouth while its flare touches nothing), so
    ask the solver: put the prop's lowest point RESTING_TOL below the rim and
    count prop-vs-support contacts. The prop's pose is restored.
    """
    m, d, pb = _raw_handles_of(prop)
    _, _, sb = _raw_handles_of(surface)
    if m is None or d is None or pb < 0 or sb < 0:
        return False
    import mujoco as _mj
    from robocommons.core import control as _ctl
    ab = _ctl.body_world_aabb(m, d, pb)
    if ab is None:
        return False
    # np.array, not asarray: get_position may return a live view, which the
    # probe pose would overwrite before the finally clause restores it.
    org = np.array(prop.body.get_position(), float)
    quat = np.array(prop.body.get_quaternion(), float)
    seat_off = float(org[2]) - float(ab[0][2])   # origin above lowest point
    pg, sg = _ctl.body_geom_ids(m, int(pb)), _ctl.body_geom_ids(m, int(sb))
    try:
        prop.set_pose(position=np.array([float(xy[0]), float(xy[1]),
                                         float(rim_z) - RESTING_TOL + seat_off]),
                      quat=quat)
        _mj.mj_forward(m, d)
        from robocommons.core.stability import contact_between
        return contact_between(d, pg, sg)
    finally:
        prop.set_pose(position=org, quat=quat)


# ── Clamping a default seat into the compiled seat rect ──────────────────────


def _binding_seat_clamp(env, surface, center):
    """Clamp a default seat center into the compiled ``seat_rect`` when ``surface`` is the bound body.

    The rect is intersected with live reach first, since the robot base may
    have moved since compile time; if they do not overlap, the rect is dropped
    with a stderr note.
    A preference, never a reject. Returns the (possibly clamped) center.

    Only an 'initial'-anchored seat_rect applies (there is no runtime
    stage marker); add one if goal placement needs it.
    """
    try:
        wb = getattr(env, "_workspace_binding", None) or {}
        sr = wb.get("seat_rect")
        if not sr or wb.get("anchor_stage") != "initial":
            return center
        m, d, sb = _raw_handles_of(surface)
        if m is None or sb < 0:
            return center  # can't prove this IS the bound body — skip
        import mujoco
        nm = mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_BODY, int(sb))
        if str(nm) != str(wb.get("body")):
            return center
        rect = ((float(sr[0][0]), float(sr[0][1])),
                (float(sr[1][0]), float(sr[1][1])))
        br = getattr(env, "_reach_base_and_radius", lambda: None)()
        if br is not None:
            bx, by, reach = br
            from robocommons.core.control import reach_clamped_rect
            live = reach_clamped_rect(rect, (bx, by), reach)
            if live is None:
                # the compile-time rect misses live reach; keep the live clamp
                import sys as _sys_b
                r = 0.9 * float(reach)  # reach_clamped_rect's own margin
                print(
                    f"[placement][binding] compile seat_rect "
                    f"x[{rect[0][0]:.3f},{rect[0][1]:.3f}] "
                    f"y[{rect[1][0]:.3f},{rect[1][1]:.3f}] has no overlap "
                    f"with live reach x[{bx - r:.3f},{bx + r:.3f}] "
                    f"y[{by - r:.3f},{by + r:.3f}] — stale probe "
                    f"stance, live clamp stands",
                    file=_sys_b.stderr, flush=True)
                return center
            rect = live
        return np.asarray(
            [min(max(float(center[0]), rect[0][0]), rect[0][1]),
             min(max(float(center[1]), rect[1][0]), rect[1][1])], float)
    except Exception:
        return center


# ── Turning an affordance toward the robot base ──────────────────────────────


def orient_affordance_to_base(prop, *, affordance_name="",
                              semantic_geom_name="",
                              semantic_point_local=None,
                              settle=False) -> float:
    """Yaw ``prop`` about world z so its affordance points at the robot base.

    The affordance is the site ``affordance_name``, the geom
    ``semantic_geom_name`` or the body-local point ``semantic_point_local``
    (give at most one); with none, the prop's single declared grasp site,
    else its single articulated moving part. The direction is from the prop
    origin to that point, in XY. The robot base is found in the scene (the
    framework's base body, else the root of the actuated kinematic tree).

    Position is unchanged and the yaw composes onto the current quaternion,
    so an earlier stable-pose choice survives. ``settle=True`` settles
    afterwards. Returns the applied yaw in radians. Raises ``ValueError``
    when the prop handles, the affordance or the base cannot be measured
    unambiguously. Check the result with :func:`affordance_faces_base`."""
    import math

    m, d, bid = _raw_handles_of(prop)
    if m is None or d is None or bid < 0:
        raise ValueError("Cannot orient without the prop's live MuJoCo handles")
    vectors = _affordance_base_vectors(
        prop, affordance_name, semantic_geom_name, semantic_point_local)
    if vectors is None:
        raise ValueError(
            "Cannot measure a unique planar part-to-base direction. "
            "Verify the exact live site/geom or body-local semantic point "
            "and robot base; do not average parts or infer a missing axis.")
    outward, toward = vectors
    pos = np.asarray(prop.body.get_position(), float)
    delta = (math.atan2(float(toward[1]), float(toward[0]))
             - math.atan2(float(outward[1]), float(outward[0])))
    half = 0.5 * delta
    yaw_q = Quaternion(math.cos(half), 0.0, 0.0, math.sin(half))
    cur = Quaternion(*np.asarray(prop.body.get_quaternion(), float))
    prop.set_pose(position=pos, quat=np.asarray((yaw_q * cur).elements, float))
    # Initial placement resets the baseline; goal staging preserves it.
    from robocommons.core.placement_ops._shared import invalidate_episode_t0
    invalidate_episode_t0([prop])
    _phys_log(
        f"[physics][orient_affordance_to_base] {type(prop).__name__} "
        f"yawed {math.degrees(delta):+.1f}° toward the live robot base")
    if settle and hasattr(prop, "settle_until_static"):
        prop.settle_until_static()
    return float(delta)


def affordance_faces_base(prop, *, affordance_name="",
                          semantic_geom_name="",
                          semantic_point_local=None,
                          tolerance_deg=20.0) -> bool:
    """Whether the prop's affordance points at the robot base within ``tolerance_deg``.

    The check for :func:`orient_affordance_to_base`, with the same affordance
    arguments; measured in the XY plane, so independent of the world and
    camera frames. False when the affordance or the robot base cannot be
    measured.
    """
    import math

    vectors = _affordance_base_vectors(
        prop, affordance_name, semantic_geom_name, semantic_point_local)
    if vectors is None:
        return False
    outward, toward = vectors
    return float(np.dot(outward, toward)) >= math.cos(
        math.radians(float(tolerance_deg)))


def _affordance_base_vectors(prop, affordance_name="",
                             semantic_geom_name="",
                             semantic_point_local=None):
    """Planar unit vectors ``(affordance_outward, toward_base)``, or None.

    The affordance is the named site, geom or body-local point when one is
    given (at most one may be), else the single declared grasp site (rigid
    handles), else the single articulated moving part. None when any of
    these, or the robot base, cannot be measured unambiguously.
    """
    from robocommons.core import control
    from robocommons.core.scene_context import actuated_tree_root

    m, d, bid = _raw_handles_of(prop)
    if m is None or d is None or bid < 0:
        return None
    try:
        pos = np.asarray(prop.body.get_position(), float)
        if sum(bool(value) for value in (
                affordance_name, semantic_geom_name,
                semantic_point_local is not None)) > 1:
            return None
        if semantic_geom_name or affordance_name:
            selected = control.selected_affordance_point(
                m, d, int(bid), affordance_name=affordance_name,
                semantic_geom_name=semantic_geom_name)
            if selected is None:
                return None
            affordance_pos = np.asarray(selected[0], float)
            outward = affordance_pos[:2] - pos[:2]
        elif semantic_point_local is not None:
            local = np.asarray(semantic_point_local, float).reshape(-1)
            if local.size != 3 or not np.all(np.isfinite(local)):
                return None
            offset = Quaternion(
                *np.asarray(prop.body.get_quaternion(), float)
            ).rotation_matrix.dot(local)
            affordance_pos = pos + offset
            outward = offset[:2]
        else:
            grasp_points = control.grasp_site_points(m, d, int(bid))
            joint_points = [
                p for p in control.affordance_points(m, d, int(bid))
                if p[0] != "root" and "@" not in p[0]
            ]
            points = grasp_points or joint_points
            if len(points) != 1:
                return None
            affordance_pos = np.asarray(points[0][1], float)
            outward = affordance_pos[:2] - pos[:2]

        base_id = None
        with suppress(Exception):
            from robocommons.core.framework import active_framework
            fn = getattr(active_framework(), "robot_base_body_id", None)
            base_id = fn(getattr(prop, "_env", None)) if callable(fn) else None
        if base_id is None:
            base_id = actuated_tree_root(m)
        if base_id is None:
            return None
        toward = (np.asarray(d.xpos[int(base_id)], float)[:2]
                  - affordance_pos[:2])
        no, nt = float(np.linalg.norm(outward)), float(np.linalg.norm(toward))
        if no < 1e-6 or nt < 1e-6:
            return None
        return outward / no, toward / nt
    except Exception:
        return None


# ── Setting a quaternion in place ────────────────────────────────────────────


def set_quaternion_in_place(prop, quat) -> None:
    """Apply an orientation without changing the prop's current position."""
    setter = getattr(prop, "set_quaternion", None)
    if callable(setter):
        setter(quat)
        return
    prop.set_pose(position=np.asarray(prop.body.get_position(), float), quat=quat)
