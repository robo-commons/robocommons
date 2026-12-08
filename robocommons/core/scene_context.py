"""``SceneContext``: the env object the placement verbs read, over raw MuJoCo handles.

The placement verbs (``place_on``, ``stack_on`` and the rest of
``placement_ops``) look up ``prop._env`` for the placement region
(``_resolve_placement_region``), the robot's footprint
(``_robot_occupancy_circles``) and a pose sampler (``sample_placement_poses``).
A ``MeasuredProp`` built with ``env=None`` has none of these. ``SceneContext``
provides them for any ``(model, data)`` pair: the workspace comes from the
plan's ``metadata["workspace"]``, and the robot's footprint and reach are
measured from the model's actuated kinematic trees. Most measurement failures
return a looser answer instead of raising.

Also holds the robot-discovery helpers (:func:`actuated_tree_root`,
:func:`planar_base`, :func:`robot_occupancy_circles`) and the prop census
(:func:`prop_candidates`, :func:`raw_prop_candidates`).
"""
from __future__ import annotations

from contextlib import suppress
import sys
from types import SimpleNamespace
from typing import Optional

import numpy as np

from robocommons.core import control


def _normalize_workspace(ws) -> Optional[tuple]:
    """``((x_lo, x_hi), (y_lo, y_hi))`` from a workspace dict, ``WorkspaceSpec``
    or range pair; else None."""
    if ws is None:
        return None
    if isinstance(ws, dict):
        xr, yr = ws.get("x_range"), ws.get("y_range")
        if xr is None or yr is None:
            return None
        ws = SimpleNamespace(x_range=xr, y_range=yr)
    from robocommons.core.framework import resolve_workspace_bounds
    return resolve_workspace_bounds(ws)


def _actuated_tree_bodies(model) -> set:
    """Body ids of every robot tree: each joint-actuated body's whole world-child subtree.

    Returns an empty set on any error."""
    bodies: set = set()
    try:
        actuated = set()
        for a in range(int(model.nu)):
            if int(model.actuator_trntype[a]) != 0:  # 0 == mjTRN_JOINT
                continue
            j = int(model.actuator_trnid[a, 0])
            if 0 <= j < int(model.njnt):
                actuated.add(int(model.jnt_bodyid[j]))
        roots = set()
        for b in actuated:
            r = int(b)
            while int(model.body_parentid[r]) != 0 and r != 0:
                r = int(model.body_parentid[r])
            if r != 0:
                roots.add(r)
        for r in roots:
            bodies.update(control._subtree_body_ids(model, r))
    except Exception:
        return set()
    return bodies


def actuated_tree_root(model):
    """The robot's base body id, or None with no robot or more than one (bimanual).

    The single world-child root of the actuated trees, moved down to the
    mobile base by :func:`planar_base`. Reach, seat and robot-state
    measurements all use this body so they agree with each other."""
    roots = sorted(b for b in _actuated_tree_bodies(model)
                   if int(model.body_parentid[b]) == 0)
    return planar_base(model, int(roots[0])) if len(roots) == 1 else None


def planar_base(model, root: int) -> int:
    """The body that carries a planar mobile base below ``root``, else ``root``.

    A mobile robot drives its whole tree with actuated horizontal slide joints on
    a child of the static root (RoboCasa parks robot0_base at (10, 10) and moves
    mobilebase0_base), so the root's position is not where the robot is. Fixed
    arms start with a hinge and keep the root; a vertical lift does not count."""
    import mujoco
    slides = set()
    for a in range(int(model.nu)):
        if int(model.actuator_trntype[a]) != int(mujoco.mjtTrn.mjTRN_JOINT):
            continue
        j = int(model.actuator_trnid[a, 0])
        if (0 <= j < int(model.njnt) and model.jnt_type[j] == mujoco.mjtJoint.mjJNT_SLIDE
                and abs(float(model.jnt_axis[j][2])) < 0.5):
            slides.add(int(model.jnt_bodyid[j]))
    while True:
        movers = [b for b in slides if int(model.body_parentid[b]) == root and b != root]
        if len(movers) != 1:
            return root
        root = movers[0]


def robot_occupancy_circles(model, data, *, z_lo: Optional[float] = None,
                            z_hi: Optional[float] = None,
                            per_axis: bool = False) -> list:
    """Measured XY footprints ``[(x, y, r)]`` of the robot's bodies, in world frame.

    The robot is every kinematic tree that holds a joint-driven actuator,
    including unactuated links and mounts. Each body with geoms gives one
    entry from the world AABB of its own geoms; ``r`` is the larger XY
    half-extent. With ``z_lo``/``z_hi``, bodies wholly outside that height
    band are skipped, so a base column beside the table does not occupy the
    tabletop. ``per_axis=True`` returns ``(x, y, hx, hy)`` instead, for the
    placement sampler. Returns [] on any read error."""
    circles: list = []
    try:
        bodies = _actuated_tree_bodies(model)
        if not bodies:
            return circles
        for b in sorted(bodies):
            gadr = int(model.body_geomadr[b])
            gnum = int(model.body_geomnum[b])
            if gnum == 0:
                continue
            ab = control.geoms_world_aabb(model, data,
                                          range(gadr, gadr + gnum))
            if ab is None:
                continue
            mn, mx = ab
            if z_hi is not None and mn[2] > float(z_hi):
                continue
            if z_lo is not None and mx[2] < float(z_lo):
                continue
            circles.append((
                float((mn[0] + mx[0]) / 2.0),
                float((mn[1] + mx[1]) / 2.0),
                *((float((mx[0] - mn[0]) / 2.0),
                   float((mx[1] - mn[1]) / 2.0)) if per_axis else
                  (float(max((mx[0] - mn[0]) / 2.0,
                             (mx[1] - mn[1]) / 2.0)),)),
            ))
    except Exception:
        return []
    return circles


class SceneContext:
    """The placement verbs' env interface over raw ``(model, data)``; set as ``prop._env``.

    Built by :func:`raw_scene_context` for each emitted layout, or directly
    from any ``(model, data)`` pair."""

    def __init__(self, model, data, *, workspace=None):
        self.model = model
        self.data = data
        self._workspace_bounds = _normalize_workspace(workspace)

    @property
    def workspace_bounds(self):
        """The manifest workspace ``((x_lo, x_hi), (y_lo, y_hi))`` as given, or None.

        :meth:`workspace_bounds_for` gives the world-frame window for a
        given surface."""
        return self._workspace_bounds

    def _selected_region_for(self, surface):
        from robocommons.core.workspace_region import selected_region
        binding = getattr(self, "_workspace_binding", None)
        if not isinstance(binding, dict) or binding.get("region") is None:
            return None
        name = self.model.body(int(surface.body_id)).name
        return selected_region(binding, name)

    def workspace_bounds_for(self, surface):
        """The world-frame XY window for placing on ``surface``, or None.

        The region selected for this support at boot (``_workspace_binding``)
        intersected with the manifest workspace, or whichever one exists.
        Emitted layout code and the region resolvers both use this window.
        Raises ``PlacementSamplingError`` when the two do not overlap."""
        from robocommons.core.errors import PlacementSamplingError
        from robocommons.core.workspace_region import intersect_regions
        selected = self._selected_region_for(surface)
        bounds = self._manifest_bounds_for(surface)
        if selected is None:
            return bounds
        if bounds is None:
            return selected
        overlap = intersect_regions(selected, bounds)
        if overlap is None:
            raise PlacementSamplingError(
                f"Selected support region {selected!r} does not overlap manifest "
                f"workspace {bounds!r}; preserve the requested frame and support")
        return overlap

    def _manifest_bounds_for(self, surface):
        """The manifest workspace in world frame for ``surface``, or None.

        A box that does not contain the surface's measured XY is taken as
        surface-relative and shifted by it (like
        ``geometric_audit.resolve_workspace_world``)."""
        bounds = self._workspace_bounds
        if bounds is None:
            return None
        try:
            # Use the measured AABB centre: native bodies often sit at the
            # world origin with offset geoms.
            ab = surface._aabb() if hasattr(surface, "_aabb") else None
            if ab is not None:
                sx = 0.5 * (float(ab[0][0]) + float(ab[1][0]))
                sy = 0.5 * (float(ab[0][1]) + float(ab[1][1]))
            else:
                p = surface.body.get_position()
                sx, sy = float(p[0]), float(p[1])
            (x0, x1), (y0, y1) = bounds
            if x0 <= sx <= x1 and y0 <= sy <= y1:
                return bounds
            return ((x0 + sx, x1 + sx), (y0 + sy, y1 + sy))
        except Exception:
            return bounds

    # ── protocol: surface geometry ───────────────────────────────────────────
    def _resolve_surface_region(self, surface) -> tuple:
        ab = surface._aabb() if hasattr(surface, "_aabb") else None
        if ab is None:
            raise ValueError(
                f"{type(surface).__name__} exposes no measurable AABB; pass "
                f"an explicit region=((x_min,x_max),(y_min,y_max)) instead.")
        mn, mx = ab
        return ((float(mn[0]), float(mx[0])), (float(mn[1]), float(mx[1])))

    def _resolve_surface_top_z(self, surface, props=()) -> float:
        """Top z from the declared top-surface site, else ``surface.surface_z``."""
        with suppress(Exception):
            site = surface.get_affordance("top_surface")
            if site is not None and len(site) >= 3:
                return float(site[2])
        z = getattr(surface, "surface_z", None)
        if z is not None:
            return float(z)
        raise ValueError(
            f"cannot resolve surface top Z for {type(surface).__name__}")

    def _resolve_free_placement_region(self, surface, *, surface_z=None) -> tuple:
        """Largest measured flat region of ``surface`` (walls and rims excluded).

        Cached on the surface; falls back to the AABB region."""
        region = self._resolve_surface_region(surface)
        cached = getattr(surface, "_free_region_cache", None)
        if cached is not None:
            return cached
        free = region
        try:
            import mujoco

            from robocommons.core.placement import measure_free_placement_region
            sz = (surface_z if surface_z is not None
                  else self._resolve_surface_top_z(surface))
            # anchor the flat-rect measurement at the measured plateau
            # (compound fixtures: the region center can sit off the countertop)
            try:
                site = (surface.get_affordance("top_surface")
                        if hasattr(surface, "get_affordance") else None)
            except Exception:
                site = None
            anchor = ((float(site[0]), float(site[1]))
                      if site is not None and len(site) >= 3 else None)
            phys = SimpleNamespace(
                model=self.model, data=self.data,
                forward=lambda: mujoco.mj_forward(self.model, self.data))
            rects = measure_free_placement_region(
                phys, region, float(sz), anchor_xy=anchor, k=4,
                keep_body=int(getattr(surface, "body_id", -1)))
            if rects:
                free = rects[0]
                with suppress(Exception):
                    surface._free_rects_cache = list(rects)
        except Exception:
            free = region
        with suppress(Exception):
            surface._free_region_cache = free
        return free

    def _resolve_placement_region(self, surface, *, surface_z=None) -> tuple:
        """Measured free region within the manifest workspace and the robot's reach.

        Without bounds, or with no overlap, the free region is used (still
        reach-clamped)."""
        free = self._resolve_free_placement_region(surface, surface_z=surface_z)
        bounds = self.workspace_bounds_for(surface)
        rects = getattr(surface, "_free_rects_cache", None) or [free]
        try:
            _tz = (float(surface_z) if surface_z is not None
                   else float(self._resolve_surface_top_z(surface)))
        except Exception:
            _tz = None
        if bounds is None:
            return self._reach_clamp(free, alternatives=rects, top_z=_tz)
        # Pick the rect with the most workspace overlap; the largest rect can
        # lie mostly outside the bench.
        from robocommons.core.placement import best_workspace_rect
        best = best_workspace_rect(rects, bounds)
        if best is None:
            if self._selected_region_for(surface) is not None:
                from robocommons.core.errors import PlacementSamplingError
                raise PlacementSamplingError(
                    f"No measured support region overlaps selected world bounds {bounds!r}; "
                    f"measured regions={rects!r}. Probe native support/contact or choose "
                    "another supported region on the same fixture")
            (fx0, fx1), (fy0, fy1) = free
            (wx0, wx1), (wy0, wy1) = bounds
            print(
                f"[placement][workspace] free region x=[{fx0:.3f},{fx1:.3f}] "
                f"y=[{fy0:.3f},{fy1:.3f}] does not overlap workspace "
                f"x=[{wx0:.3f},{wx1:.3f}] y=[{wy0:.3f},{wy1:.3f}] → falling "
                f"back to free region (check manifest.workspace frame)",
                file=sys.stderr, flush=True)
            return self._reach_clamp(free, alternatives=rects, top_z=_tz)
        # Reach/view preferences must not escape the selected workspace.
        from robocommons.core.workspace_region import intersect_regions
        clipped = [hit for rect in rects
                   if (hit := intersect_regions(rect, bounds)) is not None]
        return self._reach_clamp(best, alternatives=clipped, top_z=_tz)

    def _view_cover(self, rect, top_z, br):
        """How many points of a 4x4 grid over ``rect`` are in the rig camera's view and 0.9x reach.

        0 means the camera sees nothing workable there; None (no rig camera
        or robot) never influences the choice."""
        try:
            cam = getattr(self, "_rig_cam", None)
            if not cam or top_z is None or br is None:
                return None
            basis = control.camera_basis(self.model, self.data, str(cam))
            if basis is None:
                return None
            bx, by, reach = br
            r2 = (0.9 * float(reach)) ** 2
            (x0, x1), (y0, y1) = rect
            n = 0
            for i in range(4):
                for j in range(4):
                    x = x0 + (x1 - x0) * (i + 0.5) / 4.0
                    y = y0 + (y1 - y0) * (j + 0.5) / 4.0
                    if ((x - bx) ** 2 + (y - by) ** 2 <= r2
                            and control.point_in_frustum(
                                basis, (x, y, float(top_z)))):
                        n += 1
            return n
        except Exception:
            return None

    def _reach_clamp(self, rect, alternatives=None, top_z=None) -> tuple:
        """Clamp ``rect`` to the fixed-base robot's reach square.

        A rect wholly out of reach is replaced by the largest reachable one in
        ``alternatives`` (visible ones first); with none, ``rect`` is returned
        and a warning logged. A reachable rect the rig camera cannot see is
        swapped for the largest visible reachable alternative. No robot: unchanged.
        Single robot root; a bimanual scene skips the clamp
        (union-of-squares when needed)."""
        try:
            br = self._reach_base_and_radius()
            if br is None:
                return rect
            bx, by, reach = br
            out = control.reach_clamped_rect(rect, (bx, by), reach)
            _clamped = [c for c in
                        (control.reach_clamped_rect(alt, (bx, by), reach)
                         for alt in (alternatives or [])) if c is not None]
            if out is not None and self._view_cover(out, top_z, br) == 0:
                # A preference only, for the clear case (this rect unseen, a
                # sibling seen); the pixel gate still decides visibility.
                _vbest, _vba = None, 0.0
                for c in _clamped:
                    if not self._view_cover(c, top_z, br):
                        continue
                    a = (c[0][1] - c[0][0]) * (c[1][1] - c[1][0])
                    if a > _vba:
                        _vba, _vbest = a, c
                if _vbest is not None and _vbest != out:
                    print(
                        f"[placement][view] reachable rect "
                        f"x=[{out[0][0]:.3f},{out[0][1]:.3f}] "
                        f"y=[{out[1][0]:.3f},{out[1][1]:.3f}] has no "
                        f"workable-VISIBLE point for the rig camera — "
                        f"switched to the largest viewed reachable rect "
                        f"x=[{_vbest[0][0]:.3f},{_vbest[0][1]:.3f}] "
                        f"y=[{_vbest[1][0]:.3f},{_vbest[1][1]:.3f}]",
                        file=sys.stderr, flush=True)
                    return _vbest
            if out is None:
                best_alt, best_key = None, (-1, 0.0)
                for c in _clamped:
                    cov = self._view_cover(c, top_z, br)
                    a = (c[0][1] - c[0][0]) * (c[1][1] - c[1][0])
                    key = (1 if cov else 0, a)
                    if key > best_key:
                        best_key, best_alt = key, c
                (fx0, fx1), (fy0, fy1) = rect
                if best_alt is not None:
                    print(
                        f"[placement][reach] chosen rect x=[{fx0:.3f},"
                        f"{fx1:.3f}] y=[{fy0:.3f},{fy1:.3f}] lies wholly "
                        f"beyond reach ({reach:.2f} m from ({bx:.2f},"
                        f"{by:.2f})) — switched to the largest REACHABLE "
                        f"measured rect x=[{best_alt[0][0]:.3f},"
                        f"{best_alt[0][1]:.3f}] y=[{best_alt[1][0]:.3f},"
                        f"{best_alt[1][1]:.3f}]",
                        file=sys.stderr, flush=True)
                    return best_alt
                print(
                    f"[placement][reach] rect x=[{fx0:.3f},{fx1:.3f}] "
                    f"y=[{fy0:.3f},{fy1:.3f}] lies wholly beyond the robot's "
                    f"measured reach ({reach:.2f} m from base "
                    f"({bx:.2f},{by:.2f})) — placements here are "
                    f"robot-infeasible", file=sys.stderr, flush=True)
                return rect
            return out
        except Exception:
            return rect

    def _reach_base_and_radius(self):
        """``(bx, by, horizontal_reach)`` of the single fixed-base robot, or None.

        The reach is FK-sampled (a chain-length sum would count the mount and
        overstate it) and cached. It is a disk with no vertical term; only the
        placement tool in ``mujoco_scene_tools`` also checks
        ``_reach_vertical_band``.
        Radius and band form a circumscribing cylinder: outside is
        unreachable, inside is not proven reachable. A reachable volume or a
        per-pose IK check fixes it, but changes every caller of (bx, by, r)."""
        try:
            base = actuated_tree_root(self.model)
            if base is None:
                return None
            # grasp_feasible needs the base body id, not just the disk
            self._robot_base_cache = base
            reach = getattr(self, "_horiz_reach_cache", None)
            if reach is None:
                reach = float(control.measured_horizontal_reach(
                    self.model, self.data, base))
                self._horiz_reach_cache = reach
            if reach <= 0.0:
                return None
            return (float(self.data.xpos[base][0]),
                    float(self.data.xpos[base][1]), reach)
        except Exception:
            return None

    def _reach_vertical_band(self):
        """``(z_lo, z_hi)`` the arm's deepest leaf body can reach, or None (cached)."""
        try:
            if self._reach_base_and_radius() is None:
                return None
            band = getattr(self, "_vert_band_cache", "miss")
            if band == "miss":
                band = control.measured_vertical_reach_band(
                    self.model, self.data, int(self._robot_base_cache))
                self._vert_band_cache = band
            return band
        except Exception:
            return None

    def _resolve_interior_placement_regions(self, surface, *, evidence=None) -> list:
        """Clear rects on a fixture's cavity floor (sink basin, drawer, microwave).

        Same ray-grid decomposition as surface tops, with rays starting inside
        the cavity. Not cached (door state matters) and not workspace-clipped.
        Falls back to the cavity's XY box; raises PrimitiveResolutionError when
        there is no cavity.

        A shut container still yields rects: ``cavity_mouth`` needs a prop's
        clearance and reads a shut container as open without one. A fix would
        be an enclosure test that needs no clearance (does the first hit from
        the cavity face belong to the container?) beside ``cavity_mouth``."""
        from robocommons.core.errors import PrimitiveResolutionError
        from robocommons.core.cavity import interior_cavity_of
        cav = interior_cavity_of(surface)
        if cav is None:
            from robocommons.core.cavity import cavity_absence_detail
            raise PrimitiveResolutionError(
                f"{type(surface).__name__} has no measured interior cavity; "
                "inspect the interior binding and opening state. Preserve "
                "the requested relation; an exterior surface is not a "
                "substitute for containment."
                + cavity_absence_detail(surface)[1])
        cx, cy, cz = (float(v) for v in cav["center"])
        hx, hy, hz = (float(v) for v in cav["half_extents"])
        region = ((cx - hx, cx + hx), (cy - hy, cy + hy))
        if evidence is not None:
            evidence["cavity_region"] = region
        floor_z = cz - hz
        rects = None
        try:
            import mujoco

            from robocommons.core.placement import measure_free_placement_region
            phys = SimpleNamespace(
                model=self.model, data=self.data,
                forward=lambda: mujoco.mj_forward(self.model, self.data))
            # Start rays below a ceilinged cavity's roof (microwave); the
            # default 0.30 m would read the exterior top. The centre-hit gate
            # re-anchors down to the true floor.
            probe = max(0.02, min(0.30, 2.0 * hz - 0.01))
            # A ray starting inside a wall reads flat, so also veto cells
            # inside the cavity's own OBBs at mid-height.
            from robocommons.core.cavity import geom_world_obbs_raw
            gids = sorted(
                g for g in control.body_geom_ids(
                    self.model, int(getattr(surface, "body_id", -1)))
                if self.model.geom_contype[g] != 0
                or self.model.geom_conaffinity[g] != 0)
            obbs = geom_world_obbs_raw(self.model, self.data, gids)

            def _air(x, y):
                pt = np.array([x, y, cz])
                return not any(
                    np.all(np.abs(rot.T.dot(pt - ctr)) <= s)
                    for ctr, rot, s in obbs)
            rects = measure_free_placement_region(
                phys, region, floor_z, anchor_xy=(cx, cy), k=4,
                probe_height=probe, cell_ok=_air,
                keep_body=int(getattr(surface, "body_id", -1)))
        except Exception:
            rects = None
        raw = ([((float(x0), float(x1)), (float(y0), float(y1)))
                for (x0, x1), (y0, y1) in rects] if rects else [region])
        # Reach-clamp too, so an out-of-reach basin declines loudly.
        out = self._clamp_rect_list(raw) if rects else [self._reach_clamp(region)]
        if evidence is not None:
            evidence.update(unclipped_regions=raw, reach_clipped_regions=out,
                            region_reach_base_xy_radius=self._reach_base_and_radius(),
                            region_reach_scope="FK horizontal reach square; not point IK or path feasibility")
        return out

    def _resolve_placement_regions(self, surface, *, surface_z=None,
                                   interior=False, evidence=None) -> list:
        """All measured clear rects of ``surface``, clipped and reach-clamped, largest first.

        Falls back to ``[_resolve_placement_region(...)]``. ``interior=True``
        returns the cavity-floor rects instead."""
        if interior:
            return self._resolve_interior_placement_regions(surface, evidence=evidence)
        primary = self._resolve_placement_region(surface, surface_z=surface_z)
        rects = getattr(surface, "_free_rects_cache", None) or []
        bounds = self.workspace_bounds_for(surface)
        out = []
        for (fx0, fx1), (fy0, fy1) in rects:
            if bounds is not None:
                (wx0, wx1), (wy0, wy1) = bounds
                ix0, ix1 = max(fx0, wx0), min(fx1, wx1)
                iy0, iy1 = max(fy0, wy0), min(fy1, wy1)
                if ix1 > ix0 and iy1 > iy0:
                    out.append(((float(ix0), float(ix1)),
                                (float(iy0), float(iy1))))
                continue  # zero workspace overlap → not a candidate
            out.append(((float(fx0), float(fx1)), (float(fy0), float(fy1))))
        out = self._clamp_rect_list(out)
        return out or [primary]

    def _clamp_rect_list(self, rects) -> list:
        """Reach-clamp ``rects``, largest first; unreachable ones are dropped if any is reachable."""
        br = self._reach_base_and_radius()
        if br is None:
            out = list(rects)
        else:
            bx, by, reach = br
            inreach = [c for r in rects
                       if (c := control.reach_clamped_rect(
                           r, (bx, by), reach)) is not None]
            if inreach:
                if len(inreach) < len(rects):
                    print(f"[placement][reach] dropped "
                          f"{len(rects) - len(inreach)} measured rect(s) "
                          f"wholly beyond the arm's reach ({reach:.2f} m); "
                          f"{len(inreach)} reachable rect(s) remain",
                          file=sys.stderr, flush=True)
                out = inreach
            else:
                out = [self._reach_clamp(r) for r in rects]
        out.sort(key=lambda r: (r[0][1] - r[0][0]) * (r[1][1] - r[1][0]),
                 reverse=True)
        return out

    # ── protocol: robot obstacles ────────────────────────────────────────────
    def _robot_occupancy_circles(self, surface=None, z_extent=None,
                                 *, per_axis=False) -> list:
        """Robot occupancy over ``surface``, counting parts up to ``z_extent`` m above its top.

        Size ``z_extent`` from the props being placed (default 0.6 m): links
        above them cannot collide."""
        z_lo = z_hi = None
        if surface is not None:
            try:
                z_lo = float(surface.surface_z)
                z_hi = z_lo + (float(z_extent) if z_extent else 0.6)
            except Exception:
                z_lo = z_hi = None
        return robot_occupancy_circles(self.model, self.data,
                                       z_lo=z_lo, z_hi=z_hi, per_axis=per_axis)

    # ── protocol: collision-free pose sampling ───────────────────────────────
    def sample_placement_poses(self, surface, props, **kw) -> list:
        from robocommons.core.placement_sampling import sample_placement_poses
        return sample_placement_poses(self, surface, props, **kw)


def raw_scene_context(descriptor, env, *, workspace=None) -> SceneContext:
    """Build a ``SceneContext`` from a framework env; each emitted raw layout starts with this.

    Reads the model and data the way ``measured_prop_for`` does (the
    descriptor's ``raw_model``/``raw_data``, else env attributes) and copies
    boot-time state off ``env``: workspace binding, robot base id, rig camera,
    measured reach and RNG. Shares two lists with ``env``
    (``_robocommons_stage_grasp``, ``_robocommons_declared_movables``) that the probe
    reads after the context is gone."""
    from robocommons.core.measured_prop import _raw_data, _raw_model
    ctx = SceneContext(_raw_model(descriptor, env),
                       _raw_data(descriptor, env), workspace=workspace)
    ctx._native_env = env  # Native IK needs its actual framework receiver.
    # Keep the workspace body chosen at boot; relative directions such as
    # place_beside('left') need it.
    ctx._workspace_binding = dict(
        getattr(env, "_workspace_binding", None) or {})
    try:
        ctx._robot_base_body_id = descriptor.robot_base_body_id(env)
    except (AttributeError, TypeError, ValueError):
        ctx._robot_base_body_id = None
    # rig camera name, for the view preference
    from robocommons.core.framework import robocommons_stash
    ctx._rig_cam = (robocommons_stash(env, "_robocommons_rig_view") or {}).get(
        "camera")
    # Use the boot's work-height reach so placement agrees with the audit;
    # contexts without a boot recompute it.
    _hm = (robocommons_stash(env, "_robocommons_reach") or {}).get("horizontal_m")
    if _hm:
        ctx._horiz_reach_cache = float(_hm)
    # Seeded RNG for re-sampling, not numpy's global one.
    ctx.np_random = getattr(env, "np_random", None)
    # Clutter relocation must know which bodies are task props (never moved).
    ctx._alias_bodies = dict(getattr(getattr(env, "object_manager", None),
                                     "_aliases", None) or {})
    # Shared with env: layout verbs append release-grasp verdicts here and the
    # probe reads them after reset, when this context is gone.
    ctx._stage_grasp = []
    with suppress(Exception):
        env._robocommons_stage_grasp = ctx._stage_grasp
    # Shared with env likewise: quiesce_props records declared movables and the
    # seed probe flags any that never re-drew. _place_goal_layout rebinds it to
    # a fresh list; the probe reads the initial stage, so that is fine.
    ctx._declared_movables = []
    with suppress(Exception):
        env._robocommons_declared_movables = ctx._declared_movables
    return ctx


def prop_candidates(env) -> list:
    """``(name, prop)`` for each public attribute of ``env`` that is a prop.

    A prop is anything with ``.body.get_position``; dicts, lists and tuples
    are searched one level deep. With none found, returns
    :func:`raw_prop_candidates`; when the env declares interaction targets or
    a workspace binding, adds the raw census bodies not already listed. An
    attribute that raises on access (some framework properties do when
    headless) is logged and skipped.
    """
    import sys
    candidates, seen = [], set()
    for name in dir(env):
        if name.startswith("_"):
            continue
        try:
            value = getattr(env, name)
        except Exception as exc:
            print(f"[census] skipped property {name}: {type(exc).__name__}: {exc}",
                  file=sys.stderr)
            continue
        if isinstance(value, dict):
            members = [(f"{name}[{key}]", obj) for key, obj in value.items()]
        elif isinstance(value, (list, tuple)):
            members = [(f"{name}[{i}]", obj) for i, obj in enumerate(value)]
        else:
            members = [(name, value)]
        for key, obj in members:
            body = getattr(obj, "body", None)
            if (body is not None and hasattr(body, "get_position")
                    and id(obj) not in seen):
                candidates.append((key, obj))
                seen.add(id(obj))
    if not candidates:
        return raw_prop_candidates(env)
    from robocommons.core.framework import robocommons_stash
    if (robocommons_stash(env, "_robocommons_interaction_targets")
            or robocommons_stash(env, "_workspace_binding")):
        from robocommons.core.placement_ops import _raw_handles_of
        bodies = {(id(m), b) for _, prop in candidates
                  for m, _, b in [_raw_handles_of(prop)] if m is not None and b >= 0}
        for name, prop in raw_prop_candidates(env):
            identity = (id(prop.model), prop.body_id)
            if identity not in bodies:
                candidates.append((name, prop))
                bodies.add(identity)
    return candidates


def raw_prop_candidates(env) -> list:
    """``(name, MeasuredProp)`` for the scene's movable bodies, read from raw handles.

    The fallback when :func:`prop_candidates` finds no framework prop objects,
    as in composed scenes. Measures the env's ``donors`` when it declares
    them, else every free-jointed body, named by its ``object_manager`` alias
    when it has one. Also adds declared interaction targets and the workspace
    support body, which have no free joint. Robot bodies are excluded (the
    same discovery as :func:`robot_occupancy_circles`). Returns [] when the
    model or data cannot be read; a body that fails to resolve is logged and
    skipped."""
    import mujoco

    from robocommons.core.measured_prop import (_raw_data, _raw_model,
                                           measured_prop_for)
    try:
        model = _raw_model(None, env)
        data = _raw_data(None, env)
    except Exception:
        return []
    robot = _actuated_tree_bodies(model)
    ctx = SceneContext(model, data)
    # reverse alias map: compiled body name → human alias
    alias_of = {}
    try:
        for a, bn in (getattr(getattr(env, "object_manager", None),
                              "_aliases", None) or {}).items():
            alias_of[str(bn)] = str(a)
    except Exception:
        alias_of = {}
    # Census only the task's donors when declared: native scenes carry dozens
    # of background free bodies too costly to measure. Otherwise all free bodies.
    from robocommons.core.framework import active_framework, robocommons_stash
    donors = tuple(getattr(env, "donors", None) or ())
    names = [(str(n), n) for n in donors]
    if not donors:
        for j in range(int(model.njnt)):
            if int(model.jnt_type[j]) == int(mujoco.mjtJoint.mjJNT_FREE):
                b = int(model.jnt_bodyid[j])
                name = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_BODY, b)
                names.append((alias_of.get(name, name), b))
    # Fixed interaction targets belong in the evidence even without a public
    # Prop; unrelated fixtures do not.
    for target in robocommons_stash(env, "_robocommons_interaction_targets") or ():
        name = target.get("prop") if isinstance(target, dict) else target
        if isinstance(name, str) and name:
            names.append((name, name))
    # A selected fixed workspace remains part of scene evidence even though
    # it has no free joint or task-authored public Prop attribute.
    support = (robocommons_stash(env, "_workspace_binding") or {}).get("body")
    if isinstance(support, str) and support:
        names.append((support, support))
    out, seen = [], set()
    for name, ref in names:
        try:
            prop = measured_prop_for(active_framework(), env, ref, context=ctx)
            if prop.body_id < 0 or prop.body_id in robot or prop.body_id in seen:
                continue
            out.append((name or f"body{prop.body_id}", prop))
            seen.add(prop.body_id)
        except Exception as exc:
            print(f"[census] unresolved {name!r}: {type(exc).__name__}: {exc}", file=sys.stderr)
            continue
    return out
