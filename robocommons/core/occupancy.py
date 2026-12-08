"""Whether a robot base can stand at a floor spot, measured with MuJoCo ray casts.

``column_obstruction`` casts a ray upward from just above the floor; a hit
within ``column_h`` means a fixture (a base cabinet, a counter body, an
overhang) stands where the pedestal would. A wall cabinet higher than
``column_h`` is ignored, and the robot's own bodies can be excluded so the
check works after the robot is attached. ``base_footprint_clear`` applies
this over a grid covering the base footprint. Works on any compiled model,
without rendering.

Rays rather than AABBs because scene fixtures are often room-scale meshes
(one mesh for all upper cabinets) whose AABB covers open floor. Rays rather
than contacts because ``mj_ray`` also hits visual-only geoms, which make no
contacts.

Limitation: a base placed fully inside a fixture whose bottom coincides
with the floor (a wall, a full-height cabinet) can read clear, since one ray
cannot tell the inside of a room-scale mesh from open floor. A top-down
depth render would catch this.

``probe_z``, ``column_h`` and ``half`` default to kitchen scale; pass other
values for a very low bench or a different base.
"""
from __future__ import annotations

from typing import Optional, Set, Tuple

import numpy as np


def floor_surface_z(m, d, region_xy: Tuple[float, float, float, float],
                    probe_z: float = 0.6, grid: int = 5) -> Optional[float]:
    """Median top-surface height over a grid of downward rays in ``region_xy``
    (xmin, xmax, ymin, ymax) — the walking floor (most cells are open floor).
    ``probe_z`` starts below counter height / above the floor slab."""
    import mujoco
    xmin, xmax, ymin, ymax = region_xy
    hits = []
    for x in np.linspace(xmin, xmax, grid):
        for y in np.linspace(ymin, ymax, grid):
            gid = np.zeros(1, np.int32)
            dist = mujoco.mj_ray(m, d, np.array([x, y, probe_z], float),
                                 np.array([0, 0, -1.0]), None, 1, -1, gid)
            if dist >= 0:
                hits.append(probe_z - float(dist))
    return float(np.median(hits)) if hits else None


def column_obstruction(m, d, x: float, y: float, floor_z: float,
                       column_h: float = 1.0, exclude: Optional[Set[int]] = None,
                       eps: float = 0.05, max_skip: int = 8):
    """Whether a fixture stands in the base column at ``(x, y)``.

    Returns ``(height_above_floor, geom_id)`` of the first fixture within
    ``(floor_z + eps, floor_z + column_h]``, or ``(None, None)`` when the
    column is clear. The ray starts ``eps`` above the floor so the floor itself
    is never hit, even when ``floor_z`` is a slightly low median. Bodies in
    ``exclude`` (the robot) are skipped. See the module docstring for what this
    cannot detect.
    """
    import mujoco
    exclude = exclude or set()
    p = np.array([x, y, floor_z + eps], float)
    vec = np.array([0, 0, 1.0])
    travelled = 0.0
    for _ in range(max_skip):
        gid = np.zeros(1, np.int32)
        dist = mujoco.mj_ray(m, d, p, vec, None, 1, -1, gid)
        if dist < 0:
            return None, None
        g = int(gid[0])
        total = travelled + float(dist)
        if int(m.geom_bodyid[g]) in exclude:
            step = float(dist) + 1e-3
            p = p + vec * step
            travelled += step
            continue
        if total <= (column_h - eps):
            return eps + total, g
        return None, None   # first real fixture is above the column → clear
    return None, None


def base_footprint_clear(m, d, cx: float, cy: float, floor_z: float,
                         half: float = 0.25, column_h: float = 1.0,
                         exclude: Optional[Set[int]] = None,
                         grid: int = 5, tol: float = 0.2):
    """True when at most ``tol`` fraction of the base footprint's sampled cells
    are obstructed within the standing column. Returns (clear, occupied_frac)."""
    occ = tot = 0
    for x in np.linspace(cx - half, cx + half, grid):
        for y in np.linspace(cy - half, cy + half, grid):
            h, _ = column_obstruction(m, d, x, y, floor_z, column_h, exclude)
            tot += 1
            if h is not None:
                occ += 1
    frac = occ / tot if tot else 0.0
    return frac <= tol, frac


def robot_subtree_bodies(m, root_body_id: int) -> Set[int]:
    """Body ids of the robot subtree rooted at ``root_body_id`` — the exclude
    set for a post-attach occupancy read."""
    out = {int(root_body_id)}
    changed = True
    while changed:
        changed = False
        for b in range(int(m.nbody)):
            if int(m.body_parentid[b]) in out and b not in out:
                out.add(b)
                changed = True
    return out

