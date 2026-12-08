"""The ``is_*`` checks success code calls, and the orientation verbs.

The checks read measured geometry and contacts and move nothing. The
orientation verbs seat through ``place_on`` (``jitter_pose`` only when given
a surface). ``resolve_orientation`` maps an orientation request
(``ORIENTATION_TOKENS`` or a quaternion) to one of the prop's measured
stable poses; ``place_oriented`` and ``is_oriented`` both use it, so the
check reads the pose the verb made.

Sections, in order:

- Resting on and beside a support: ``is_on``, ``is_beside``.
- Inside a container: ``is_inside`` and its cavity tests.
- Joint state, reset position and robot contact: ``is_at_state``,
  ``is_in_place``, ``part_in_robot_contact``.
- Orientation checks: ``is_oriented``, ``is_rotated``.
- Resolving an orientation to a stable pose: ``resolve_orientation``,
  ``nearest_stable_quat`` and the reference quaternions.
- Orientation verbs: ``place_flat``, ``place_oriented``, ``place_rotated``,
  ``jitter_pose``.
- Fallen-prop re-seat and placement flags: the re-seat ``place_on`` runs
  after settling, and the flags validation reports.
"""
from __future__ import annotations

from contextlib import suppress
from typing import Optional

import numpy as np
from pyquaternion import Quaternion

from robocommons.core.direction_semantics import (
    RELATIVE_TOKENS,
    resolve_relative_direction,
)
from robocommons.core.errors import (
    PlacementSamplingError,
    PrimitiveResolutionError,
)
from robocommons.core.measured_prop import _half_extent_along


# _phys_log is an env-gated trace print; it never affects poses.
from robocommons.core.placement_ops._shared import (
    _WORLD_DIRECTIONS,
    _occupied_seed,
    _phys_log,
    _raw_handles_of,
)
# place_on is defined in the package __init__ before this submodule is imported.
from robocommons.core.placement_ops import place_on


# ── Resting on and beside a support ──────────────────────────────────────────


def is_on(prop, support, *, tol: float = 0.03) -> bool:
    """Whether ``prop`` rests on ``support``, from measured geometry and contacts.

    The prop's center must lie over the support's world XY bounding box,
    within ``tol`` (m, settling slack). Then, in order:

    - on, if the prop's underside (collidable AABB bottom) is within ``tol``
      of the support's ``top_surface`` affordance;
    - if the underside is below the support's mid-height, the prop must sit
      in the support's measured cavity and stick out above its rim (a tall
      prop on a shallow tray); a prop entirely below the rim is inside, not on;
    - on, if the underside is within ``tol`` of ``support.surface_z``;
    - otherwise on if the two bodies touch and the prop is not below the
      support. This covers rimmed supports (a mug on a tray floor well below
      the rim) and meshes whose origin is off-center.

    Reads only; moves nothing."""
    p = prop.body.get_position()
    rect = _support_xy_rect(support)
    if rect is None:
        return False
    if not (rect[0] - tol <= float(p[0]) <= rect[1] + tol
            and rect[2] - tol <= float(p[1]) <= rect[3] + tol):
        return False
    collidable_aabb = getattr(prop, "_aabb_collidable", None)
    ab = (collidable_aabb() if callable(collidable_aabb)
          else _world_aabb(prop))
    underside = (float(ab[0][2]) if ab is not None
                 else float(p[2]) - float(prop.footprint_radius_z))
    # An explicit placement affordance is authoritative for rimmed or
    # compound supports whose overall AABB centre may sit above the floor.
    with suppress(Exception):
        _site = (support.get_affordance("top_surface")
                 if hasattr(support, "get_affordance") else None)
        if (_site is not None and len(_site) >= 3
                and abs(underside - float(_site[2])) <= tol):
            return True
    sab = _world_aabb(support)
    if (sab is not None
            and underside <= (float(sab[0][2]) + float(sab[1][2])) / 2.0):
        # A shallow rimmed support seats tall props on its measured cavity
        # floor, below the body's AABB midpoint.  That is still "on" when the
        # prop clears the rim and contacts the support (plate/tray); a prop
        # fully swallowed below the rim remains "inside", not "on".
        from robocommons.core.cavity import interior_cavity_of
        cavity = interior_cavity_of(support)
        if cavity is None or ab is None:
            return False
        center = np.asarray(cavity["center"], float)
        half = np.asarray(cavity["half_extents"], float)
        floor, rim = center[2] - half[2], center[2] + half[2]
        if not (abs(float(p[0]) - center[0]) <= half[0] + tol
                and abs(float(p[1]) - center[1]) <= half[1] + tol
                and floor - tol <= underside <= rim + tol
                and float(ab[1][2]) > rim):
            return False
    _sz = getattr(support, "surface_z", None)
    if _sz is not None and abs(underside - float(_sz)) <= tol:
        return True
    # Contact path; raw handles resolve for MeasuredProps and framework props alike.
    m, d, pb = _raw_handles_of(prop)
    _, _, sb = _raw_handles_of(support)
    if m is None or d is None or pb < 0 or sb < 0:
        return False
    if sab is not None and underside < float(sab[0][2]) - tol:
        return False  # entirely below the support: touching its underside is not ON
    from robocommons.core import control
    from robocommons.core.stability import contact_between
    pg = control.body_geom_ids(m, pb)
    sg = control.body_geom_ids(m, sb)
    return contact_between(d, pg, sg)


def is_beside(prop, reference, *, factor: float = 2.0,
              z_tol: Optional[float] = None,
              direction: Optional[str] = None) -> bool:
    """Whether ``prop`` rests beside ``reference``.

    Both must rest on the same plane (collidable AABB bottoms within
    ``z_tol``, m) and their XY distance must be at most ``factor`` times the
    touching distance, the sum of their half-extents along the line between
    them. The default ``factor=2.0`` matches ``place_beside``'s
    ``one_footprint`` gap. ``z_tol=None`` uses half the shorter prop's
    height, which is less than any stacking step, so a stacked pair is never
    beside. For a welded reference (an embedded sink) the prop's bottom may
    be anywhere from the fixture's bottom to one fixture-height above its
    top, but a prop resting on top of the fixture is on it, not beside.

    ``direction`` additionally requires the prop to lie within ±45° of that
    direction from the reference. World tokens (``+x``, ``-y``, ...) use
    world axes; relative tokens (left, right, front, back, behind, forward)
    resolve in the robot's view through ``resolve_relative_direction``, as
    ``place_beside`` does, and read False when that frame cannot be
    observed. An unknown token is ignored. Returns False on any error."""
    try:
        # Same-plane gate on collidable AABBs (a render shell can hang cm below
        # its collider); falls back to the full AABB.
        # Fixes visual shells only; a real cm-scale collidable gap (a
        # round prop below a raised-base dish) still reads not beside, since
        # widening z_tol would break the stacking rejection.
        def _cab(x):
            for _nm in ("_aabb_collidable", "_aabb"):
                _fn = getattr(x, _nm, None)
                if callable(_fn):
                    try:
                        return _fn()
                    except Exception:
                        return None
            return None
        pab, rab = _cab(prop), _cab(reference)
        if pab is not None and rab is not None:
            tol = z_tol
            if tol is None:  # Half the shorter prop's height, not a flat literal
                tol = 0.5 * min(2.0 * float(getattr(x, "footprint_radius_z", 0.02) or 0.02)
                                for x in (prop, reference))
            if bool(getattr(reference, "is_welded", False)):
                # A welded fixture's underside is a frame fact, so require the
                # prop bottom in [bottom - tol, top + height + tol]: an embedded
                # sink's counter sits about one basin-height above its rim.
                # A prop on the floor next to the sink base still fails.
                rb, rt = float(rab[0][2]), float(rab[1][2])
                if not (rb - float(tol) <= float(pab[0][2])
                        <= rt + (rt - rb) + float(tol)):
                    return False
                # Resting on top, over the fixture's XY rect, is "on", not beside.
                pcx = (float(pab[0][0]) + float(pab[1][0])) / 2.0
                pcy = (float(pab[0][1]) + float(pab[1][1])) / 2.0
                # Inner rect (-tol): the rim band right beside still counts as beside.
                if (float(pab[0][2]) >= rt - float(tol)
                        and rab[0][0] + tol <= pcx <= rab[1][0] - tol
                        and rab[0][1] + tol <= pcy <= rab[1][1] - tol):
                    return False
            elif abs(float(pab[0][2]) - float(rab[0][2])) > float(tol):
                return False  # different resting planes (e.g. stacked)
        pp = np.asarray(prop.body.get_position(), float)[:2]
        if bool(getattr(reference, "is_welded", False)) and rab is not None:
            # A fixture's origin is a frame convention; use its AABB center,
            # as place_beside does.
            rp = np.array([(float(rab[0][0]) + float(rab[1][0])) / 2.0,
                           (float(rab[0][1]) + float(rab[1][1])) / 2.0])
        else:
            rp = np.asarray(reference.body.get_position(), float)[:2]
        # Touch distance along the actual prop-to-reference axis, as place_beside
        # seats, so an elongated prop is judged on the axis it was seated on.
        axis = pp - rp
        touching = (_half_extent_along(prop, axis)
                    + _half_extent_along(reference, axis))
        if touching <= 0.0:
            return False
        if float(np.hypot(*(pp - rp))) > float(factor) * touching:
            return False
        if direction:
            _tok = str(direction).strip().lower()
            if _tok in RELATIVE_TOKENS:
                # Resolve in the rig frame place_beside seats in. An
                # unobservable rig is False; never fall back to the world table.
                _m, _d, _ = _raw_handles_of(prop)
                vec, _ = resolve_relative_direction(
                    _tok, getattr(prop, "_env", None), model=_m, data=_d)
                if vec is None:
                    return False
            else:
                vec = _WORLD_DIRECTIONS.get(_tok)
            if vec is not None:
                d = pp - rp
                n = float(np.hypot(*d))
                if n <= 1e-9:
                    return False  # concentric — no direction satisfiable
                u = np.asarray(vec, float)[:2]
                if float(np.dot(d / n, u)) < 0.7071:  # outside the ±45° cone
                    return False
        return True
    except Exception:
        return False


def _support_xy_rect(support):
    """World-XY AABB of a support as ``(xmin, xmax, ymin, ymax)``, or None if unreadable.

    Per-axis on purpose: an isotropic ``footprint_radius`` applies the long axis
    to the short one, so ``is_on`` would pass well past a narrow counter's edge.
    For the same reason there is no radius fallback when no AABB is readable
    (a geomless body's radius is only the 0.02 m default)."""
    ab = _world_aabb(support)
    if ab is None:
        return None
    return (float(ab[0][0]), float(ab[1][0]),
            float(ab[0][1]), float(ab[1][1]))


def _world_aabb(obj):
    ab = getattr(obj, "_aabb", None)
    ab = ab() if callable(ab) else None
    if ab is not None:
        return ab
    with suppress(Exception):
        from robocommons.core import control as _ctl
        model, data, body_id = _raw_handles_of(obj)
        if model is not None and body_id >= 0:
            return _ctl.body_world_aabb(model, data, body_id)
    return None


# ── Inside a container ───────────────────────────────────────────────────────


def is_inside(prop, container, *, tol: float = 0.0) -> bool:
    """Whether ``prop`` lies in ``container``'s measured interior cavity.

    Box test: the prop's footprint circle must fit inside the cavity's XY
    extent (expanded by ``tol``, m) and its center must be within the
    cavity's height. A prop taller than the cavity (a potato in a frying pan)
    gets its half-height as extra vertical slack, so it may stick out above
    the rim. A prop that fails the box test still counts if its center is
    over the cavity, its underside is between floor and rim, and everything
    it touches is the container or is itself inside (a plate stacked on a cup
    in a sink). Each jointed child's own cavity is also tried (a prop in a
    smaller drawer).

    False when the container has no measured cavity. If measuring the cavity
    raises, the exception propagates, so a ``_success()`` check fails loudly
    instead of returning a false negative."""
    from robocommons.core.cavity import interior_cavity_of
    cavity = interior_cavity_of(container)
    if cavity is None:
        return False
    if _inside_cavity(prop, container, cavity, tol=tol):
        return True
    # interior_cavity_of picks the largest jointed child's cavity, so also check
    # each jointed child's own cavity (a prop in a smaller drawer).
    m, d, cb = _raw_handles_of(container)
    if m is None or d is None or cb < 0:
        return False
    from robocommons.core.cavity import (direct_jointed_children,
                                    measure_interior_cavity_raw)
    for b in direct_jointed_children(m, int(cb)):
        # Let a crashed read propagate, as the primary read does.
        child_cav = measure_interior_cavity_raw(m, d, int(b))
        if child_cav is not None and _inside_cavity(prop, container,
                                                    child_cav, tol=tol):
            return True
    return False


def _inside_cavity(prop, container, cavity, *, tol: float) -> bool:
    """``is_inside`` against one measured cavity: box test, then contact-grounded acceptance."""
    center = np.asarray(cavity["center"], dtype=float)
    half = np.asarray(cavity["half_extents"], dtype=float) + tol
    pos = np.asarray(prop.body.get_position(), dtype=float)
    r = float(getattr(prop, "footprint_radius", 0.0) or 0.0)
    d = np.abs(pos - center)
    # Vertical: a prop that fits the cavity depth needs its center within the
    # cavity's height (d[2] <= half_z). Only a prop taller than a shallow vessel
    # (potato in a pan) gets its half-height as slack; unconditional slack would
    # over-include offset-origin meshes.
    hz = float(getattr(prop, "footprint_radius_z", 0.0) or 0.0)
    z_slack = hz if hz > float(half[2]) else 0.0
    if bool(d[0] + r <= half[0] and d[1] + r <= half[1]
            and d[2] <= float(half[2]) + z_slack):
        return True
    # The box test is doubly conservative, so also accept a prop grounded in the
    # cavity (e.g. a plate stacked on a cup in the sink): center in-box,
    # underside within the mouth, and every contact partner is container
    # structure or itself inside.
    return _grounded_in_cavity(prop, container, center,
                               np.asarray(cavity["half_extents"], float),
                               depth=3, seen=None)


def _grounded_in_cavity(prop, container, center, half, *, depth, seen,
                        tol: float = 0.02) -> bool:
    """Whether ``prop`` is contact-grounded inside the cavity (see ``is_inside``).

    Touching welded geometry outside the cavity box, or a movable body that
    is not itself inside, rejects.

    ``depth`` 3 bounds the stacking chain; a 4-deep dish tower reads
    not-inside."""
    if depth <= 0:
        return False
    p = np.asarray(prop.body.get_position(), dtype=float)
    # Center test with no tol: an open door is container subtree, so the
    # contact loop below would accept a prop resting on it.
    # A center exactly on the box edge still reads inside (the <=);
    # the gap is 0 m wide.
    if (abs(p[0] - center[0]) > half[0]
            or abs(p[1] - center[1]) > half[1]):
        return False
    ab = getattr(prop, "_aabb", None)
    ab = ab() if callable(ab) else None
    underside = (float(ab[0][2]) if ab is not None
                 else float(p[2])
                 - float(getattr(prop, "footprint_radius_z", 0.0) or 0.0))
    floor = float(center[2]) - float(half[2])
    top = float(center[2]) + float(half[2])
    if not (floor - tol <= underside <= top + tol):
        # A rotated local AABB has empty corners; recheck with the exact AABB
        # before rejecting.
        m, d, pb = _raw_handles_of(prop)
        if m is None or d is None or pb < 0:
            return False
        from robocommons.core import control
        exact = control.body_world_aabb(m, d, pb, exact=True)
        if exact is None or not (floor - tol <= float(exact[0][2]) <= top + tol):
            return False
    m, d, pb = _raw_handles_of(prop)
    _, _, cb = _raw_handles_of(container)
    if m is None or d is None or pb < 0 or cb < 0:
        return False
    from robocommons.core import control
    pg = control.body_geom_ids(m, pb)
    cg = control.body_geom_ids(m, cb)
    seen = set(seen or ()) | {int(pb)}
    n_contact = 0
    for i in range(int(d.ncon)):
        c = d.contact[i]
        g1, g2 = int(c.geom1), int(c.geom2)
        if g1 in pg:
            og = g2
        elif g2 in pg:
            og = g1
        else:
            continue
        n_contact += 1
        if og in cg:
            continue  # the container's own subtree
        ob = int(m.geom_bodyid[og])
        cp = c.pos
        in_box = (abs(float(cp[0]) - center[0]) <= half[0] + tol
                  and abs(float(cp[1]) - center[1]) <= half[1] + tol
                  and abs(float(cp[2]) - center[2]) <= half[2] + tol)
        root = ob
        try:
            root = int(m.body_rootid[ob])
            welded = control._free_qpos_adr(m, root) is None
        except Exception:
            welded = False
        if welded:
            if not in_box:
                return False  # touching a fixture outside the cavity: spill-out
            continue  # basin structure / coincident welded duplicate export
        # Judge the contact's free-body root: a welded child's origin can sit
        # outside the cavity while its collider is inside.
        ob = root
        if ob in seen:
            continue  # mutual contact within the chain under evaluation
        try:
            from robocommons.core.measured_prop import MeasuredProp
            other = MeasuredProp(m, d, ob, env=getattr(prop, "_env", getattr(prop, "env", None)))
        except Exception:
            return False
        if not _grounded_or_boxed(other, container, depth - 1, seen | {ob}):
            return False
    return n_contact > 0


def _grounded_or_boxed(other, container, depth, seen) -> bool:
    """Whether ``other`` passes the box test or is itself contact-grounded.

    A sponge on the basin floor grounds the fork resting on it."""
    from robocommons.core.cavity import interior_cavity_of
    cavity = interior_cavity_of(container)
    if cavity is None:
        return False
    center = np.asarray(cavity["center"], dtype=float)
    half = np.asarray(cavity["half_extents"], dtype=float)
    pos = np.asarray(other.body.get_position(), dtype=float)
    r = float(getattr(other, "footprint_radius", 0.0) or 0.0)
    dd = np.abs(pos - center)
    hz = float(getattr(other, "footprint_radius_z", 0.0) or 0.0)
    z_slack = hz if hz > float(half[2]) else 0.0
    if bool(dd[0] + r <= half[0] and dd[1] + r <= half[1]
            and dd[2] <= float(half[2]) + z_slack):
        return True
    return _grounded_in_cavity(other, container, center, half,
                               depth=depth, seen=seen)


# ── Joint state, reset position and robot contact ────────────────────────────


def is_at_state(prop, state=1.0, *, tol: float = 0.15) -> bool:
    """Whether the prop's joints are at ``state``; the check for ``set_state``.

    ``state`` is a fraction of each joint's range in [0, 1], applied to every
    limited hinge or slide joint in the prop's subtree; a dict maps joint
    names (suffix match, as in ``set_state``) to fractions. Each must be
    within ``tol``. False when the prop has no limited joints, or when a
    joint without a range has moved from its rest position
    (``_displaced_unranged_joints``)."""
    read = getattr(prop, "get_state", None)
    cur = read() if callable(read) else {}
    if not cur:
        return False
    if _displaced_unranged_joints(prop, tol):
        return False  # configuration cannot be verified
    if isinstance(state, dict):
        for key, val in state.items():
            k = str(key)
            match = ([n for n in cur
                      if n == k or n.endswith("/" + k) or n.endswith("_" + k)]
                     or [n for n in cur if n.endswith(k)])
            if not match or any(abs(cur[m] - float(val)) > tol for m in match):
                return False
        return True
    v = float(state)
    return all(abs(f - v) <= tol for f in cur.values())


def _displaced_unranged_joints(prop, tol: float) -> list:
    """Names of range-less subtree hinge/slide joints displaced from ``qpos0``.

    ``get_state`` reports only ranged joints, so a state verdict cannot see
    these (an unlimited door hinge open 150 deg would read closed). ``tol`` is a
    fraction of the span: 2*pi rad for a range-less hinge, zero for a slide, so
    any slide displacement counts.

    A free hinge ajar by less than tol*2pi (54 deg at the default
    tol) still reads at-state; give the joint a compiled range to fix it.
    """
    joints = getattr(prop, "_articulated_joints", None)
    m, d = getattr(prop, "model", None), getattr(prop, "data", None)
    if not callable(joints) or m is None or d is None:
        return []
    import mujoco
    hinge = int(mujoco.mjtJoint.mjJNT_HINGE)
    out = []
    for name, jid, qadr, rng in joints():
        if rng is not None:
            continue
        span = 2.0 * np.pi if int(m.jnt_type[jid]) == hinge else 0.0
        if abs(float(d.qpos[qadr]) - float(m.qpos0[qadr])) > tol * span:
            out.append(name)
    return out


def is_in_place(prop, *, tol=None) -> bool:
    """Whether the prop is still near its episode-reset XY.

    ``tol`` is in meters and defaults to half the prop's footprint radius.
    False when no reset position was captured, or when ``tol`` is not given
    and the prop has no footprint radius."""
    from robocommons.core.placement_ops._shared import episode_t0_position_of
    initial = episode_t0_position_of(prop)
    radius = float(getattr(prop, "footprint_radius", 0.0) or 0.0)
    if initial is None or (tol is None and radius <= 0.0):
        return False
    allowed = float(tol) if tol is not None else radius / 2.0
    live = np.asarray(prop.body.get_position(), dtype=float)
    return bool(np.linalg.norm(live[:2] - np.asarray(initial)[:2]) <= allowed)


def part_in_robot_contact(prop, *, semantic_geom_name: str) -> bool:
    """Whether the prop's geom named ``semantic_geom_name`` touches the robot.

    The robot is the body subtree at the env's robot base, else the root of
    the actuated kinematic tree. Raises ``PrimitiveResolutionError`` when the
    prop has no MuJoCo handles, the geom is unknown or not part of the prop,
    or no robot base can be found.
    """
    import mujoco

    from robocommons.core import control
    from robocommons.core.scene_context import actuated_tree_root
    from robocommons.core.stability import contact_between

    model, data, prop_body = _raw_handles_of(prop)
    if model is None or data is None or prop_body < 0:
        raise PrimitiveResolutionError("part contact requires live MuJoCo handles")
    geom = mujoco.mj_name2id(
        model, mujoco.mjtObj.mjOBJ_GEOM, str(semantic_geom_name))
    if geom < 0:
        raise PrimitiveResolutionError(
            f"unknown semantic_geom_name {semantic_geom_name!r}")
    prop_bodies = set(control._subtree_body_ids(model, prop_body))
    if int(model.geom_bodyid[geom]) not in prop_bodies:
        raise PrimitiveResolutionError(
            f"geom {semantic_geom_name!r} is not part of body {prop_body}")
    env = getattr(prop, "_env", None)
    base = getattr(env, "_robot_base_body_id", None)
    if base is None and env is not None:
        with suppress(AttributeError, TypeError, ValueError):
            from robocommons.core.framework import active_framework
            base = active_framework().robot_base_body_id(env)
    if base is None:
        base = actuated_tree_root(model)
    if base is None:
        raise PrimitiveResolutionError("robot base is not uniquely measurable")
    return contact_between(
        data, {int(geom)}, control.body_geom_ids(model, int(base)))


# ── Orientation checks ───────────────────────────────────────────────────────


def is_oriented(prop, target, *, tol_deg=None) -> bool:
    """Whether the prop is in the stable pose that ``target`` resolves to.

    The check for :func:`place_oriented`. ``target`` is resolved by
    :func:`resolve_orientation` relative to the episode-reset orientation.
    Compares up axes (``stability.tilt_deg``), so yaw is ignored and q and
    -q count as the same orientation. The tolerance
    is half the resolved pose's up-axis separation from its nearest census
    neighbor, so adjacent stable poses stay distinct, capped at
    ``stability.TILT_TOL_DEG`` or ``tol_deg`` if larger. False when the
    census has no pose for ``target``."""
    from robocommons.core import stability
    try:
        q, sep = resolve_orientation(
            _orientation_refs(prop), _episode_ref_quat_of(prop), target)
    except (PrimitiveResolutionError, PlacementSamplingError):
        return False
    tilt = stability.tilt_deg(prop.body.get_quaternion(), [q])
    if tilt is None:
        return False
    base = max(stability.TILT_TOL_DEG, float(tol_deg or 0.0))
    return bool(tilt <= min(sep / 2.0, base))


def is_rotated(prop, degrees, *, tol_deg=None, signed: bool = False) -> bool:
    """Whether the prop is turned ``degrees`` about world z from its reset orientation.

    The check for :func:`place_rotated`; positive is counterclockwise seen
    from above. The prop must still be upright relative to the reference
    (tilt within ``stability.TILT_TOL_DEG``), so a flipped prop never counts
    as rotated, and the relative rotation must be a yaw. ``signed=False``
    (default) accepts ±``degrees``; pass ``signed=True`` when the direction
    matters. Tolerance is ``TILT_TOL_DEG``, or ``tol_deg`` if larger."""
    from robocommons.core import stability
    from robocommons.core.placement_sampling import _quat_yaw
    ref = _episode_ref_quat_of(prop)
    live = tuple(float(v) for v in prop.body.get_quaternion())
    tilt = stability.tilt_deg(live, [ref])
    if tilt is None or tilt > stability.TILT_TOL_DEG:
        return False  # tilted/flipped — not a yaw rotation
    q_rel = Quaternion(*live) * Quaternion(*ref).inverse
    yaw = _quat_yaw(tuple(float(v) for v in q_rel.elements))
    if yaw is None:
        return False
    yaw_deg = float(np.degrees(yaw))
    tol = max(stability.TILT_TOL_DEG, float(tol_deg or 0.0))

    def _circ(a: float, b: float) -> float:
        return abs((a - b + 180.0) % 360.0 - 180.0)

    want = float(degrees)
    return bool(_circ(yaw_deg, want) <= tol
                or (not signed and _circ(yaw_deg, -want) <= tol))


# ── Resolving an orientation to a stable pose ────────────────────────────────


#: Orientation tokens ``resolve_orientation`` understands; each resolves to a
#: measured stable pose of the specific prop, never a fixed quat.
ORIENTATION_TOKENS = frozenset({"upside_down", "on_side"})


def resolve_orientation(poses, spawn_quat, target, *, fidelity: bool = True):
    """Resolve an orientation request to one of this prop's measured stable poses.

    ``poses`` is the stable-pose census (dicts with ``"quat"``, or wxyz
    4-sequences); an empty census falls back to ``spawn_quat`` alone. Poses
    are compared by their body-up axis (``stability._up_in_body``) relative
    to ``spawn_quat``'s. No MuJoCo calls.

    - ``"upside_down"``: the census pose whose up axis is most opposite the
      reference's; it must actually point down (dot < 0).
    - ``"on_side"``: the pose nearest 90° from up, accepted only if it is
      within half the census's smallest pairwise up-axis separation of 90°.
    - a wxyz quaternion: the census pose with the nearest up axis. With
      ``fidelity=True``, raises ``PlacementSamplingError`` if that pose is
      farther from the request than ``min(sep / 2, TILT_TOL_DEG)``, so a
      requested 180° flip cannot quietly become a 90° side pose; callers then
      probe the requested pose in simulation. ``fidelity=False`` always snaps
      to the nearest.

    Returns ``(quat_wxyz, sep_deg)``: the chosen census quaternion and the
    up-axis angle from it to the nearest other census pose (180.0 for a
    one-pose census). Raises ``PrimitiveResolutionError`` for an unknown
    token or a quaternion without 4 elements, and ``PlacementSamplingError``
    when the census has no pose matching the request. Rotation about the
    vertical is not distinguished; use ``place_rotated`` for yaw."""
    from robocommons.core import stability

    quats = _census_quats(poses, spawn_quat)
    u0 = stability._up_in_body(spawn_quat)
    ups = [stability._up_in_body(q) for q in quats]
    dots = [float(np.clip(np.dot(u, u0), -1.0, 1.0)) for u in ups]
    angs = [float(np.degrees(np.arccos(d))) for d in dots]

    req_up = None
    if isinstance(target, str):
        token = _norm_orientation_token(target)
        if token not in ORIENTATION_TOKENS:
            raise PrimitiveResolutionError(
                f"unknown orientation token {target!r}; known tokens: "
                f"{sorted(ORIENTATION_TOKENS)}, or pass an explicit selector "
                f"quat (snapped to the measured census)")
        if token == "upside_down":
            i = int(np.argmin(dots))
            if dots[i] >= 0.0:
                raise PlacementSamplingError(
                    f"no inverted stable pose in this prop's measured census "
                    f"(min up-axis dot {dots[i]:+.3f} >= 0, census size "
                    f"{len(quats)}) — cannot seat 'upside_down' stably "
                    f"(identity-only fallback census?)")
        else:  # on_side
            i = int(np.argmin([abs(a - 90.0) for a in angs]))
            sep_min = 180.0 if len(ups) > 1 else 0.0
            for a_i in range(len(ups)):
                for b_i in range(a_i + 1, len(ups)):
                    d = float(np.clip(np.dot(ups[a_i], ups[b_i]), -1.0, 1.0))
                    sep_min = min(sep_min, float(np.degrees(np.arccos(d))))
            if not abs(angs[i] - 90.0) < sep_min / 2.0:
                raise PlacementSamplingError(
                    f"no sideways stable pose in this prop's measured census "
                    f"(nearest-to-horizontal pose is {angs[i]:.1f}° from up, "
                    f"census min separation {sep_min:.1f}°) — cannot seat "
                    f"'on_side' stably")
    else:
        tq = tuple(float(v) for v in target)
        if len(tq) != 4:
            raise PrimitiveResolutionError(
                f"orientation selector must be a token or a 4-element "
                f"wxyz quat, got {target!r}")
        ut = stability._up_in_body(tq)
        req_up = ut
        i = int(np.argmax([float(np.clip(np.dot(u, ut), -1.0, 1.0))
                           for u in ups]))

    sep = 180.0
    for j, u in enumerate(ups):
        if j == i:
            continue
        d = float(np.clip(np.dot(ups[i], u), -1.0, 1.0))
        sep = min(sep, float(np.degrees(np.arccos(d))))
    if fidelity and req_up is not None:
        # The chosen census pose must match the request within is_oriented's
        # tolerance, min(sep/2, TILT_TOL_DEG).
        ang_sel = float(np.degrees(np.arccos(
            np.clip(np.dot(ups[i], req_up), -1.0, 1.0))))
        tol = min(sep / 2.0, stability.TILT_TOL_DEG)
        if ang_sel > tol:
            req_angs = [float(np.degrees(np.arccos(
                np.clip(np.dot(u, req_up), -1.0, 1.0)))) for u in ups]
            hint = ""
            if all(abs(a - 90.0) <= stability.TILT_TOL_DEG
                   for a in req_angs):
                hint = (" — all census up-axes are ~90° from the request; a "
                        "body-frame axis mistake (y-up mesh authored as "
                        "z-up?) produces exactly this signature")
            raise PlacementSamplingError(
                f"requested up-axis is {ang_sel:.1f}° from the nearest "
                f"measured stable pose (derived tolerance {tol:.1f}° = "
                f"min(census_sep {sep:.1f}°/2, TILT_TOL "
                f"{stability.TILT_TOL_DEG:.1f}°)); census up-angles from "
                f"request: "
                f"[{', '.join(format(a, '.1f') for a in req_angs)}] — the "
                f"requested quat is not a measured stable pose of this "
                f"prop; probing it live next{hint}")
    return quats[i], float(sep)


def _norm_orientation_token(target) -> str:
    return str(target).strip().lower().replace("-", "_").replace(" ", "_")


def _census_quats(poses, spawn_quat) -> list:
    """Normalize a stable-orientation census (dicts or 4-seqs) to quat tuples;
    fall back to the spawn quat alone."""
    quats = []
    for entry in poses or ():
        q = entry.get("quat") if isinstance(entry, dict) else entry
        if q is not None and len(q) == 4:
            quats.append(tuple(float(v) for v in q))
    return quats or [tuple(float(v) for v in spawn_quat)]


def _orientation_refs(prop) -> list:
    """Stable orientations for resolution: the analytic census plus measured rest poses.

    The same union ``is_stably_settled`` uses, so seat verbs and checks agree."""
    from robocommons.core import stability
    refs = list(getattr(prop, "stable_orientations", None) or [])
    for quat in getattr(prop, "_measured_rest_quats", None) or []:
        tilt = stability.tilt_deg(quat, refs)
        # Contact jitter around one rest pose is not a new orientation family.
        # Counting it twice halves is_oriented's separation below that same jitter.
        if tilt is None or tilt > stability.TILT_TOL_DEG:
            refs.append(quat)
    return refs


def nearest_stable_quat(prop):
    """The census quaternion nearest the prop's current up axis, for seat verbs to snap to.

    None when the current pose is already within ``TILT_TOL_DEG`` of a census
    pose (keep it, yaw included) or the census is empty or unreadable (seat
    as is). ``stack_on`` and ``place_beside`` use this because a prop seated
    in a leftover tilt from scattering can make a stack collapse."""
    from robocommons.core import stability
    refs = _orientation_refs(prop)
    if not refs:
        return None
    try:
        cur = tuple(float(v) for v in np.asarray(
            prop.body.get_quaternion(), float))
        t = stability.tilt_deg(cur, refs)
        if t is None or t <= stability.TILT_TOL_DEG:
            return None
        # fidelity=False: this function snaps to nearest, and only runs past
        # TILT_TOL, exactly where the guard would raise.
        q, _ = resolve_orientation(refs, _spawn_quat_of(prop), cur,
                                   fidelity=False)
        return q
    except Exception:
        return None


def _spawn_quat_of(prop) -> tuple:
    q = getattr(prop, "spawn_quat", None)
    return (tuple(float(v) for v in q) if q is not None
            else (1.0, 0.0, 0.0, 0.0))


def _episode_ref_quat_of(prop) -> tuple:
    """Baseline for orientation checks: the episode-reset quat if captured, else the spawn quat.

    The initial draw can re-yaw props, so compiled qpos0 is the wrong baseline."""
    from robocommons.core.placement_ops._shared import episode_t0_quat_of
    q = episode_t0_quat_of(prop)
    return q if q is not None else _spawn_quat_of(prop)


# ── Orientation verbs ────────────────────────────────────────────────────────


def place_flat(prop, surface, *, position=None, settle: bool = True) -> None:
    """Seat ``prop`` on ``surface`` in its flattest stable pose.

    For assets whose spawn pose is a storage pose (a slice upright in a slot)
    rather than lying flat. Picks the census pose with the lowest collidable
    AABB height, without stepping physics. ``position`` is an XY; None keeps
    the current XY. Raises ``PrimitiveResolutionError`` for a welded prop or
    when no pose can be measured.
    """
    import mujoco

    from robocommons.core import control

    m, d, bid = _raw_handles_of(prop)
    adr = control._free_qpos_adr(m, bid) if m is not None and bid >= 0 else None
    refs = _census_quats(_orientation_refs(prop), _spawn_quat_of(prop))
    if adr is None or not refs:
        raise PrimitiveResolutionError(
            "place_flat requires a movable prop with measured stable orientations")
    qpos, qvel = np.array(d.qpos, float), np.array(d.qvel, float)
    scored = []
    try:
        for i, quat in enumerate(refs):
            d.qpos[adr + 3:adr + 7] = np.asarray(quat, float)
            mujoco.mj_forward(m, d)
            ab = (prop._aabb_collidable()
                  if hasattr(prop, "_aabb_collidable") else None)
            if ab is not None:
                scored.append((float(ab[1][2] - ab[0][2]), i, tuple(quat)))
    finally:
        d.qpos[:], d.qvel[:] = qpos, qvel
        mujoco.mj_forward(m, d)
    if not scored:
        raise PrimitiveResolutionError(
            "place_flat could not measure a collidable AABB for any stable pose")
    height, _, quat = min(scored)
    _phys_log(f"[physics][place_flat] {type(prop).__name__} "
              f"height={height:.4f}m quat={tuple(round(v, 4) for v in quat)}")
    if position is None:
        current = prop.body.get_position()
        position = (float(current[0]), float(current[1]))
    place_on(prop, surface, position=position, quat=quat, settle=settle)


def place_oriented(prop, surface, orientation, *, settle: bool = True) -> None:
    """Seat ``prop`` on ``surface`` upside down, on its side, or in a given stable orientation.

    ``orientation`` is ``'upside_down'``, ``'on_side'`` or a wxyz
    quaternion. :func:`resolve_orientation` maps it to a measured stable
    pose, relative to the episode-reset orientation (else ``spawn_quat``), as
    :func:`is_oriented` checks it. ``place_on(quat=...)``
    then seats it at the current XY. If the census has no matching pose,
    candidate flips are settled in the live scene, poses that come to rest
    are added to the census, and resolution runs once more. Raises
    ``PlacementSamplingError`` if that also fails, which means the search
    found no such pose, not that the task is impossible."""
    reference = _episode_ref_quat_of(prop)
    try:
        q, _ = resolve_orientation(_orientation_refs(prop), reference,
                                   orientation)
    except PlacementSamplingError as analytic:
        promoted, best_dot = _probe_stable_orientation(
            prop, _orientation_hypotheses(orientation, reference), reference)
        try:
            q, _ = resolve_orientation(_orientation_refs(prop), reference,
                                       orientation)
        except PlacementSamplingError:
            raise PlacementSamplingError(
                f"{analytic} — and the empirical settle probe agreed: "
                f"{len(promoted)} new measured rest pose(s) promoted, none "
                f"matching the request (best up-axis dot vs episode reference "
                f"{'n/a' if best_dot is None else format(best_dot, '+.3f')})"
            ) from analytic
        _phys_log(
            f"[physics][place_oriented] {type(prop).__name__} census hole — "
            f"empirical probe promoted {len(promoted)} measured rest pose(s)")
    _phys_log(
        f"[physics][place_oriented] {type(prop).__name__} "
        f"orientation={orientation!r} -> census quat "
        f"{tuple(round(float(v), 4) for v in q)}")
    # Orientation constrains no position; keep the current XY.
    _cur = prop.body.get_position()
    place_on(prop, surface, position=(float(_cur[0]), float(_cur[1])),
             quat=tuple(q), settle=settle)


def place_rotated(prop, surface, degrees, *, settle: bool = True) -> None:
    """Seat ``prop`` on ``surface`` turned ``degrees`` about world z from its reset orientation.

    Positive is counterclockwise seen from above. The reference is the
    episode-reset quaternion when captured, else ``spawn_quat``, the same one
    :func:`is_rotated` checks against. Yaw keeps the up axis, so the pose
    stays stable without a census lookup. Keeps the current XY."""
    ref = _episode_ref_quat_of(prop)
    q = (Quaternion(axis=(0.0, 0.0, 1.0), degrees=float(degrees))
         * Quaternion(*ref))
    _phys_log(
        f"[physics][place_rotated] {type(prop).__name__} "
        f"degrees={float(degrees):+.1f} about world z (ref=episode-t0)")
    # Yaw constrains no position; keep the current XY.
    _cur = prop.body.get_position()
    place_on(prop, surface, position=(float(_cur[0]), float(_cur[1])),
             quat=tuple(float(v) for v in q.elements), settle=settle)


def jitter_pose(prop, rng, frac: float = 0.5, yaw: bool = False,
                surface=None, *, settle: bool = True) -> None:
    """Move ``prop`` by a seeded random offset, to randomize an initial layout.

    The XY offset is uniform within ±``frac`` × ``footprint_radius`` on each
    axis; ``frac=0`` keeps XY. ``yaw=True`` also draws a uniform yaw about
    world z; ``yaw=False`` keeps orientation. All randomness comes from
    ``rng`` (a numpy random generator). With ``surface``, the prop is
    re-seated by ``place_on`` with an explicit position and quaternion (so a
    prop already resting there still moves), which clamps it into the free
    region; without, the pose is set directly and the prop settled."""
    # A re-draw invalidates the episode-t0 baseline; the closing quiesce re-captures it.
    from robocommons.core.placement_ops._shared import invalidate_episode_t0
    invalidate_episode_t0([prop])
    fp = float(getattr(prop, "footprint_radius", 0.0) or 0.0)
    _cur = prop.body.get_position()
    dx = dy = 0.0
    if float(frac) > 0.0 and fp > 0.0:
        d = rng.uniform(-1.0, 1.0, 2) * float(frac) * fp
        dx, dy = float(d[0]), float(d[1])
    x, y = float(_cur[0]) + dx, float(_cur[1]) + dy
    q = Quaternion(np.asarray(prop.body.get_quaternion(), float))
    if yaw:
        q = Quaternion(axis=(0.0, 0.0, 1.0),
                       degrees=float(rng.uniform(0.0, 360.0))) * q
    _phys_log(f"[physics][jitter_pose] {type(prop).__name__} "
              f"frac={float(frac):.2f} yaw={bool(yaw)} "
              f"dxy=({dx:+.3f},{dy:+.3f})")
    if surface is not None:
        # place_on clamps XY into the free region, keeping the jitter in the workspace.
        place_on(prop, surface, position=(x, y),
                 quat=tuple(float(v) for v in q.elements), settle=settle)
    else:
        prop.set_pose(position=np.array([x, y, float(_cur[2])]),
                      quat=np.asarray(q.elements, float))
        if settle and hasattr(prop, "settle_until_static"):
            prop.settle_until_static()


def _orientation_hypotheses(target, reference_quat) -> list:
    """Candidate quats for an orientation request, composed on ``reference_quat``.

    180° about body x/y for 'upside_down', ±90° for 'on_side'; an explicit
    4-element quat proposes itself. Proposals only: the settle probe decides."""
    if not isinstance(target, str):
        with suppress(TypeError, ValueError):
            if len(target) == 4:
                return [tuple(float(v) for v in target)]
        return []
    token = _norm_orientation_token(target)
    if token == "upside_down":
        rolls = [(180.0, (1, 0, 0)), (180.0, (0, 1, 0))]
    elif token == "on_side":
        rolls = [(90.0, (1, 0, 0)), (-90.0, (1, 0, 0)),
                 (90.0, (0, 1, 0)), (-90.0, (0, 1, 0))]
    else:
        return []
    sq = Quaternion(*(float(v) for v in reference_quat))
    out = []
    for deg, ax in rolls:
        q = Quaternion(axis=ax, degrees=deg) * sq
        out.append((float(q.w), float(q.x), float(q.y), float(q.z)))
    return out


def _probe_stable_orientation(prop, candidates, reference_quat) -> tuple:
    """Settle-probe candidate quats; the simulator, not the analytic census, decides.

    Each candidate is lifted by the prop's z-extent, posed, settled and
    measured. A pose that rests (static, in contact) and is new by up-axis is
    added to the census cache or ``_measured_rest_quats``. qpos/qvel are
    restored after each candidate. Returns ``(promoted_entries, best_up_dot)``."""
    import mujoco

    from robocommons.core import control, stability

    m, d, bid = _raw_handles_of(prop)
    best_dot = None
    if m is None or d is None or bid < 0:
        return [], best_dot
    adr = control._free_qpos_adr(m, bid)
    dof = control._free_dofadr(m, bid)
    if adr is None or dof is None:
        return [], best_dot  # welded body — cannot be reoriented
    reference = tuple(float(v) for v in reference_quat)
    u0 = stability._up_in_body(reference)
    ref_ups = [stability._up_in_body(q)
               for q in _census_quats(_orientation_refs(prop), reference)]
    snap_qpos = np.array(d.qpos, float)
    snap_qvel = np.array(d.qvel, float)
    pos0 = np.array(d.qpos[adr:adr + 3], float)
    zext = 0.1  # floor for a degenerate AABB read; measured extent below
    with suppress(Exception):
        from robocommons.core.placement_sampling import _prop_world_aabb
        bb = _prop_world_aabb(prop)
        if bb is not None:
            zext = max(zext, float(bb[1][2] - bb[0][2]))
    gids = control.body_geom_ids(m, bid)
    promoted = []
    # A perfectly balanced unstable pose never moves, so tilt each candidate by
    # half the jitter tolerance: a stable pose recovers, an unstable one diverges.
    pert = Quaternion(axis=(1.0, 0.0, 0.0),
                      degrees=0.5 * stability.TILT_TOL_DEG)
    for cand in candidates or ():
        qc = pert * Quaternion(*(float(v) for v in cand))
        d.qpos[adr:adr + 3] = pos0 + np.array([0.0, 0.0, zext])
        d.qpos[adr + 3:adr + 7] = [qc.w, qc.x, qc.y, qc.z]
        d.qvel[dof:dof + 6] = 0.0
        mujoco.mj_forward(m, d)
        # Not settle_until_static: its rest adoption would freeze a slowly
        # diverging pose. Let instability show, then re-check.
        rested = False
        run = 0
        for _ in range(800):
            mujoco.mj_step(m, d)
            if float(np.linalg.norm(d.qvel[dof:dof + 6])) < 1e-3:
                run += 1
                if run >= 5:
                    rested = True
                    break
            else:
                run = 0
        if rested:
            for _ in range(100):  # divergence re-check: momentary quiet ≠ rest
                mujoco.mj_step(m, d)
            rested = float(np.linalg.norm(d.qvel[dof:dof + 6])) < 1e-2
        rest = tuple(float(v) for v in d.xquat[bid])
        contact = any(int(d.contact[k].geom1) in gids
                      or int(d.contact[k].geom2) in gids
                      for k in range(int(d.ncon)))
        u = stability._up_in_body(rest)
        dot = float(np.clip(np.dot(u, u0), -1.0, 1.0))
        best_dot = dot if best_dot is None else min(best_dot, dot)
        if rested and contact:
            is_new = all(
                float(np.degrees(np.arccos(
                    np.clip(np.dot(u, ru), -1.0, 1.0))))
                > stability.TILT_TOL_DEG for ru in ref_ups)
            if is_new:
                promoted.append({"quat": rest, "probability": 1.0,
                                 "source": "measured_settle",
                                 "probability_scope": "selection_weight"})
                ref_ups.append(u)
        d.qpos[:] = snap_qpos
        d.qvel[:] = snap_qvel
        mujoco.mj_forward(m, d)
    if promoted:
        # Store each pose once (a duplicate zeroes is_oriented's tolerance): in
        # the shared census cache if the body has one, else _measured_rest_quats.
        in_cache = False
        with suppress(Exception):
            from robocommons.core.measured_prop import _STABLE_POSE_CACHE
            lst = _STABLE_POSE_CACHE.setdefault(m, {}).get(bid)
            if lst is not None:
                lst.extend(dict(e) for e in promoted)
                in_cache = True
        mr = getattr(prop, "_measured_rest_quats", None)
        if not in_cache and isinstance(mr, list):
            seen = [tuple(x) for x in mr]
            for e in promoted:
                if len(mr) < 8 and tuple(e["quat"]) not in seen:
                    mr.append(tuple(e["quat"]))
    return promoted, best_dot


# ── Fallen-prop re-seat and placement flags ──────────────────────────────────


def _reseat_if_fallen(prop, *, attempts: int = 2, tilt_deg: float = 45.0,
                      z_drop: float = 0.3) -> int:
    """Re-seat a prop that toppled or fell during settle; return the extra settle steps.

    Fallen means tilted more than ``tilt_deg`` from the recorded seat quat, or z
    more than ``z_drop`` below the recorded seat. The first attempt re-seats at
    the recorded pose (the teleport zeroes qvel); later attempts sample a fresh
    XY. Uses only the slots ``place_on`` recorded; returns 0 when they are
    absent or the prop never fell."""
    q = getattr(prop, "_placed_quat", None)
    xy = getattr(prop, "_placed_xy", None)
    z = getattr(prop, "_placed_z", None)
    if q is None or xy is None or z is None:
        return 0
    from robocommons.core import stability
    steps = 0

    def _fallen() -> bool:
        try:
            tilt = stability.tilt_deg(prop.body.get_quaternion(), [tuple(q)])
            drop = float(z) - float(prop.body.get_position()[2])
            return bool(tilt > float(tilt_deg) or drop > float(z_drop))
        except Exception:
            return False

    for attempt in range(int(attempts)):
        if not _fallen():
            _forget_placement_flag(prop, "fallen_after_reseat")
            return steps
        target = np.array([float(xy[0]), float(xy[1]), float(z)])
        if attempt > 0:
            env = getattr(prop, "_env", None)
            surface = getattr(prop, "_support_surface", None)
            if (env is not None and surface is not None
                    and hasattr(env, "sample_placement_poses")):
                with suppress(Exception):
                    occ = _occupied_seed([prop], surface, env)
                    pose = env.sample_placement_poses(
                        surface, [prop], occupied=occ or None,
                        rng=getattr(env, "np_random", None))[0]
                    target = np.array([float(pose[0]), float(pose[1]),
                                       float(z)])
                    prop._placed_xy = (float(pose[0]), float(pose[1]))
                    xy = prop._placed_xy
        _phys_log(
            f"[physics][place_on][reseat] {type(prop).__name__} fell "
            f"(attempt {attempt + 1}/{attempts}) → re-seat at "
            f"[{target[0]:+.3f},{target[1]:+.3f},{target[2]:+.3f}]")
        prop.set_pose(position=target, quat=np.asarray(q, float))
        if hasattr(prop, "settle_until_static"):
            steps += int(prop.settle_until_static() or 0)
    if _fallen():
        _phys_log(
            f"[physics][place_on][reseat] EXHAUSTED — {type(prop).__name__} "
            f"remains fallen; goal audit will flag it")
        _mark_placement_flag(prop, "fallen_after_reseat")
    else:
        _forget_placement_flag(prop, "fallen_after_reseat")
    return steps


# Flags keyed by native body, like cavity._LAST_CAVITY: the snapshot census
# re-wraps bodies, so wrapper-only flags would be lost.
# Process-lifetime dict; move onto the scene session if models churn.
_FLAGS_BY_BODY: dict = {}


def _flag_key(prop):
    with suppress(Exception):
        from robocommons.core.cavity import _model_fingerprint
        m, _, b = _raw_handles_of(prop)
        if m is not None and b is not None and int(b) >= 0:
            return (id(m), int(b), _model_fingerprint(m))
    return None


def placement_flags_of(prop) -> list:
    """Wrapper flags plus any recorded for the same native body."""
    flags = list(getattr(prop, "_placement_flags", None) or [])
    return flags + [f for f in _FLAGS_BY_BODY.get(_flag_key(prop), ())
                    if f not in flags]


def _mark_placement_flag(prop, flag: str) -> None:
    """Record a placement verdict on the prop so the validation probe reports it."""
    with suppress(Exception):
        flags = getattr(prop, "_placement_flags", None)
        if flags is None:
            flags = []
            prop._placement_flags = flags
        if flag not in flags:
            flags.append(flag)
        key = _flag_key(prop)
        if key is not None and flag not in _FLAGS_BY_BODY.setdefault(key, []):
            _FLAGS_BY_BODY[key].append(flag)


def _forget_placement_flag(prop, flag: str) -> None:
    with suppress(ValueError, AttributeError, TypeError):
        if flag in (getattr(prop, "_placement_flags", None) or []):
            prop._placement_flags.remove(flag)
        _FLAGS_BY_BODY.get(_flag_key(prop), []).remove(flag)
