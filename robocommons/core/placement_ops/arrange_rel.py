"""Relational placement verbs for placing one prop relative to another.

Provides the three single-prop spatial relations used by compiled layouts and
authored reset hooks, built on measured bounding boxes, cavities, and support
settlement:

- :func:`place_inside`: seat a prop on the measured interior floor of a
  container cavity (verifying an open aperture mouth, clamping inset XY, and
  settling inside the cavity).
- :func:`stack_on`: seat a prop directly atop another prop's measured top
  surface with stable orientation and penetration-free vertical clearance.
- :func:`place_beside`: seat a prop on a shared support surface offset from a
  reference prop along a world or frame-relative direction token and gap.

Low-level clamping (:func:`_clamp_into_cavity`) and raw MuJoCo handle reads
delegate to ``core.cavity``, ``core.direction_semantics``, and
``placement_ops._shared``.
"""
from __future__ import annotations

from contextlib import suppress

import numpy as np

from robocommons.core.direction_semantics import (
    PLANAR_RELATIVE_TOKENS,
    RELATIVE_TOKENS,
    resolve_relative_direction,
)
from robocommons.core.errors import PrimitiveResolutionError
from robocommons.core.measured_prop import _gap_from_touching, _half_extent_along


# _phys_log is an env-gated trace print; it never affects poses.
from robocommons.core.placement_ops._shared import (
    _WORLD_DIRECTIONS,
    _phys_log,
    _raw_handles_of,
    record_placement,
    support_props,
)
from robocommons.core.placement_ops.layout import _lift_out_of_penetration
from robocommons.core.placement_ops.predicates import (
    _mark_placement_flag,
    is_inside,
    nearest_stable_quat,
)


def _clamp_into_cavity(xy, region, inset):
    """Clamp ``xy`` into a cavity rect, each axis inset by ``min(inset, half-width)``.

    Unlike clamp_xy_into_region, an axis the footprint (nearly) fills clamps to
    the cavity center instead of disabling the clamp on both axes. For cavity
    callers only."""
    out = []
    for i in (0, 1):
        lo, hi = float(region[i][0]), float(region[i][1])
        r = min(float(inset), max((hi - lo) / 2.0, 0.0))
        out.append(min(max(float(xy[i]), lo + r), hi - r))
    return out[0], out[1]


def place_inside(prop, container, *, position=None,
                 settle: bool = True) -> None:
    """Place ``prop`` on the floor of ``container``'s measured interior cavity and settle.

    The cavity is ``cavity.interior_cavity_of`` at the container's current
    pose. ``position`` is an XY on the cavity floor, clamped into the cavity
    (``scatter_in`` passes one). Without it the prop goes to the cavity
    center, or, when the cavity already holds props, to the grid point
    farthest from them. A prop too big for the cavity is still seated and
    logged as ``FIT_FAIL``; physics decides. A prop that settles outside is
    re-seated once, then flagged ``escaped_cavity``.

    Raises ``PrimitiveResolutionError`` when the container has no measured
    cavity, or when no opening admits the prop at the current joint state
    (the message names the ``set_state`` value that opens it, if any)."""
    from robocommons.core.cavity import interior_cavity_of
    cavity = interior_cavity_of(container)
    if cavity is None:
        # Missing geometry is an evidence gap, not permission to change the goal.
        from robocommons.core.cavity import cavity_absence_detail
        _, _why = cavity_absence_detail(container)
        raise PrimitiveResolutionError(
            f"{type(container).__name__} has no measured interior cavity; "
            "inspect the exact interior body/region and whether its opening "
            "is accessible. The actuated door and the containing body may "
            "differ. Preserve containment; do not substitute support. "
            + _why
        )
    center = np.asarray(cavity["center"], dtype=float)
    cav_half = np.asarray(cavity["half_extents"], dtype=float)
    with suppress(Exception):
        # The goal snapshot re-measures later and can get None for a shadowed
        # container; stash the placement-time cavity as its fallback.
        container._last_cavity = dict(cavity)

    # A closed shell still measures a cavity, so require a mouth that admits
    # the prop's cross-section; otherwise raise and name the fix (open it first).
    from robocommons.core.cavity import (apertured_cavity, cavity_mouth,
                                    prop_aperture_extents)
    # Per-axis extents, not one diameter: the largest dimension would widen the
    # mouth rays into neighbouring panels and read an open drawer as sealed.
    _clearance = prop_aperture_extents(prop)
    # The aperture needs live handles (stubs without them skip this guard);
    # _raw_handles_of also resolves them for framework containers.
    from robocommons.core.placement_ops._shared import _raw_handles_of
    _cm, _cd, _cbid = _raw_handles_of(container)
    # Module-level twin of the stash above: the goal snapshot re-binds the
    # container by name, which loses instance attributes.
    from robocommons.core.cavity import remember_cavity
    remember_cavity(_cm, _cbid, cavity)
    _mouth = None
    if _cm is not None and _cd is not None and _cbid >= 0:
        # Shared with the MCP inside-sampler; adopts a pulled-out drawer box
        # when the frame's own void is sealed (see apertured_cavity).
        cavity, _mouth = apertured_cavity(
            _cm, _cd, _cbid, cavity, _clearance,
            exclude_body=int(_raw_handles_of(prop)[2]))
        center = np.asarray(cavity["center"], dtype=float)
        cav_half = np.asarray(cavity["half_extents"], dtype=float)
        with suppress(Exception):
            container._last_cavity = dict(cavity)
        remember_cavity(_cm, _cbid, cavity)
    if _mouth is not None and not _mouth:
        # Read articulation from the model (any limited joint in the subtree);
        # framework containers have no _articulated_joints.
        _has_joints = False
        try:
            for _b in range(int(_cm.nbody)):
                _bb = _b
                while _bb > 0 and _bb != _cbid:
                    _bb = int(_cm.body_parentid[_bb])
                if _bb != _cbid:
                    continue
                _adr, _num = int(_cm.body_jntadr[_b]), int(_cm.body_jntnum[_b])
                for _j in range(_adr, _adr + max(0, _num)):
                    if _j >= 0 and int(_cm.jnt_limited[_j]):
                        _has_joints = True
        except Exception:
            _has_joints = bool(getattr(container, "_articulated_joints",
                                       lambda: [])())
        # Some assets open at fraction 0.0: probe the other extreme and name
        # whichever fraction opens the mouth.
        _open_frac = 1.0
        if _has_joints and hasattr(container, "set_state") \
                and hasattr(container, "get_state"):
            with suppress(Exception):
                q = _cd.qpos.copy()
                _cur = list((container.get_state() or {}).values())
                _try = 0.0 if (_cur and min(_cur) > 0.5) else 1.0
                container.set_state(_try)
                cav = interior_cavity_of(container)
                if cav is not None and cavity_mouth(
                        _cm, _cd, _cbid, cav, _clearance,
                        exclude_body=int(_raw_handles_of(prop)[2])):
                    _open_frac = _try
                _cd.qpos[:] = q
                import mujoco as _mj
                _mj.mj_forward(_cm, _cd)
        def _label(obj):
            m_, _, b_ = _raw_handles_of(obj)
            try:
                import mujoco as _mj
                nm = _mj.mj_id2name(m_, _mj.mjtObj.mjOBJ_BODY, int(b_))
            except Exception:
                nm = None
            bound = getattr(obj, "name", None)
            nm = bound if isinstance(bound, str) and bound else nm
            return f"{type(obj).__name__}({nm})" if nm else type(obj).__name__

        # cavity_mouth's tested faces (-z is the seated floor, never a mouth).
        _blocked = [f for f in ("-x", "+x", "-y", "+y", "+z") if f not in _mouth]
        raise PrimitiveResolutionError(
            f"{_label(container)}'s cavity is SEALED at the current "
            f"joint state (no aperture admits "
            f"{_label(prop)}, needs "
            + " x ".join(f"{v:.3f}" for v in _clearance) + " m; tested mouths "
            + f"-x,+x,-y,+y,+z, blocked {','.join(_blocked)}; measured cavity "
            + "half-extents " + " x ".join(f"{v:.3f}" for v in cav_half)
            + " m at " + ",".join(f"{v:+.3f}" for v in center) + ". Measure "
            "the container interior with <framework>:mujoco_scene_state "
            "(interiors=true) and its parts before concluding it is sealed: "
            "the finder may have chosen a pocket, e.g. under a handle) — "
            + (f"open it first: set_state({_open_frac}), then place_inside "
               "(still SEALED after opening = the aperture is blocked "
               "externally — pick another container/workspace)."
               if _has_joints else
               "no articulated joint opens it; not a placement target."))

    # Self footprint half-extents (XY radius on x/y, height-half on z).
    self_half = np.array([
        prop.footprint_radius,
        prop.footprint_radius,
        prop.footprint_radius_z,
    ])
    margin = cav_half - self_half  # >=0 on every axis ⇒ fits
    fits = bool(np.all(margin >= 0.0))

    # Seat on the cavity floor: a prop placed at the volume center falls and
    # can slide out the mouth.
    floor_z = float(center[2]) - float(cav_half[2])
    _drop_clearance = 0.005

    # Seat a newcomer at the floor point farthest from current occupants, so it
    # does not drop onto them. Occupants are rechecked against the live cavity
    # box, so ones that have left drop out.
    occupants = []
    _occ_props = []  # props verified in the cavity now (re-checked for eviction below)
    for w in list(getattr(container, "_cavity_occupants", []) or []):
        if w is prop:
            continue
        try:
            p = np.asarray(w.body.get_position(), dtype=float)
        except Exception:
            continue
        if (abs(p[0] - center[0]) <= cav_half[0] + 0.02
                and abs(p[1] - center[1]) <= cav_half[1] + 0.02
                and abs(p[2] - center[2]) <= cav_half[2] + 0.05):
            occupants.append(p)
            _occ_props.append(w)
    # Also count native occupants the tracking list never saw; duplicates are
    # harmless to the argmax.
    with suppress(Exception):
        from robocommons.core.placement_ops._shared import _cavity_occupied_circles
        _ex = {int(getattr(prop, "body_id", -1))}
        for _ox, _oy, _orr in _cavity_occupied_circles(
                container, cavity, exclude_ids=_ex):
            occupants.append(np.array([_ox, _oy, float(center[2])]))
    tx, ty = float(center[0]), float(center[1])
    # Inset 1 cm beyond footprint_radius: a seat exactly on is_inside's
    # boundary flips on any settle drift. Shared by both branches below.
    _pack_slack = 0.01
    if position is not None:
        # Explicit XY (scatter_in / MCP inside=): clamp into the cavity, no packing.
        tx, ty = _clamp_into_cavity(
            (float(position[0]), float(position[1])),
            ((float(center[0] - cav_half[0]), float(center[0] + cav_half[0])),
             (float(center[1] - cav_half[1]), float(center[1] + cav_half[1]))),
            float(prop.footprint_radius) + _pack_slack)
    elif occupants:
        # 7×7 grid argmax of min-distance-to-occupants, deterministic;
        # upgrade to the env's collision-aware sampler if cavities grow complex.
        mx = max(0.0, float(margin[0]) - _pack_slack)
        my = max(0.0, float(margin[1]) - _pack_slack)
        best = -1.0
        for gx in np.linspace(center[0] - mx, center[0] + mx, 7):
            for gy in np.linspace(center[1] - my, center[1] + my, 7):
                d = min(float(np.hypot(gx - p[0], gy - p[1]))
                        for p in occupants)
                if d > best:
                    best, tx, ty = d, float(gx), float(gy)

    target = np.array([
        tx, ty,
        floor_z + float(prop._seat_offset_z()) + _drop_clearance,
    ])
    prop.set_pose(position=target, quat=prop.body.get_quaternion())
    record_placement(prop)  # containment must not retain a prior flat recovery surface
    with suppress(Exception):  # __slots__ frameworks: no occupant tracking
        occ = getattr(container, "_cavity_occupants", None)
        if occ is None:
            occ = []
            container._cavity_occupants = occ
        if prop not in occ:
            occ.append(prop)
    steps = prop.settle_until_static() if settle else 0
    # Settle the container too: the drop can rock a free-body container, and a
    # mid-rock snapshot fails stably_settled.
    if settle and hasattr(container, "settle_until_static"):
        with suppress(Exception):
            steps += int(container.settle_until_static() or 0)
            _rec = getattr(container, "_record_rest_orientation", None)
            if callable(_rec):
                _rec()
    # Settle checks velocity, not containment: a prop that rests outside is
    # re-seated once (the teleport zeroes qvel); still outside means flagged.
    if settle:
        with suppress(Exception):
            if not is_inside(prop, container):
                # The container may have moved while settling: settle it,
                # re-measure the cavity and re-anchor the seat at the same offset.
                if hasattr(container, "settle_until_static"):
                    steps += int(container.settle_until_static() or 0)
                cav = interior_cavity_of(container)
                if cav is not None:
                    c = np.asarray(cav["center"], dtype=float)
                    h = np.asarray(cav["half_extents"], dtype=float)
                    tx, ty = _clamp_into_cavity(
                        (float(c[0]) + (tx - float(center[0])),
                         float(c[1]) + (ty - float(center[1]))),
                        ((float(c[0] - h[0]), float(c[0] + h[0])),
                         (float(c[1] - h[1]), float(c[1] + h[1]))),
                        float(prop.footprint_radius) + _pack_slack)
                    target = np.array([
                        tx, ty,
                        float(c[2]) - float(h[2])
                        + float(prop._seat_offset_z()) + _drop_clearance,
                    ])
                    center, cav_half = c, h
                    with suppress(Exception):
                        container._last_cavity = dict(cav)
                    remember_cavity(_cm, _cbid, cav)
                prop.set_pose(position=target,
                              quat=getattr(prop, "_placed_quat", None))
                record_placement(prop)
                steps += prop.settle_until_static()
                if hasattr(container, "settle_until_static"):
                    # the re-seat teleport re-rocks a free-body container
                    steps += int(container.settle_until_static() or 0)
                if not is_inside(prop, container):
                    _mark_placement_flag(prop, "escaped_cavity")
                    _phys_log(
                        f"[physics][place_inside][retention] "
                        f"{type(prop).__name__} escaped "
                        f"{type(container).__name__}'s cavity after settle; "
                        f"one re-seat failed — flagged escaped_cavity")
        # The container settles can also push out earlier occupants; flag them.
        # Flag only, no re-seat (one can rock the container into
        # evicting the next occupant); add one bounded re-seat if needed.
        for _w in _occ_props:
            with suppress(Exception):
                if not is_inside(_w, container):
                    _mark_placement_flag(_w, "escaped_cavity")
                    _phys_log(
                        f"[physics][place_inside][retention] prior occupant "
                        f"{type(_w).__name__} evicted from "
                        f"{type(container).__name__}'s cavity by the "
                        f"container settle — flagged escaped_cavity")
    final = prop.body.get_position()
    tag = "place_inside" if fits else "place_inside] FIT_FAIL"
    _phys_log(
        f"[physics][{tag} {type(prop).__name__} in={type(container).__name__} "
        f"cavity_center=[{center[0]:+.3f},{center[1]:+.3f},{center[2]:+.3f}] "
        f"cavity_half=[{cav_half[0]:.3f},{cav_half[1]:.3f},{cav_half[2]:.3f}] "
        f"self_half=[{self_half[0]:.3f},{self_half[1]:.3f},{self_half[2]:.3f}] "
        f"fit_margin=[{margin[0]:+.3f},{margin[1]:+.3f},{margin[2]:+.3f}] fits={fits} "
        f"occupants={len(occupants)} packed_xy=[{tx:+.3f},{ty:+.3f}] "
        f"final=[{final[0]:+.3f},{final[1]:+.3f},{final[2]:+.3f}] settle_steps={steps}"
    )

def stack_on(prop, below, *, gap: str = "touching", settle: bool = True) -> None:
    """Stack ``prop`` on ``below`` and settle.

    ``below`` is one prop (a centered stack) or a list (a saddle or nested
    stack, centered over the supports' XY centroid). The seat height is the
    highest support's top plus the prop's seat offset plus the clearance
    ``gap`` adds beyond touching (a gap token, see ``place_beside``).

    The prop is seated in its nearest measured stable orientation
    (``nearest_stable_quat``), replacing any quaternion set before; for a pose
    that is not a stable orientation, use ``set_pose(position=..., quat=...)``
    and settle instead. If anything in the stack is unstable after settling,
    the stack is re-seated up to three times, then the base is re-placed on
    its own support once. A stack still unstable is flagged
    ``stack_unstable_after_restabilize``; a top resting on a point or line
    contact is flagged ``support_top_unstable``. Raises
    ``PrimitiveResolutionError`` when ``below`` is empty."""
    supports = list(below) if isinstance(below, (list, tuple)) else [below]
    if not supports:
        raise PrimitiveResolutionError("stack_on: no support prop(s) given")

    def _top_z(p) -> float:
        # Measured current top (world AABB max z), not origin plus half-height.
        with suppress(Exception):
            from robocommons.core.placement import _world_aabb
            ab = _world_aabb(p)
            if ab is not None:
                return float(ab[1][2])
        return float(p.body.get_position()[2]) + float(getattr(p, "footprint_radius_z", 0.0) or 0.0)

    ref = max(supports, key=_top_z)
    ref_pos = ref.body.get_position()

    # Center over the supports' measured top faces (origins drift for mesh
    # props) and drop from the highest top; a lower seat would interpenetrate.
    def _center_xy(p):
        with suppress(Exception):
            from robocommons.core.placement import _world_aabb
            ab = _world_aabb(p)
            if ab is not None:
                return (float(ab[0][0] + ab[1][0]) / 2.0,
                        float(ab[0][1] + ab[1][1]) / 2.0)
        _pp = p.body.get_position()
        return (float(_pp[0]), float(_pp[1]))

    _centers = [_center_xy(p) for p in supports]
    cx = float(np.mean([c[0] for c in _centers]))
    cy = float(np.mean([c[1] for c in _centers]))
    _seat_top = max(_top_z(p) for p in supports)
    gap_dist = prop._resolve_gap(gap, ref) - (prop.footprint_radius + ref.footprint_radius)
    # Seat slightly above and let settle close the gap: penetration repulsion
    # launches an interpenetrated support.
    _drop_clearance = 0.005
    target_z = (_seat_top + prop._seat_offset_z()
                + gap_dist + _drop_clearance)
    target_pos = np.array([cx, cy, target_z])
    # Seat in the nearest measured stable orientation, not the scatter residue
    # (None: already stable or no census), so restabilizing re-seats a stable pose.
    _seat_q = nearest_stable_quat(prop)
    if _seat_q is None:
        _seat_q = prop.body.get_quaternion()
    # Same lift as place_on: the seat offset was read before the orientation
    # snap, and a hull top can sit above the AABB plane.
    target_pos = _lift_out_of_penetration(
        prop, ref, target_pos, np.asarray(_seat_q, float))
    prop.set_pose(position=target_pos, quat=np.asarray(_seat_q, float))
    record_placement(prop, ref, supports=supports)
    steps = prop.settle_until_static() if settle else 0
    # Dropping the top can destabilize the supports: if anything is unstable
    # after settle, restore the supports, re-seat the top and settle (bounded).
    if settle:
        def _unstable_set():
            try:
                return [p for p in [prop] + supports
                        if hasattr(p, "is_stably_settled")
                        and not p.is_stably_settled()]
            except Exception:
                return []

        for _attempt in range(3):
            unstable = _unstable_set()
            if not unstable:
                break
            _phys_log(
                f"[physics][stack_on][restabilize] attempt={_attempt + 1} "
                f"unstable={[type(p).__name__ for p in unstable]}"
            )
            for p in supports:
                pq = getattr(p, "_placed_quat", None)
                pxy = getattr(p, "_placed_xy", None)
                if pxy is not None:
                    pz = float(p.body.get_position()[2])
                    # Never quat=None (pyquaternion raises); use the live orientation.
                    p.set_pose(
                        position=np.array([pxy[0], pxy[1], pz]),
                        quat=np.asarray(
                            pq if pq is not None else p.body.get_quaternion(),
                            float),
                    )
            prop.set_pose(position=target_pos,
                          quat=np.asarray(prop._placed_quat, float))
            # Supports first, prop last: whoever settles last keeps its rest state.
            for p in supports:
                if hasattr(p, "settle_until_static"):
                    steps += int(p.settle_until_static() or 0)
            steps += prop.settle_until_static()
        else:
            # Escalate once: re-seat the base on its support fixture, then re-stack.
            base_support = getattr(ref, "_support_surface", None)
            if _unstable_set() and base_support is not None:
                _phys_log(
                    "[physics][stack_on][restabilize] ESCALATE: re-seating "
                    f"{type(ref).__name__} at {type(base_support).__name__} center"
                )
                try:
                    _rest = []
                    try:
                        _rest = ref.stable_orientations or []
                    except Exception:
                        _rest = []
                    _rq = (_rest[0].get("quat")
                           if _rest and isinstance(_rest[0], dict)
                           else (_rest[0] if _rest else None))
                    # Sample via the env's collision-aware sampler seeded with the
                    # robot's occupancy; center only as the env-less fallback.
                    _esc_pos = None
                    _envh = getattr(prop, "_env", None) or getattr(ref, "_env", None)
                    if _envh is not None and hasattr(_envh, "sample_placement_poses"):
                        try:
                            _occ = list(_envh._robot_occupancy_circles(base_support))
                            _esc_pos = _envh.sample_placement_poses(
                                base_support, [ref], occupied=_occ or None,
                                rng=getattr(_envh, "np_random", None),
                            )[0]
                        except Exception:
                            _esc_pos = None
                    ref.place_on(base_support, settle=True, quat=_rq,
                                 position=_esc_pos)
                    rp = ref.body.get_position()
                    # Recompute the seat in the base's new orientation.
                    _fresh_gap = (prop._resolve_gap(gap, ref)
                                  - (prop.footprint_radius
                                     + ref.footprint_radius))
                    target_pos = np.array([
                        float(rp[0]), float(rp[1]),
                        _top_z(ref) + prop._seat_offset_z()
                        + _fresh_gap + _drop_clearance,
                    ])
                    prop.set_pose(position=target_pos,
                                  quat=np.asarray(prop._placed_quat, float))
                    record_placement(prop, ref, supports=supports)
                    for p in supports:
                        if hasattr(p, "settle_until_static"):
                            steps += int(p.settle_until_static() or 0)
                    steps += prop.settle_until_static()
                except Exception as exc:
                    _phys_log(
                        f"[physics][stack_on][restabilize] escalation "
                        f"failed ({type(exc).__name__}: {exc})"
                    )
        # End with quiesce_props, which also captures the episode-t0 baseline.
        with suppress(Exception):
            from robocommons.core.placement_ops.scatter import quiesce_props
            quiesce_props([prop] + supports)
        if _unstable_set():
            _phys_log(
                "[physics][stack_on][restabilize] EXHAUSTED — stack "
                "remains unstable; goal audit will flag it"
            )
            # The goal probe reports this flag, naming the failing op.
            _mark_placement_flag(prop, "stack_unstable_after_restabilize")
    final = prop.body.get_position()
    _phys_log(
        f"[physics][stack_on] {type(prop).__name__} "
        f"supports={[type(p).__name__ for p in supports]} gap={gap} "
        f"target=[{target_pos[0]:+.3f},{target_pos[1]:+.3f},{target_pos[2]:+.3f}] "
        f"final=[{final[0]:+.3f},{final[1]:+.3f},{final[2]:+.3f}] "
        f"dz={final[2]-target_pos[2]:+.4f} settle_steps={steps}"
    )
    # A board on a whole tomato can rest metastable and pass _unstable_set().
    # A stable rest needs a support polygon; a point or line contact set (or
    # none) has none. Flag both sides.
    if settle:
        with suppress(Exception):
            from robocommons.core import control
            from robocommons.core.placement_ops.predicates import _raw_handles_of
            _m, _d, _bid = _raw_handles_of(prop)
            if _m is not None:
                _own = set(control.body_geom_ids(_m, _bid))
                _sup_g = set()
                for _p in supports:
                    if int(getattr(_p, "body_id", -1)) >= 0:
                        _sup_g |= set(control.body_geom_ids(
                            _m, int(_p.body_id)))
                _pts = []
                for _ci in range(int(_d.ncon)):
                    _c = _d.contact[_ci]
                    g, _g = int(_c.geom1), int(_c.geom2)
                    if ((g in _own and _g in _sup_g)
                            or (_g in _own and g in _sup_g)):
                        _pts.append((float(_c.pos[0]), float(_c.pos[1]),
                                     float(_c.pos[2])))
                # A rest survives TILT_TOL_DEG of tilt only if the contact
                # polygon's minor half-extent >= COM height * tan(TILT_TOL_DEG);
                # a mm-scale cluster on a curved top fails this.
                if not _pts:
                    _degenerate = True
                else:
                    _a = np.asarray(_pts, float)
                    _xy = _a[:, :2] - _a[:, :2].mean(axis=0)
                    if len(_a) < 2:
                        _half_minor = 0.0
                    else:
                        w, v = np.linalg.eigh(np.cov(_xy.T))
                        _proj = _xy @ v[:, 0]
                        _half_minor = (float(_proj.max())
                                       - float(_proj.min())) / 2.0
                    from robocommons.core.stability import TILT_TOL_DEG
                    h = max(float(prop.body.get_position()[2])
                              - float(_a[:, 2].mean()), 1e-6)
                    _degenerate = _half_minor < h * float(
                        np.tan(np.radians(TILT_TOL_DEG)))
                if _degenerate:
                    _mark_placement_flag(prop, "support_top_unstable")
                    for _p in supports:
                        _mark_placement_flag(_p, "support_top_unstable")

def place_beside(prop, reference, direction, *, gap: str = "touching",
                 settle: bool = True, inherit_quat: bool = False,
                 region=None) -> None:
    """Place ``prop`` next to ``reference`` in ``direction`` and settle.

    ``direction`` is a world-axis token (``+x``, ``-x``, ``+y``, ``-y``), a
    relative token (left, right, front, back, behind, forward) or a vector
    used as is. Relative tokens are in the robot's view from its base toward
    the selected workspace (``direction_semantics.resolve_relative_direction``);
    when that frame cannot be observed, or for ``top``/``bottom``, this
    raises ``PrimitiveResolutionError``. Other strings go to the env's
    ``_resolve_direction`` when it has one.

    ``gap`` sets the center distance from the touching distance (half-extents
    along the placement axis): ``touching``, ``gripper_clearance`` (+2 cm),
    ``one_footprint`` (2x touching), ``two_footprints`` (4x), ``safe``
    (+4 cm). The prop seats on the plane the reference rests on, and is
    pulled in to touching if the target is off that surface.
    ``inherit_quat=True`` copies the reference's orientation; otherwise the
    prop snaps to its nearest stable orientation. ``region``
    ``((x_min, x_max), (y_min, y_max))`` draws the XY uniformly from that box
    instead of using ``direction``."""
    if isinstance(direction, str):
        _tok = direction.strip().lower()
        if _tok in RELATIVE_TOKENS:
            # One resolver, shared with is_beside, so placement and check agree
            # when the external camera or base yaw changes.
            if _tok not in PLANAR_RELATIVE_TOKENS:
                raise PrimitiveResolutionError(
                    f"place_beside is a PLANAR verb; relative direction "
                    f"{direction!r} resolves to the rig's image-up axis, which "
                    f"has no beside-plane component. Use stack_on/place_on for "
                    f"a vertical relation."
                )
            # Pass raw handles too: raw goal-check props have no _env, but
            # always have (model, data), where the rig camera lives.
            _m, _d, _ = _raw_handles_of(prop)
            _vec, _prov = resolve_relative_direction(
                _tok, getattr(prop, "_env", None), model=_m, data=_d)
            if _vec is None and region is not None:
                # Region sampling ignores the direction; no frame needed.
                _vec, direction_vec = [0.0, 0.0, 0.0], np.zeros(3)
            if _vec is None:
                # Offer only usable tokens; suggesting a refused relative one
                # would loop the author on the same error.
                _usable = sorted(set(_WORLD_DIRECTIONS) - RELATIVE_TOKENS)
                raise PrimitiveResolutionError(
                    f"place_beside cannot resolve relative direction "
                    f"{direction!r}: {_prov}. Relative directions are "
                    f"robot-base→workspace relative; pass a world axis "
                    f"token ({_usable}) if the relation really is world-frame, "
                    f"or bind an exact workspace body and expose the robot base."
                )
            direction_vec = np.asarray(_vec, dtype=float)
            _phys_log(f"[physics][place_beside][frame] {direction!r} -> "
                      f"{[round(c, 3) for c in _vec]} via {_prov}")
        elif callable(getattr(getattr(prop, "_env", None),
                              "_resolve_direction", None)):
            _env_resolve = getattr(prop._env, "_resolve_direction")
            # Env-owned resolution (RoboEval robot frame); envs without
            # _resolve_direction use the world-frame map below.
            direction_vec = np.asarray(_env_resolve(direction))
        else:
            # No env: resolve world-frame tokens locally (left=-x, front=-y).
            tok = direction.strip().lower()
            _world = _WORLD_DIRECTIONS
            if tok in _world:
                direction_vec = np.asarray(_world[tok], dtype=float)
            elif region is not None:
                direction_vec = np.zeros(3)
            else:
                raise PrimitiveResolutionError(
                    f"place_beside direction token '{direction}' is not a "
                    f"world-frame token ({sorted(_world)}) and the prop has no "
                    f"env reference for robot-frame resolution."
                )
    else:
        direction_vec = np.asarray(direction, dtype=float)
    ref_pos = reference.body.get_position()

    # A welded fixture's origin is a frame convention (a sink body can sit at
    # z=0 off the basin), so use its AABB center and top; the seat z is
    # re-measured by ray below.
    _welded_ref = bool(getattr(reference, "is_welded", False))
    _ref_ab = None
    if _welded_ref:
        try:
            _ref_ab = reference._aabb()
            ref_pos = np.array([
                (float(_ref_ab[0][0]) + float(_ref_ab[1][0])) / 2.0,
                (float(_ref_ab[0][1]) + float(_ref_ab[1][1])) / 2.0,
                float(_ref_ab[1][2])])
        except Exception:
            _welded_ref, _ref_ab = False, None

    # Seat on the surface the reference rests on, not at its origin z.
    try:
        ref_seat = 0.0 if _welded_ref else float(reference._seat_offset_z())
    except Exception:
        ref_seat = 0.0
    try:
        self_seat = float(prop._seat_offset_z())
    except Exception:
        self_seat = 0.0
    surface_z = float(ref_pos[2]) - ref_seat
    seated_z = surface_z + self_seat

    # Gap from both bodies' extents along the placement axis, so an elongated
    # prop sits just past touching in the actual direction. Props without
    # half_extents_xy fall back to footprint_radius.
    _dir = np.asarray(direction_vec, dtype=float).reshape(-1)[:2]
    self_reach = _half_extent_along(prop, _dir)
    ref_reach = _half_extent_along(reference, _dir)
    # A tall reference's arm-span: cap the reference reach by its measured
    # footprint in the placed object's z-band (the smaller wins).
    with suppress(Exception):
        from robocommons.core.placement import measure_footprint_radius_in_band
        _self_fpr_z = float(getattr(prop, "footprint_radius_z", 0.02) or 0.02)
        _band = measure_footprint_radius_in_band(
            reference, surface_z - 1e-3, seated_z + _self_fpr_z,
        )
        if _band is not None and _band < ref_reach:
            ref_reach = _band
    gap_dist = _gap_from_touching(gap, self_reach + ref_reach)

    if region is not None:
        (x_min, x_max), (y_min, y_max) = region
        rng = getattr(prop._env, "np_random", None) or getattr(prop._env, "rng", None)
        if rng is None:
            # Never the numpy global: seed from the env so draws replay.
            rng = np.random.default_rng(getattr(prop._env, "seed", None))
        sx = float(rng.uniform(x_min, x_max))
        sy = float(rng.uniform(y_min, y_max))
        target_pos = np.array([sx, sy, seated_z])
    else:
        target_pos = ref_pos + direction_vec * gap_dist
        target_pos[2] = seated_z  # seat on the reference's surface, not its origin

    # Welded reference: re-measure the seat by ray at the target XY (the
    # counter around a sink, not the sink's AABB top). A hit far below the
    # fixture is the floor, so step back toward the rim; if none, keep the target.
    if (_welded_ref and _ref_ab is not None
            and float(np.linalg.norm(direction_vec)) > 1e-9
            and getattr(prop, "model", None) is not None
            and getattr(prop, "data", None) is not None):
        from robocommons.core import control
        _du = direction_vec / float(np.linalg.norm(direction_vec))
        for _frac in (1.0, 0.75, 0.5):
            _cand = ref_pos[:2] + _du[:2] * gap_dist * _frac
            try:
                _hit = control.support_top_hit(
                    prop.model, prop.data,
                    (float(_cand[0]), float(_cand[1])),
                    z_start=float(ref_pos[2]) + 0.5,
                    exclude_body=int(prop.body_id), collidable_only=True)
            except Exception:
                _hit = None
            if _hit is None:
                continue
            _hz = float(_hit[0])
            if _hz < float(_ref_ab[0][2]) - 0.05:
                continue  # room floor / under-fixture void
            target_pos = np.array([float(_cand[0]), float(_cand[1]),
                                   _hz + self_seat])
            break

    # If the target XY is off the supporting surface, pull the prop in to just
    # touching the reference along the direction.
    _requested_xy = (float(target_pos[0]), float(target_pos[1]))
    _support_check = getattr(prop, "_xy_over_support", None)

    def _check_support_xy(x: float, y: float, sz: float, *, default: bool = True) -> bool:
        if not callable(_support_check):
            return default
        try:
            return bool(_support_check(x, y, sz, default=default))
        except TypeError:
            return bool(_support_check(x, y, sz))

    if (
        not _welded_ref
        and isinstance(direction_vec, np.ndarray)
        and float(np.linalg.norm(direction_vec)) > 1e-9
        and callable(_support_check)
        and _check_support_xy(float(ref_pos[0]), float(ref_pos[1]), float(surface_z), default=False)
        and not _check_support_xy(float(target_pos[0]), float(target_pos[1]), float(surface_z), default=True)
    ):
        dir_unit = direction_vec / float(np.linalg.norm(direction_vec))
        touch = float(self_reach) + float(ref_reach)
        clamped = np.array([
            float(ref_pos[0]) + float(dir_unit[0]) * touch,
            float(ref_pos[1]) + float(dir_unit[1]) * touch,
            float(seated_z),
        ])
        _phys_log(
            f"[physics][place_beside][clamp] {type(prop).__name__} target XY "
            f"[{target_pos[0]:+.3f},{target_pos[1]:+.3f}] was off-surface → "
            f"pulled to touching {type(reference).__name__} at "
            f"[{clamped[0]:+.3f},{clamped[1]:+.3f},{clamped[2]:+.3f}]"
        )
        target_pos = clamped

    if inherit_quat:
        # Inherit the neighbor's live settled orientation, never a literal.
        inherited_quat = np.asarray(reference.body.get_quaternion(), dtype=float)
        _seat_q = inherited_quat
    else:
        inherited_quat = None
        # Same nearest-stable snap as stack_on.
        _seat_q = nearest_stable_quat(prop)
        if _seat_q is None:
            _seat_q = prop.body.get_quaternion()
    # seated_z came from the reference and the pre-snap seat offset, so lift
    # out of the support the prop lands on (the reference's support, the
    # welded reference, or None: whatever the ray finds).
    _sup = (support_props(reference)
            or [reference if _welded_ref else None])[0]
    target_pos = _lift_out_of_penetration(
        prop, _sup, target_pos, np.asarray(_seat_q, float))
    record_placement(prop, _sup)
    steps = prop.settle_until_static() if settle else 0
    final = prop.body.get_position()
    # Record the two silent moves: the gap clamp above (informational) and
    # settle drift (validation fails the task on a large one).
    from robocommons.core.placement_ops._shared import record_relocation
    record_relocation(prop, _requested_xy, target_pos[:2], "off_surface_gap_clamp")
    record_relocation(prop, target_pos[:2], final[:2], "settle_drift")
    _phys_log(
        f"[physics][place_beside] {type(prop).__name__} ref={type(reference).__name__} "
        f"dir={direction if isinstance(direction, str) else tuple(float(c) for c in direction_vec)} "
        f"gap={gap} ref_pos=[{ref_pos[0]:+.3f},{ref_pos[1]:+.3f},{ref_pos[2]:+.3f}] "
        f"target=[{target_pos[0]:+.3f},{target_pos[1]:+.3f},{target_pos[2]:+.3f}] "
        f"final=[{final[0]:+.3f},{final[1]:+.3f},{final[2]:+.3f}] "
        f"inherit_quat={inherit_quat} region={repr(region) if region is not None else 'none'} "
        + (
            f"copied_quat={tuple(round(float(c), 4) for c in inherited_quat)} "
            if inherited_quat is not None
            else ""
        )
        + f"dz={final[2]-target_pos[2]:+.4f} settle_steps={steps}"
    )
