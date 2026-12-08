"""Raw-MuJoCo helpers for placement, reach, IK and settling, for any framework.

Everything here takes an ``MjModel``, an ``MjData`` and body ids and calls only
``mujoco`` (``mj_ray``, ``mj_kinematics``, ``mj_step``, free-joint ``qpos``
writes), so it works under every MuJoCo framework, whatever control API it
ships. ``robocommons.core.placement`` measures through a framework's physics
wrapper instead; the placement verbs in ``placement_ops`` build on these
helpers. ``import mujoco`` happens inside functions, so importing
``robocommons.core`` does not need a simulator.

Sections, in order:

- placing, stepping and settling: ``place_on``, ``step_raw``, ``settle_raw``,
  ``install_state_detent``, and settle receipts (``record_settle_evidence``,
  ``settle_evidence``, ``prop_settle_evidence``);
- support rays and world boxes: ``support_top_hit``, ``placeable_plane``,
  ``on_support_fact``, ``body_world_aabb``, ``geoms_world_aabb``;
- arm reach: ``measured_horizontal_reach``, ``measured_vertical_reach_band``,
  ``measured_arm_reach``, ``reach_clamped_rect``;
- IK and grasp feasibility: ``ik_position_feasible``, ``ik_pose_feasible``,
  ``grasp_feasible``, ``gripper_envelope_radius``;
- grasp sites and affordance points: ``grasp_site_points``,
  ``affordance_points``, ``selected_affordance_point``;
- camera frustum: ``camera_basis``, ``point_in_frustum``;
- the robot's geoms and their clearance from fixed scene geoms:
  ``robot_geom_ids``, ``robot_static_clearance``;
- the body tree: subtree bodies and geoms, free-joint addresses;
- the self-check, run from the repo root with
  ``python -m robocommons.core.control``.

``place_on`` is the only placement verb here; the others, in
``placement_ops``, can move here one at a time.
"""
from __future__ import annotations

from contextlib import suppress
from typing import Optional, Sequence

import numpy as np


# ── Placing, stepping and settling ───────────────────────────────────────────


def place_on(model, data, body_id: int, *, support_body: int = -1,
             xy=None, gap: float = 0.0, quat=None,
             settle: bool = True, settle_steps: int = 200) -> float:
    """Rest free body ``body_id`` on whatever is below ``xy``, using raw MuJoCo only.

    Finds the support height with a downward ray at ``xy`` (default: the
    body's current XY) that skips the body itself; with no hit, uses the top
    of ``support_body``'s AABB, else z = 0. Writes the free joint's qpos so
    the body's AABB underside sits ``gap`` m above that height, sets ``quat``
    if given, and with ``settle`` runs ``settle_steps`` ``mj_step`` calls.
    Returns the root z it wrote, before settling. Raises ValueError if the
    body has no free joint.

    Assumes ``quat`` does not change the underside offset, which
    holds for ``quat=None`` (orientation unchanged) and a pure yaw of a box;
    for an arbitrary ``quat``, recompute the AABB after rotating."""
    import mujoco
    mujoco.mj_forward(model, data)
    adr = _free_qpos_adr(model, body_id)
    if adr is None:
        raise ValueError(f"body {body_id} has no free joint — cannot place_on")
    if xy is None:
        xy = np.asarray(data.xpos[body_id], float)[:2]
    xy = np.asarray(xy, float)[:2]

    top_z = support_top_z(model, data, xy, exclude_body=body_id)
    if top_z is None:
        ab = body_world_aabb(model, data, support_body) if support_body >= 0 else None
        top_z = float(ab[1][2]) if ab else 0.0

    ab_body = body_world_aabb(model, data, body_id)
    root_z = float(data.xpos[body_id][2])
    underside = float(ab_body[0][2]) if ab_body else root_z
    root_to_underside = root_z - underside  # >=0: root sits this far above its base

    new_z = float(top_z) + float(gap) + root_to_underside
    data.qpos[adr:adr + 3] = [float(xy[0]), float(xy[1]), new_z]
    if quat is not None:
        data.qpos[adr + 3:adr + 7] = np.asarray(quat, float)
    mujoco.mj_forward(model, data)

    if settle:
        for _ in range(int(settle_steps)):
            mujoco.mj_step(model, data)
    return new_z


def step_raw(model, data, n_steps: int) -> None:
    """Advance raw ``(MjModel, MjData)`` by ``n_steps`` ``mj_step`` calls.

    A descriptor that exposes its raw model and data can use this as its
    ``step_physics``."""
    import mujoco
    for _ in range(int(n_steps)):
        mujoco.mj_step(model, data)


def settle_raw(model, data, *, max_steps: int = 500, atol: float = 1e-3,
               past_n: int = 3) -> dict:
    """Step the whole scene until it is at rest, at most ``max_steps`` steps.

    Stops when the norm of all of ``qvel`` stays below ``atol`` for
    ``past_n`` steps (mode ``"natural_static"``); when over the last 30
    steps no body moved more than 1 mm or turned more than 0.1 degrees
    (``"pose_window_observed"``); or when over the last 120 steps, checked
    every 10, no body strayed more than 2 mm or 1 degree
    (``"chatter_window_observed"``), which ends contact chatter that never
    reaches zero velocity. Velocities are not zeroed.

    Returns the ``descriptor.settle`` contract ``{"settle_steps",
    "converged"}`` plus ``"settle_evidence"`` (see
    :func:`record_settle_evidence`). Descriptors whose env exposes raw model
    and data delegate their ``settle`` to this; the onboarding crawl drafts
    that delegation."""
    import mujoco
    import numpy as np
    start_time = float(data.time)
    initial_qvel_norm = float(np.linalg.norm(data.qvel))
    static_run = steps = 0
    mode, observed_window = "step_limit", ()
    pre_qvel_norm = initial_qvel_norm
    converged = False
    # Pose windows stop contact chatter from using up the step budget.
    # Velocities are left as they are: acceptance checks the observed state,
    # not an artificially stopped scene.
    ring: list = []
    _WIN, win = 30, 120
    for steps in range(1, int(max_steps) + 1):   # landing exactly on the final step
        mujoco.mj_step(model, data)
        pre_qvel_norm = float(np.linalg.norm(data.qvel))
        if float(np.linalg.norm(np.asarray(data.qvel, dtype=float))) < atol:
            static_run += 1
            if static_run >= past_n:
                converged = True
                mode = "natural_static"
                # Capture the terminal observation without changing gate order.
                observed_window = (ring + [(np.asarray(data.xpos, dtype=float).copy(),
                                           np.asarray(data.xquat, dtype=float).copy())])[-win:]
                break
        else:
            static_run = 0
        ring.append((np.asarray(data.xpos, dtype=float).copy(),
                     np.asarray(data.xquat, dtype=float).copy()))
        if len(ring) > win:
            ring.pop(0)
        if len(ring) > _WIN:
            (p0, q0), (p1, q1) = ring[-_WIN - 1], ring[-1]
            if float(np.max(np.linalg.norm(p1 - p0, axis=1))) < 1e-4:
                dots = np.clip(np.abs(np.sum(q0 * q1, axis=1)), 0.0, 1.0)
                if float(np.max(2.0 * np.degrees(np.arccos(dots)))) < 0.02:
                    mode, observed_window = "pose_window_observed", ring[-_WIN - 1:]
                    converged = True
                    break
        if len(ring) == win and steps % 10 == 0:
            P = np.stack([p for p, _ in ring])
            Q = np.stack([q for _, q in ring])
            dev = np.linalg.norm(P - P[0], axis=2)          # (win, nbody)
            if float(dev.max()) < 5e-4:
                dots = np.clip(np.abs(np.sum(Q * Q[0], axis=2)), 0.0, 1.0)
                if float(np.max(2.0 * np.degrees(np.arccos(dots)))) < 0.1:
                    mode, observed_window = "chatter_window_observed", ring[:]
                    converged = True
                    break
    evidence = record_settle_evidence(model, data, source="settle_raw", mode=mode,
        steps=steps, start_time=start_time, initial_qvel_norm=initial_qvel_norm,
        pre_qvel_norm=pre_qvel_norm, window=observed_window or ring)
    out = {"settle_steps": steps, "converged": converged, "settle_evidence": evidence}
    return out


def install_state_detent(model, data, body_id: int, label: str = "", *, enabled: bool = False) -> list:
    """Raise joint friction so a commanded joint state holds through settles.

    For each limited hinge or slide in ``body_id``'s subtree, raises
    ``dof_frictionloss`` to 5x the gravity and bias force (``qfrc_bias``) on
    that DOF in the current configuration, so that, for example, an opened
    oven door does not swing shut under gravity. It never lowers an asset's
    own friction. This is added friction, not asset data, and it changes the
    effort needed to move the joint. Does nothing unless ``enabled=True``.
    Returns ``(joint_name, frictionloss)`` for each joint raised."""
    if not enabled:
        return []  # The asset's own joint friction is kept unless enabled.
    import mujoco as _mj

    _bods = set(_subtree_body_ids(model, int(body_id)))
    _mj.mj_forward(model, data)
    rows = []
    for _j in range(int(model.njnt)):
        if int(model.jnt_bodyid[_j]) not in _bods:
            continue
        if not bool(model.jnt_limited[_j]):
            continue
        if int(model.jnt_type[_j]) not in (2, 3):  # slide, hinge
            continue
        _dof = int(model.jnt_dofadr[_j])
        # x5 margin: x1.3 holds static gravity but settle contacts still ratchet
        # a lever down; a robot pressing it still needs only ~0.1 N.
        _need = abs(float(data.qfrc_bias[_dof])) * 5.0 + 1e-6
        if float(model.dof_frictionloss[_dof]) < _need:
            model.dof_frictionloss[_dof] = _need
            rows.append((_mj.mj_id2name(model, _mj.mjtObj.mjOBJ_JOINT, _j)
                         or f"jnt{_j}", round(_need, 5)))
    return rows


# MeasuredProp wrappers are recreated on each read, so receipts live here: the
# latest per body (None: whole scene), weakly keyed by the MjData object, not its id.
import weakref


_SETTLE_EVIDENCE = weakref.WeakKeyDictionary()


def record_settle_evidence(model, data, *, source, mode, steps, start_time,
                           initial_qvel_norm, pre_qvel_norm, window=(),
                           body_id=None, contact_required=False, memo=None,
                           window_steps=None, window_measurement="sampled_pose_envelope"):
    """Record a receipt describing a settle that already ran; changes no physics.

    ``window`` is a sequence of ``(xpos, xquat)`` snapshots; the receipt
    holds their largest position and angle changes, the velocity norms, the
    contacts and a state signature. ``body_id`` narrows velocity and contacts
    to that body; None covers the whole scene. The receipt replaces the
    previous one for the same ``data`` and ``body_id`` (keeping it under
    ``previous_settle`` if it ended before this settle started) and is
    returned."""
    from types import SimpleNamespace
    from robocommons.core.stability import contact_partners
    drift = angle = endpoint_drift = endpoint_angle = None
    if window:
        positions = np.stack([p for p, _ in window])
        quaternions = np.stack([q for _, q in window])
        drift = float(np.linalg.norm(positions - positions[0], axis=-1).max())
        dots = np.clip(np.abs(np.sum(quaternions * quaternions[0], axis=-1)), 0., 1.)
        angle = float(np.max(2. * np.degrees(np.arccos(dots))))
        endpoint_drift = float(np.linalg.norm(positions[-1] - positions[0], axis=-1).max())
        endpoint_angle = float(np.max(2. * np.degrees(np.arccos(dots[-1]))))
    dof = _free_dofadr(model, body_id) if body_id is not None else None
    velocity = data.qvel if body_id is None else data.qvel[dof:dof + 6] if dof is not None else None
    velocity_scope = ("all_generalized_dofs" if body_id is None else
                      "root_free_joint_6dof" if dof is not None else "unavailable_no_root_free_joint")
    contacts = ({"count": int(data.ncon)} if body_id is None else contact_partners(
        SimpleNamespace(model=model, data=data), body_geom_ids(model, body_id)))
    receipt = {
        "source": source, "mode": mode, "body_id": body_id,
        "steps": int(steps), "sim_time_start_s": float(start_time),
        "sim_time_end_s": float(data.time), "sim_duration_s": float(data.time - start_time),
        "window_steps": max(0, len(window) - 1) if window_steps is None else int(window_steps),
        "window_measurement": window_measurement,
        "window_max_position_delta_m": drift, "window_max_angle_delta_deg": angle,
        "window_endpoint_position_delta_m": endpoint_drift,
        "window_endpoint_angle_delta_deg": endpoint_angle,
        "initial_qvel_norm": float(initial_qvel_norm) if velocity is not None else None,
        "pre_intervention_qvel_norm": float(pre_qvel_norm) if velocity is not None else None,
        "post_qvel_norm": float(np.linalg.norm(velocity)) if velocity is not None else None,
        "velocity_scope": velocity_scope,
        "velocity_units": "generalized velocity norm mixes translation and rotation; not metres/second",
        "contact_required": bool(contact_required), "contacts": contacts,
        "state_signature": _settle_state_signature(data),
        "state_scope": "qpos/qvel/simulation-time only; diagnostic, not model or acceptance identity",
    }
    if memo is not None:
        receipt["memo"] = memo
    with suppress(TypeError):
        records = _SETTLE_EVIDENCE.setdefault(data, {})
        previous = records.get(body_id)
        if previous and previous["sim_time_end_s"] <= start_time:
            # Keep one previous receipt, not a history, so a later settle does
            # not erase how the preceding rest was reached.
            receipt["previous_settle"] = {k: v for k, v in previous.items()
                if k not in {"previous_settle", "memo"}}
        records[body_id] = receipt
    return receipt


def settle_evidence(data, body_id=None):
    """Latest settle receipt for ``body_id`` (None: whole scene), or None if none.

    ``matches_current_integration_state`` is False if qpos, qvel or time
    changed since the receipt was recorded."""
    import copy
    try:
        receipt = _SETTLE_EVIDENCE.get(data, {}).get(body_id)
    except TypeError:
        receipt = None
    if receipt is None:
        return None
    return {**copy.deepcopy(receipt),
            "matches_current_integration_state": receipt["state_signature"] == _settle_state_signature(data)}


def prop_settle_evidence(prop):
    """:func:`settle_evidence` for a prop; None if its raw handles do not resolve."""
    from robocommons.core.placement_ops._shared import _raw_handles_of
    _, data, body_id = _raw_handles_of(prop)
    return settle_evidence(data, body_id) if data is not None and body_id >= 0 else None


def _settle_state_signature(data):
    """SHA-256 of qpos, qvel and time, to detect state changes after a receipt."""
    import hashlib
    return hashlib.sha256(np.asarray(data.qpos).tobytes()
                          + np.asarray(data.qvel).tobytes()
                          + np.asarray([data.time], dtype=float).tobytes()).hexdigest()


# ── Support rays and world bounding boxes ────────────────────────────────────


def support_top_hit(model, data, xy, *, exclude_body: int = -1,
                    z_start: float = 2.0,
                    collidable_only: bool = False) -> Optional[tuple]:
    """``(z, geom_id)`` of the first geom straight below ``xy``; None if none.

    Casts ``mj_ray`` down from ``z_start``, skipping ``exclude_body`` so a
    body being placed does not hit itself. The geom id lets a caller check
    what was hit, e.g. the support versus the floor past a fixture's edge.

    ``collidable_only=True`` skips geoms that can never collide
    (``contype == 0 and conaffinity == 0``) by casting again from just below
    each one. ``mj_ray`` sees visual-only geoms, so a render mesh above the
    real collider would otherwise read as support, and props seated on it
    would fall."""
    import mujoco
    pnt = np.array([float(xy[0]), float(xy[1]), float(z_start)], float)
    vec = np.array([0.0, 0.0, -1.0], float)
    gid = np.zeros(1, np.int32)
    z0 = float(z_start)
    # 2*ngeom casts always gets past any visual stack (each geom costs
    # at most an entry and an exit cast); a smaller cap could hide the real support.
    for _ in range(2 * int(model.ngeom)):
        try:
            dist = mujoco.mj_ray(model, data, pnt, vec, None, 1,
                                 int(exclude_body), gid)
        except Exception:
            return None
        if dist is None or dist < 0 or int(gid[0]) < 0:
            return None
        z_hit, g = z0 - float(dist), int(gid[0])
        if not collidable_only or int(model.geom_contype[g]) != 0 \
                or int(model.geom_conaffinity[g]) != 0:
            return z_hit, g
        # A collidable geom coincident with the skipped visual hit loses the mj_ray
        # tie, and the recast would start inside it; ray this body's collidable
        # geoms directly and take a coincident one.
        b = int(model.geom_bodyid[g])
        for g2 in range(int(model.body_geomadr[b]),
                        int(model.body_geomadr[b]) + int(model.body_geomnum[b])):
            if g2 == g or (int(model.geom_contype[g2]) == 0
                           and int(model.geom_conaffinity[g2]) == 0):
                continue
            if int(model.geom_type[g2]) == mujoco.mjtGeom.mjGEOM_MESH:
                d2 = mujoco.mj_rayMesh(model, data, g2, pnt, vec)
            else:
                d2 = mujoco.mju_rayGeom(
                    data.geom_xpos[g2], data.geom_xmat[g2],
                    model.geom_size[g2], pnt, vec,
                    int(model.geom_type[g2]))
            if d2 is not None and d2 >= 0 and float(d2) - float(dist) < 1e-4:
                return z0 - float(d2), g2
        z0 = z_hit - 1e-4
        pnt[2] = z0
    return None


def support_top_z(model, data, xy, *, exclude_body: int = -1,
                  z_start: float = 2.0,
                  collidable_only: bool = False) -> Optional[float]:
    """World z of the first geom straight below ``xy``: ``support_top_hit``
    without the geom id."""
    hit = support_top_hit(model, data, xy, exclude_body=exclude_body,
                          z_start=z_start, collidable_only=collidable_only)
    return None if hit is None else hit[0]


def placeable_plane(model, data, body_id: int, *, nx: int = 17, ny: int = 17,
                    bin_m: float = 0.02) -> Optional[tuple]:
    """The largest open flat surface of ``body_id``'s subtree, as
    ``(anchor_x, anchor_y, plane_z)``.

    For compound fixtures whose AABB top is not where things go, such as a
    kitchen counter group topped by upper cabinets. Casts an ``nx`` by ``ny``
    grid of rays straight down over the subtree's XY extent, bins the hits on
    the subtree by height (``bin_m``) and takes the bin with the most hits.
    A ray only reaches a surface with nothing above it, so the result is
    placeable; cells under cabinets land in a smaller bin. ``plane_z`` is the
    bin's median height. The anchor is the bin's cell nearest its centroid,
    or the centroid itself when that cell is far off and a ray at the
    centroid still hits the body (a recess such as a dish, not the notch of
    an L-shaped counter). None if fewer than three rays agree (callers then
    use the AABB top). For a plain table this is the tabletop."""
    import mujoco
    ab = body_world_aabb(model, data, body_id)
    if ab is None:
        return None
    mn, mx = ab
    own = body_geom_ids(model, body_id)
    z0 = float(mx[2]) + 0.3
    vec = np.array([0.0, 0.0, -1.0])
    gid = np.zeros(1, np.int32)
    bins: dict = {}
    for x in np.linspace(mn[0], mx[0], int(nx)):
        for y in np.linspace(mn[1], mx[1], int(ny)):
            pnt = np.array([float(x), float(y), z0])
            try:
                dist = mujoco.mj_ray(model, data, pnt, vec, None, 1, -1, gid)
            except Exception:
                return None
            if dist is None or dist < 0 or int(gid[0]) not in own:
                continue  # miss, or first hit belongs to a neighbor body
            z = z0 - float(dist)
            key = round(z / float(bin_m))
            bins.setdefault(key, []).append((float(x), float(y), z))
    if not bins:
        return None
    cells = max(bins.values(), key=len)
    if len(cells) < 3:
        return None  # no plateau, just isolated hits
    arr = np.asarray(cells, float)
    # Anchor at the plateau cell nearest the centroid: an L-shaped counter's
    # centroid falls in the notch over open floor.
    cx, cy = float(arr[:, 0].mean()), float(arr[:, 1].mean())
    k = int(np.argmin((arr[:, 0] - cx) ** 2 + (arr[:, 1] - cy) ** 2))
    # A dish's plateau is its rim, whose nearest cell is the inner edge where a
    # prop rolls off. If the centroid is off the plateau but a ray there still
    # hits this body (a well, not an L notch), anchor at the centroid instead.
    step = max((float(mx[0]) - float(mn[0])) / max(int(nx) - 1, 1),
               (float(mx[1]) - float(mn[1])) / max(int(ny) - 1, 1))
    if float(np.hypot(arr[k, 0] - cx, arr[k, 1] - cy)) > 1.5 * step:
        hit = support_top_hit(model, data, (cx, cy))
        if hit is not None and int(hit[1]) in own:
            return (cx, cy, float(np.median(arr[:, 2])))
    return (float(arr[k, 0]), float(arr[k, 1]), float(np.median(arr[:, 2])))


def on_support_fact(model, data, body_id: int,
                    support_body_ids: Sequence[int]) -> Optional[bool]:
    """Whether ``body_id`` is supported, read from the current contacts.

    True if it touches a body in ``support_body_ids`` (subtrees included),
    or has a contact with another non-world body at or below its origin
    height with a mostly vertical normal (a stack member resting on an
    unlisted neighbor). Otherwise False if supports were given, else None:
    nothing decisive was measured. The floor counts only if listed, so a
    fallen prop is not supported."""
    my = body_geom_ids(model, body_id)
    sup_geoms: set = set()
    for sid in support_body_ids or ():
        if sid is not None and int(sid) >= 0:
            sup_geoms |= body_geom_ids(model, int(sid))
    own_bodies = set(_subtree_body_ids(model, body_id))
    touching_below = False
    cz = float(data.xpos[body_id][2])
    for i in range(int(data.ncon)):
        c = data.contact[i]
        g1, g2 = int(c.geom1), int(c.geom2)
        other = g2 if g1 in my else (g1 if g2 in my else None)
        if other is None or other in my:
            continue
        if other in sup_geoms:
            return True
        b = int(model.geom_bodyid[other])
        if b in own_bodies:
            continue
        # The floor never counts (a fallen prop would pass), and body origins are
        # not compared (side leans would pass): support is a contact at or below
        # our centre with a mostly vertical normal.
        if b == 0:
            continue
        if (float(c.pos[2]) <= cz and abs(float(c.frame[2])) > 0.5):
            touching_below = True
    if touching_below:
        return True
    return False if sup_geoms else None


def body_world_aabb(model, data, body_id: int, *, exact: bool = False):
    """World AABB ``(min, max)`` of the collidable geoms in ``body_id``'s subtree.

    Collidable means contype or conaffinity is nonzero: the geometry that
    contact, support and placement act on. Visual-only meshes can extend far
    past the colliders. Falls back to all geoms when the subtree has no
    colliders (e.g. visual target markers); None if it has no geoms."""
    gids = sorted(body_geom_ids(model, body_id))
    col = [g for g in gids if model.geom_contype[g] or model.geom_conaffinity[g]]
    return geoms_world_aabb(model, data, col or gids, exact=exact)


def geoms_world_aabb(model, data, geom_ids, *, exact: bool = False):
    """World AABB ``(min, max)`` of ``geom_ids``; None for empty input.

    Needs current transforms (after ``mj_forward`` or ``mj_step``). By
    default transforms each geom's compiled local box (``geom_aabb``), a
    conservative envelope that placement and workspace checks rely on.
    ``exact=True`` uses mesh vertices and analytic primitive extents, which
    avoids the empty corners of a rotated box in containment checks. Bindings
    without ``geom_aabb`` always use the exact bounds. Raises ValueError for
    an unsupported geom type.
    """
    import mujoco

    kinds = mujoco.mjtGeom
    mn = np.full(3, np.inf)
    mx = -mn
    for g in geom_ids:
        pos = np.asarray(data.geom_xpos[g], float)
        rot = np.asarray(data.geom_xmat[g], float).reshape(3, 3)
        if not exact and hasattr(model, "geom_aabb"):
            local = np.asarray(model.geom_aabb[g], float)
            c, h = local[:3], local[3:]
            corners = c + np.array([
                [sx * h[0], sy * h[1], sz * h[2]]
                for sx in (-1, 1) for sy in (-1, 1) for sz in (-1, 1)
            ])
            world = corners.dot(rot.T) + pos
            mn = np.minimum(mn, world.min(0))
            mx = np.maximum(mx, world.max(0))
            continue
        kind = int(model.geom_type[g])
        size = np.asarray(model.geom_size[g], float)
        if kind == kinds.mjGEOM_MESH:
            mesh = int(model.geom_dataid[g])
            start = int(model.mesh_vertadr[mesh])
            count = int(model.mesh_vertnum[mesh])
            vertices = np.asarray(model.mesh_vert[start:start + count], float)
            world = vertices @ rot.T + pos
            lo, hi = world.min(axis=0), world.max(axis=0)
        else:
            center = pos
            if kind == kinds.mjGEOM_SPHERE:
                extent = np.full(3, size[0])
            elif kind == kinds.mjGEOM_BOX:
                extent = np.abs(rot) @ size
            elif kind == kinds.mjGEOM_ELLIPSOID:
                extent = np.linalg.norm(rot * size, axis=1)
            elif kind in (kinds.mjGEOM_CAPSULE, kinds.mjGEOM_CYLINDER):
                axis = np.abs(rot[:, 2])
                radial = (np.ones(3) if kind == kinds.mjGEOM_CAPSULE
                          else np.sqrt(np.maximum(0.0, 1.0 - axis ** 2)))
                extent = size[0] * radial + size[1] * axis
            else:
                # Planes and heightfields retain MuJoCo's bounding envelope.
                # MuJoCo 2.3 has no geom_aabb; use hfield_size or a huge plane box.
                if hasattr(model, "geom_aabb"):
                    local = np.asarray(model.geom_aabb[g], float)
                    c, h = local[:3], local[3:]
                elif kind == kinds.mjGEOM_HFIELD:
                    hs = model.hfield_size[int(model.geom_dataid[g])]
                    c = np.array([0.0, 0.0, (hs[2] - hs[3]) / 2])
                    h = np.array([hs[0], hs[1], (hs[2] + hs[3]) / 2])
                elif kind == kinds.mjGEOM_PLANE:
                    c, h = np.array([0.0, 0.0, -5e9]), np.array([1e10, 1e10, 5e9])
                else:
                    raise ValueError(f"Unsupported MuJoCo geom type: {kind}")
                center = pos + rot @ c
                extent = np.abs(rot) @ h
            lo, hi = center - extent, center + extent
        mn = np.minimum(mn, lo)
        mx = np.maximum(mx, hi)
    if not np.all(np.isfinite(mn)):
        return None
    return mn, mx


# ── Arm reach ────────────────────────────────────────────────────────────────


def measured_horizontal_reach(model, data, base_body_id: int,
                              work_z=None, samples: int = 512) -> float:
    """Horizontal arm reach in m, from forward kinematics over random joint samples.

    For placement, where ``measured_arm_reach`` is too loose: that sum
    includes a vertical mount pedestal. Samples the subtree's limited joints
    uniformly with a fixed seed (so probes reproduce), runs
    ``mj_kinematics`` only, and takes the largest horizontal distance from
    the base to the arm tip; qpos is restored. ``work_z`` (world z) keeps
    only samples within 0.25 m of the work plane, i.e. reach at the bench,
    not stretched overhead; if none qualify it retries without the filter.
    Falls back to ``measured_arm_reach`` when the subtree has no limited
    joints (a mocap arm).

    512 uniform samples read about 2-5% under the true envelope,
    inside the caller's 0.9 clamp margin; switch to Sobol if calibration
    shows misses."""
    base = int(base_body_id)
    sweep = _fk_leaf_sweep(model, data, base, samples)
    if sweep is None:
        return measured_arm_reach(model, base)
    bx, by, tips = sweep
    keep = tips
    if work_z is not None and tips.size:
        keep = tips[np.abs(tips[:, 2] - float(work_z)) <= 0.25]
    best = (float(np.max(np.hypot(keep[:, 0] - bx, keep[:, 1] - by)))
            if keep.size else 0.0)
    # a too-strict work_z band (or a stub arm) must not report reach 0 —
    # fall back to the unfiltered horizontal max, then the envelope
    if best <= 0.0 and work_z is not None:
        return measured_horizontal_reach(model, data, base, work_z=None,
                                         samples=samples)
    return best if best > 0.0 else measured_arm_reach(model, base)


def measured_vertical_reach_band(model, data, base_body_id: int,
                                 samples: int = 512):
    """World ``(z_lo, z_hi)`` the arm tip reaches in a joint sweep, or None.

    Uses the same tip, sweep and seed as ``measured_horizontal_reach``, so
    the two describe one envelope. A seat outside this band is unreachable
    however close it is horizontally, so it is safe to reject. A seat inside
    is not thereby reachable: radius and band are separate maxima, so
    together they bound a cylinder, not the reachable volume."""
    sweep = _fk_leaf_sweep(model, data, base_body_id, samples)
    if sweep is None:
        return None
    tips = sweep[2]
    if tips.size == 0:
        return None
    return float(tips[:, 2].min()), float(tips[:, 2].max())


def _fk_leaf_sweep(model, data, base_body_id: int, samples: int):
    """``(bx, by, tips Nx3)``: leaf world positions over ``samples`` random joint draws.

    Samples the subtree's ranged non-free joints with a fixed seed so probes
    reproduce, and restores qpos. None when there are no such joints. Both reach
    reads share it, so radius and band describe the same arm."""
    import mujoco
    base = int(base_body_id)
    sub = set(_subtree_body_ids(model, base))
    jids = [j for j in range(int(model.njnt))
            if int(model.jnt_bodyid[j]) in sub and int(model.jnt_bodyid[j]) != base
            and int(model.jnt_type[j]) in (int(mujoco.mjtJoint.mjJNT_HINGE),
                                           int(mujoco.mjtJoint.mjJNT_SLIDE))
            and bool(model.jnt_limited[j])]
    if not jids:
        return None
    leaf = _chain_leaf(model, base, sub)
    q0 = np.array(data.qpos, dtype=float)
    rng = np.random.default_rng(0)
    lo = np.array([float(model.jnt_range[j][0]) for j in jids])
    hi = np.array([float(model.jnt_range[j][1]) for j in jids])
    adr = [int(model.jnt_qposadr[j]) for j in jids]
    bx = by = None
    tips = []
    try:
        for _ in range(int(samples)):
            q = lo + rng.random(len(jids)) * (hi - lo)
            for a, v in zip(adr, q):
                data.qpos[a] = float(v)
            mujoco.mj_kinematics(model, data)
            if bx is None:
                bx, by = float(data.xpos[base][0]), float(data.xpos[base][1])
            tips.append(np.array(data.xpos[int(leaf)], dtype=float))
    finally:
        data.qpos[:] = q0
        mujoco.mj_kinematics(model, data)
    return bx, by, np.asarray(tips, dtype=float)


def measured_arm_reach(model, base_body_id: int) -> float:
    """Upper bound on arm reach in m, from the model's kinematic tree.

    The largest sum of link offsets (``body_pos`` norms) along any chain from
    ``base_body_id`` to a leaf of its subtree; no IK and no hardcoded value.
    It counts a vertical mount pedestal too, so it overstates horizontal reach;
    placement uses ``measured_horizontal_reach``."""
    base = int(base_body_id)
    sub = set(_subtree_body_ids(model, base))

    def _chain(bid: int) -> float:
        total = 0.0
        for _ in range(64):
            if bid == base or bid <= 0:
                return total
            total += float(np.linalg.norm(model.body_pos[bid]))
            bid = int(model.body_parentid[bid])
        return total

    return max((_chain(b) for b in sub if b != base), default=0.0)


def reach_clamped_rect(rect, base_xy, reach, margin: float = 0.9):
    """Clamp a workspace rect ``((xlo, xhi), (ylo, yhi))`` to the arm's reach.

    Intersects the rect with the bounding square of the disk of radius
    ``margin * reach`` around ``base_xy``, clamping all four edges. Returns
    None, and the caller keeps the declared box, if the result is empty,
    reach is not positive, or the clamped rect's point nearest the base lies
    outside the disk (a rect overlapping only a corner of the square).

    The kept rect still has corners outside the disk; the
    placement clamp pulls individual points back into reach."""
    try:
        (xlo, xhi), (ylo, yhi) = rect
        r = float(margin) * float(reach)
        if r <= 0.0:
            return None
        bx, by = float(base_xy[0]), float(base_xy[1])
        out = ((max(float(xlo), bx - r), min(float(xhi), bx + r)),
               (max(float(ylo), by - r), min(float(yhi), by + r)))
        if out[0][1] <= out[0][0] or out[1][1] <= out[1][0]:
            return None
        nx = min(max(bx, out[0][0]), out[0][1])
        ny = min(max(by, out[1][0]), out[1][1])
        if float(np.hypot(nx - bx, ny - by)) > r:
            return None
        return out
    except (TypeError, ValueError, IndexError):
        return None


# ── IK and grasp feasibility ─────────────────────────────────────────────────


def ik_position_feasible(model, data, base_body_id: int, target,
                         *, tol: float = 0.02, iters: int = 120,
                         damping: float = 1e-2, return_qpos: bool = False,
                         site_id: int | None = None, joint_ids=None, diagnostics: dict | None = None):
    """Position-only IK check: can the arm tip reach world point ``target``?

    Damped least squares on the subtree's limited hinge and slide joints,
    clamped to joint limits every step; qpos is restored afterwards. The tip
    is ``site_id`` (e.g. a descriptor's TCP site) if given, else the leaf body
    at the end of the longest chain, an approximation. ``joint_ids`` restricts
    the solve to those joints, which must be distinct limited joints of the
    subtree. No orientation, grasp or collision check.

    Returns True within ``tol`` m, False if ``iters`` iterations do not get
    there, None if it cannot answer (no limited joints, e.g. a mocap arm; an
    invalid ``site_id`` or ``joint_ids``; a solver error).
    ``return_qpos=True`` returns ``(verdict, qpos)``, with the converged full
    qpos (before the restore) so a caller can collision-check it, else None.
    ``diagnostics``, if given, is cleared and filled with details of the solve.

    tol=0.02 m to the prop center; the wrist and finger offsets
    cover the last centimeters of a real grasp. Tighten to a site-accurate
    solve if grasp calibration needs it. Orientation is checked by
    ``ik_pose_feasible``."""
    import mujoco
    if diagnostics is not None:
        diagnostics.clear()
        diagnostics.update(query="position_only", frame="world", collision_checked=False,
                           orientation_checked=False, method="damped_least_squares",
                           tolerance_m=float(tol), iteration_limit=int(iters), iterations=0,
                           damping=float(damping), termination="invalid_native_binding")
    base = int(base_body_id)
    sub = set(_subtree_body_ids(model, base))
    all_jids = [j for j in range(int(model.njnt))
                if int(model.jnt_bodyid[j]) in sub
                and int(model.jnt_type[j]) in (int(mujoco.mjtJoint.mjJNT_HINGE),
                                               int(mujoco.mjtJoint.mjJNT_SLIDE))
                and bool(model.jnt_limited[j])]
    if joint_ids is not None:
        selected = [int(j) for j in joint_ids]
        if len(set(selected)) != len(selected) or not set(selected) <= set(all_jids):
            return (None, None) if return_qpos else None
        jids = selected
    else:
        _finger_tokens = ("finger", "left_outer", "right_outer", "gripper_joint")
        _base_prefixes = ("mobilebase", "base_")
        jids = []
        for j in all_jids:
            jname = str(mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_JOINT, j) or "").lower()
            if any(tok in jname for tok in _finger_tokens):
                continue
            if jname.startswith(_base_prefixes):
                continue
            jids.append(j)
    if not jids:
        return (None, None) if return_qpos else None
    if site_id is not None:
        site_id = int(site_id)
        if not 0 <= site_id < model.nsite or int(model.site_bodyid[site_id]) not in sub:
            return (None, None) if return_qpos else None
    else:
        _tcp_hints = ("grip_site", "right_center", "tcp", "eef", "pinch", "gripper")
        for _hint in _tcp_hints:
            _matches = []
            for _s in range(int(model.nsite)):
                if int(model.site_bodyid[_s]) not in sub:
                    continue
                _snm = str(mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_SITE, _s) or "").lower()
                if _hint in _snm and "cylinder" not in _snm and "target" not in _snm:
                    _exact = 1 if (_snm == _hint or _snm.endswith("_" + _hint) or _snm.endswith(_hint)) else 0
                    _matches.append((_exact, _s))
            if _matches:
                _matches.sort(key=lambda t: (-t[0], t[1]))
                site_id = _matches[0][1]
                break
    leaf = _chain_leaf(model, base, sub) if site_id is None else None
    adr = [int(model.jnt_qposadr[j]) for j in jids]
    dof = [int(model.jnt_dofadr[j]) for j in jids]
    lo = np.array([float(model.jnt_range[j][0]) for j in jids])
    hi = np.array([float(model.jnt_range[j][1]) for j in jids])
    tgt = np.asarray([float(v) for v in target[:3]], dtype=float)
    q0 = np.array(data.qpos, dtype=float)
    if diagnostics is not None:
        diagnostics.update(base_body_id=base, site_id=site_id, leaf_body_id=leaf,
                           joint_ids=jids, seed_qpos=q0[adr].tolist(),
                           joint_ranges=np.column_stack((lo, hi)).tolist(),
                           target_world_m=tgt.tolist(), best_residual_m=None)
    q_init = np.clip(q0[adr], lo, hi)
    mid = 0.5 * (lo + hi)
    span = hi - lo
    alt = np.where(np.arange(len(jids)) % 2 == 0, 1.0, -1.0)
    restart_1 = (
        np.clip(mid + 0.25 * span * alt, lo, hi)
        if float(np.linalg.norm(mid - q_init)) < 0.05
        else mid
    )
    restart_2 = np.clip(0.5 * (q_init + mid) + 0.2 * span * alt, lo, hi)
    seeds = (q_init, restart_1, restart_2)
    best_res: float | None = None
    best_qpos = q0.copy()
    total_iters = 0
    try:
        for restart_idx, seed_vec in enumerate(seeds):
            if restart_idx > 0:
                data.qpos[:] = q0
                for a, v in zip(adr, seed_vec):
                    data.qpos[a] = float(v)
            for _ in range(int(iters)):
                mujoco.mj_kinematics(model, data)
                mujoco.mj_comPos(model, data)
                position = data.xpos[leaf] if site_id is None else data.site_xpos[site_id]
                err = tgt - np.asarray(position, dtype=float)
                residual = float(np.linalg.norm(err))
                if best_res is None or residual < best_res:
                    best_res = residual
                    best_qpos = np.array(data.qpos, dtype=float)
                if diagnostics is not None:
                    diagnostics.update(iterations=total_iters, final_residual_m=residual,
                                       best_residual_m=best_res, restarts=restart_idx)
                if residual < float(tol):
                    if diagnostics is not None:
                        diagnostics["termination"] = "converged"
                    if return_qpos:
                        return True, np.array(data.qpos, dtype=float)
                    return True
                total_iters += 1
                jacp = np.zeros((3, int(model.nv)))
                if site_id is None:
                    mujoco.mj_jacBody(model, data, jacp, None, int(leaf))
                else:
                    mujoco.mj_jacSite(model, data, jacp, None, site_id)
                J = jacp[:, dof]
                dq = J.T @ np.linalg.solve(
                    J @ J.T + float(damping) * np.eye(3), err)
                n = float(np.linalg.norm(dq))
                if n > 0.2:
                    dq = dq * (0.2 / n)
                q = np.clip(np.array([data.qpos[a] for a in adr]) + dq, lo, hi)
                for a, v in zip(adr, q):
                    data.qpos[a] = float(v)
            mujoco.mj_kinematics(model, data)
            position = data.xpos[leaf] if site_id is None else data.site_xpos[site_id]
            residual = float(np.linalg.norm(tgt - position))
            if best_res is None or residual < best_res:
                best_res = residual
                best_qpos = np.array(data.qpos, dtype=float)
        data.qpos[:] = best_qpos
        if diagnostics is not None:
            diagnostics.update(iterations=total_iters, final_residual_m=best_res,
                               best_residual_m=best_res, restarts=len(seeds) - 1,
                               termination="iteration_limit")
        return (False, None) if return_qpos else False
    except Exception as exc:
        if diagnostics is not None:
            diagnostics.update(termination="solver_error", error=f"{type(exc).__name__}: {exc}")
        return (None, None) if return_qpos else None
    finally:
        if diagnostics is not None:
            q = np.asarray(data.qpos)[adr]
            diagnostics["final_joint_qpos"] = q.tolist()
            diagnostics["at_joint_limit"] = [j for j, v, low, high in zip(jids, q, lo, hi)
                                             if min(abs(v-low), abs(v-high)) <= 1e-6]
        data.qpos[:] = q0
        mujoco.mj_kinematics(model, data)


def ik_pose_feasible(model, data, base_body_id: int, target_pos, target_mat,
                     *, pos_tol: float = 0.02, rot_tol: float = 0.35,
                     iters: int = 160, damping: float = 1e-2,
                     return_qpos: bool = False):
    """6-DOF IK check: can the tip reach world ``target_pos`` with orientation
    ``target_mat`` (3x3 rotation matrix)?

    Damped least squares with the tip body's 6-row Jacobian (position and
    rotation), clamped to joint limits; qpos is restored afterwards. Succeeds
    when the position error is below ``pos_tol`` m and the rotation error
    below ``rot_tol`` rad. Returns None if the subtree has fewer than 6
    limited joints (an under-actuated arm cannot set orientation
    independently, so callers fall back to ``ik_position_feasible``) or on a
    solver error. ``return_qpos`` works as in ``ik_position_feasible``. This
    lets a grasp be judged from side and angled approaches, not only from
    above."""
    import mujoco
    base = int(base_body_id)
    sub = set(_subtree_body_ids(model, base))
    jids = [j for j in range(int(model.njnt))
            if int(model.jnt_bodyid[j]) in sub
            and int(model.jnt_type[j]) in (int(mujoco.mjtJoint.mjJNT_HINGE),
                                           int(mujoco.mjtJoint.mjJNT_SLIDE))
            and bool(model.jnt_limited[j])]
    if len(jids) < 6:            # can't guarantee a 6-DOF pose
        return (None, None) if return_qpos else None
    leaf = _chain_leaf(model, base, sub)
    adr = [int(model.jnt_qposadr[j]) for j in jids]
    dof = [int(model.jnt_dofadr[j]) for j in jids]
    lo = np.array([float(model.jnt_range[j][0]) for j in jids])
    hi = np.array([float(model.jnt_range[j][1]) for j in jids])
    tgt = np.asarray([float(v) for v in target_pos[:3]], dtype=float)
    Rt = np.asarray(target_mat, float).reshape(3, 3)
    q0 = np.array(data.qpos, dtype=float)
    try:
        for _ in range(int(iters)):
            mujoco.mj_kinematics(model, data)
            mujoco.mj_comPos(model, data)
            perr = tgt - np.asarray(data.xpos[int(leaf)], dtype=float)
            Rc = np.asarray(data.xmat[int(leaf)], float).reshape(3, 3)
            q_err = np.zeros(4)
            mujoco.mju_mat2Quat(q_err, (Rt @ Rc.T).flatten())
            rerr = np.zeros(3)
            mujoco.mju_quat2Vel(rerr, q_err, 1.0)
            if (float(np.linalg.norm(perr)) < float(pos_tol)
                    and float(np.linalg.norm(rerr)) < float(rot_tol)):
                if return_qpos:
                    return True, np.array(data.qpos, dtype=float)
                return True
            jacp = np.zeros((3, int(model.nv)))
            jacr = np.zeros((3, int(model.nv)))
            mujoco.mj_jacBody(model, data, jacp, jacr, int(leaf))
            J = np.vstack((jacp[:, dof], jacr[:, dof]))
            e6 = np.concatenate((perr, rerr))
            dq = J.T @ np.linalg.solve(
                J @ J.T + float(damping) * np.eye(6), e6)
            n = float(np.linalg.norm(dq))
            if n > 0.2:
                dq = dq * (0.2 / n)
            q = np.clip(np.array([data.qpos[a] for a in adr]) + dq, lo, hi)
            for a, v in zip(adr, q):
                data.qpos[a] = float(v)
        return (False, None) if return_qpos else False
    except Exception:
        return (None, None) if return_qpos else None
    finally:
        data.qpos[:] = q0
        mujoco.mj_kinematics(model, data)


def grasp_feasible(model, data, base_body_id: int, target_body_id: int,
                   point=None, approach: str = "grasp",
                   collision_scope_body_id=None, blockers=None):
    """6-DOF grasp check over nine approach directions, with IK and contacts.

    ``approach="grasp"`` tries straight down, the four horizontal sides and
    the four 45-degree diagonals; any other value tries only straight down.
    For each direction, IK is solved for a pregrasp pose backed off along the
    approach axis and for the grasp pose (at the top for a downward approach,
    at mid-height for a horizontal one). Both solutions, and three points
    between them, must add no robot geom penetrating a scene geom deeper than
    1 mm. Contact with the target is allowed (that is the grasp), or only
    with ``collision_scope_body_id``'s subtree when given. Arms with fewer
    than 6 limited joints fall back to position-only IK.

    ``point`` grasps at an explicit interaction point (e.g. a lever) with a
    5 cm standoff. With both ``point`` and ``collision_scope_body_id``, the
    point must also face the robot: a horizontal ray from it toward the base
    must not hit the prop's own static parts. ``blockers``, if a list,
    receives the names of blocking bodies, ``"swept_path"`` or ``"ik"``.

    Returns True if some approach is reachable and collision-free, False if
    none is, None if unmeasurable (no target geoms, or IK could not answer
    for any approach).

    Down + 4 sides + 4 diagonals, with the wrist roll the
    shortest-arc rotation gives; sample explicit rolls only if calibration
    shows a grasp that roll misses."""
    import mujoco
    try:
        base = int(base_body_id)
        tsub = set(_subtree_body_ids(model, int(target_body_id)))
        gids = [g for b in tsub
                for g in range(int(model.body_geomadr[b]),
                               int(model.body_geomadr[b])
                               + int(model.body_geomnum[b]))]
        if not gids:
            return None
        mujoco.mj_kinematics(model, data)
        centers = np.array([data.geom_xpos[g] for g in gids], dtype=float)
        # Bounding-sphere tops float above elongated meshes, so this is a hover
        # clearance proxy, not a fingertip solve. Deliberate: true-AABB tops make
        # position-only IK condemn neighbours a vertical approach never touches.
        rb = np.array([float(model.geom_rbound[g]) for g in gids])
        height = max(0.0, float((centers[:, 2] + rb).max())
                     - float((centers[:, 2] - rb).min()))
        if point is not None:
            # Explicit interaction point (e.g. a lever): grasp at it, 5 cm standoff.
            cx, cy, top = (float(v) for v in point)
            standoff = 0.05
        else:
            cx, cy = (float(v) for v in centers[:, :2].mean(axis=0))
            top = float((centers[:, 2] + rb).max())
            standoff = min(0.15, max(0.05, height))
        rgeoms = set(int(g) for g in robot_geom_ids(model, base))
        # Waive contacts with only the named moving part, so IK cannot reach an
        # affordance through the rest of the prop's shell.
        waive = (set(_subtree_body_ids(model, int(collision_scope_body_id)))
                 if collision_scope_body_id is not None else tsub)

        # An affordance facing away from the robot is not engageable: the
        # horizontal ray from it toward the base must not hit the prop's own
        # static shell. The moving part is stepped over, other bodies do not
        # count, and an unmeasurable ray never blocks.
        if point is not None and collision_scope_body_id is not None:
            with suppress(Exception):
                bpos = np.asarray(data.xpos[base], float)
                to_base = bpos[:2] - np.array([cx, cy])
                nrm = float(np.linalg.norm(to_base))
                if nrm > 1e-6:
                    vec = np.array([to_base[0] / nrm, to_base[1] / nrm, 0.0])
                    org = np.array([cx, cy, top]) + vec * 1e-3
                    gid = np.zeros(1, dtype=np.int32)
                    for _hop in range(8):  # step past moving-part hits
                        hit = mujoco.mj_ray(model, data, org, vec, None, 1,
                                            -1, gid)
                        if hit < 0 or int(gid[0]) < 0:
                            break  # open air toward the base — engageable
                        hb = int(model.geom_bodyid[int(gid[0])])
                        if hb not in tsub:
                            break  # first non-self hit — facing is clear
                        if hb not in waive:
                            return False  # own static shell blocks the way
                        org = org + vec * (float(hit) + 1e-3)

        def _offending_pairs(qpos_vec):
            """Robot-scene geom pairs penetrating > 1 mm at ``qpos_vec``, waived bodies excluded."""
            snap = np.array(data.qpos, dtype=float)
            try:
                data.qpos[:] = qpos_vec
                mujoco.mj_forward(model, data)
                pairs = set()
                for i in range(int(data.ncon)):
                    c = data.contact[i]
                    if float(c.dist) > -1e-3:
                        continue  # touching, not penetrating
                    g1, g2 = int(c.geom1), int(c.geom2)
                    if (g1 in rgeoms) == (g2 in rgeoms):
                        continue  # robot-robot / scene-scene
                    other = g2 if g1 in rgeoms else g1
                    if int(model.geom_bodyid[other]) in waive:
                        continue
                    pairs.add((min(g1, g2), max(g1, g2)))
                return pairs
            finally:
                data.qpos[:] = snap
                mujoco.mj_kinematics(model, data)

        # Only new pairs count; resting contacts (the mount on the bench) are baseline.
        baseline = _offending_pairs(np.array(data.qpos, dtype=float))

        def _solution_collides(qsol) -> bool:
            return bool(_offending_pairs(qsol) - baseline)

        # Each approach is a full SE(3) pose with the pregrasp backed off along
        # the approach axis; accept if any approach solves grasp and pregrasp
        # collision-free. Arms with < 6 ranged joints use position-only IK.
        # Down + 4 sides + 4 diagonals, shortest-arc wrist roll;
        # sample explicit rolls only if calibration shows a grasp that roll misses.
        _bottom = float((centers[:, 2] - rb).min())
        _mid = 0.5 * (top + _bottom)
        # A grasp tries all nine directions; a push keeps only top-down.
        _down = np.array([0.0, 0.0, -1.0])
        _dirs = [_down]
        if approach == "grasp":
            for _ax, _ay in ((1.0, 0.0), (-1.0, 0.0), (0.0, 1.0), (0.0, -1.0)):
                _h = np.array([_ax, _ay, 0.0])
                _dirs.append(_h)
                _dirs.append((_h + _down) / float(np.linalg.norm(_h + _down)))
        _a_world = _gripper_approach_world(model, data, base)
        _leaf = _chain_leaf(model, base, set(_subtree_body_ids(model, base)))
        mujoco.mj_kinematics(model, data)
        _R_leaf = np.asarray(data.xmat[int(_leaf)], float).reshape(3, 3)
        _measurable = False
        for _d in _dirs:
            _d = np.asarray(_d, float)
            _d = _d / (float(np.linalg.norm(_d)) or 1.0)
            # Grasp height: top for a downward approach, mid-body for a horizontal one.
            _gz = (top if point is not None
                   else _mid + (top - _mid) * max(0.0, -float(_d[2])))
            _gp = np.array([cx, cy, _gz])
            _pre = _gp - _d * standoff        # back off along the approach axis
            _Rt = (_shortest_arc(_a_world, _d) @ _R_leaf
                   if _a_world is not None else None)
            if _Rt is not None:
                _v, q = ik_pose_feasible(
                    model, data, base, _pre, _Rt, return_qpos=True)
                _v2, _q = ik_pose_feasible(
                    model, data, base, _gp, _Rt, return_qpos=True)
            else:
                _v = _v2 = None
            if _v is None or _v2 is None:    # under-actuated → position-only
                _v, q = ik_position_feasible(
                    model, data, base, _pre, return_qpos=True)
                _v2, _q = ik_position_feasible(
                    model, data, base, _gp, return_qpos=True)
            if _v is None or _v2 is None:
                continue  # unmeasurable family — try the next
            _measurable = True
            if _v and _v2:
                _c = _offending_pairs(q) - baseline
                _c2 = _offending_pairs(_q) - baseline
                if (not _c and not _c2
                        # Also check the path between them; only a winner pays for it.
                        and _segment_collision_free(q, _q,
                                                    _solution_collides)):
                    return True  # a collision-free 6-DOF approach exists
                # Name what blocked in the caller's list (None skips this).
                if blockers is not None:
                    if _c or _c2:
                        for _g, _g2 in (_c | _c2):
                            _other = (_g2 if _g in rgeoms else _g)
                            _nm = (mujoco.mj_id2name(
                                model, mujoco.mjtObj.mjOBJ_BODY,
                                int(model.geom_bodyid[_other]))
                                or f"body{int(model.geom_bodyid[_other])}")
                            if _nm not in blockers:
                                blockers.append(_nm)
                    elif "swept_path" not in blockers:
                        blockers.append("swept_path")
            elif blockers is not None and "ik" not in blockers:
                blockers.append("ik")
        return False if _measurable else None
    except Exception:
        return None


def _gripper_approach_world(model, data, base_body_id: int):
    """Unit gripper approach axis (palm → fingertip) in world frame, or None if degenerate."""
    import mujoco
    try:
        base = int(base_body_id)
        sub = set(_subtree_body_ids(model, base))
        leaf = _chain_leaf(model, base, sub)
        kids = {}
        for b in sub:
            kids.setdefault(int(model.body_parentid[b]), []).append(b)
        palm, b = int(leaf), int(leaf)
        for _ in range(64):
            b = int(model.body_parentid[b])
            if b not in sub or b == base:
                break
            if len(kids.get(b, [])) >= 2:
                palm = b
                break
        mujoco.mj_kinematics(model, data)
        a = (np.asarray(data.xpos[int(leaf)], float)
             - np.asarray(data.xpos[int(palm)], float))
        n = float(np.linalg.norm(a))
        return None if n < 1e-6 else a / n
    except Exception:
        return None


def _shortest_arc(a, b):
    """3x3 rotation mapping unit ``a`` onto unit ``b`` (Rodrigues, minimal
    angle). Identity when aligned; a 180° flip about an arbitrary
    perpendicular when antiparallel."""
    a = np.asarray(a, float) / (np.linalg.norm(a) or 1.0)
    b = np.asarray(b, float) / (np.linalg.norm(b) or 1.0)
    v = np.cross(a, b)
    c = float(np.dot(a, b))
    if c > 1.0 - 1e-9:
        return np.eye(3)
    if c < -1.0 + 1e-9:
        perp = np.cross(a, np.array([1.0, 0.0, 0.0]))
        if float(np.linalg.norm(perp)) < 1e-6:
            perp = np.cross(a, np.array([0.0, 1.0, 0.0]))
        perp = perp / (np.linalg.norm(perp) or 1.0)
        return 2.0 * np.outer(perp, perp) - np.eye(3)
    vx = np.array([[0.0, -v[2], v[1]],
                   [v[2], 0.0, -v[0]],
                   [-v[1], v[0], 0.0]])
    return np.eye(3) + vx + vx @ vx * (1.0 / (1.0 + c))


def _segment_collision_free(q1, q2, collides,
                            samples=(0.25, 0.5, 0.75)) -> bool:
    """True if no interpolated qpos between ``q1`` and ``q2`` collides.

    Linear interpolation is exact here: only arm hinge/slide joints differ
    between the two IK solutions, so free-joint quaternions are untouched."""
    q1 = np.asarray(q1, float)
    q2 = np.asarray(q2, float)
    return not any(collides(q1 + t * (q2 - q1)) for t in samples)


def gripper_envelope_radius(model, data, base_body_id: int):
    """Radius in m of the hand's geometry around the palm; None if unmeasurable.

    The palm is the first ancestor of the chain leaf with two or more child
    bodies. The radius is the max over the palm subtree's geoms of
    ``|geom_center - palm_origin| + geom_rbound``. It is the spacing a pick
    target needs from its neighbors: props spaced only by their footprints
    block each other's grasps."""
    import mujoco
    try:
        base = int(base_body_id)
        sub = set(_subtree_body_ids(model, base))
        leaf = _chain_leaf(model, base, sub)
        # Anchor at the palm (first branching ancestor) so the envelope spans the
        # whole hand; the chain leaf may be a single finger pad.
        kids = {}
        for b in sub:
            kids.setdefault(int(model.body_parentid[b]), []).append(b)
        anchor, b = int(leaf), int(leaf)
        for _ in range(64):
            b = int(model.body_parentid[b])
            if b not in sub or b == base:
                break
            if len(kids.get(b, [])) >= 2:
                anchor = b
                break
        asub = set(_subtree_body_ids(model, int(anchor)))
        gids = [g for bb in asub
                for g in range(int(model.body_geomadr[bb]),
                               int(model.body_geomadr[bb])
                               + int(model.body_geomnum[bb]))]
        if not gids:
            return None
        mujoco.mj_kinematics(model, data)
        ap = np.asarray(data.xpos[int(anchor)], dtype=float)
        return float(max(
            float(np.linalg.norm(np.asarray(data.geom_xpos[g], dtype=float)
                                 - ap)) + float(model.geom_rbound[g])
            for g in gids))
    except Exception:
        return None


# ── Grasp sites and affordance points ────────────────────────────────────────


def is_grasp_site(name) -> bool:
    """Whether an MJCF site name marks a grasp point.

    True if the name contains ``grasp`` or starts with ``handle``
    (case-insensitive), e.g. ``handle_grasp``, ``grasp_rim``, ``handle``.
    Asset authors mark grasp points this way in the asset's own files, and
    every reader uses this function rather than asset names. Other sites
    (``pour_site``, ``top_surface``, ``lever_grip``) are plain landmarks."""
    n = str(name or "").lower()
    return "grasp" in n or n.startswith("handle")


def grasp_site_points(model, data, target_body_id: int) -> list:
    """Grasp sites in ``target_body_id``'s subtree, as
    ``[(site_name, world_xyz, site_body_id)]`` for every site matching
    :func:`is_grasp_site`. Empty if the asset declares none (whole-body
    checks then apply) or on error."""
    import mujoco
    out = []
    try:
        mujoco.mj_kinematics(model, data)
        sub = set(_subtree_body_ids(model, int(target_body_id)))
        for si in range(int(model.nsite)):
            sb = int(model.site_bodyid[si])
            if sb not in sub:
                continue
            nm = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_SITE, si)
            if nm and is_grasp_site(nm):
                out.append((nm, [float(v) for v in data.site_xpos[si]], sb))
    except Exception:
        return []
    return out


def affordance_points(model, data, body_id: int) -> list:
    """Points the arm may need to touch on a prop, from simulator state.

    The root body's world position (row ``"root"``), plus for each hinge or
    slide joint in the subtree the world center of its moving part's geometry
    (``_moving_part_center``): a toaster's lever tab or a door's handle, which
    can sit far from the joint anchor. A limited joint also gets the point at
    each end of its range (``<joint>@lo`` and ``<joint>@hi``, by forward
    kinematics with qpos restored), so feasibility can cover any initial or
    goal state. Returns ``[(name, [x, y, z], moving_body_id)]``; the body id
    (the root for ``"root"``) lets callers limit collision waivers to that
    part."""
    import mujoco
    base = int(body_id)
    pts = [("root", [float(v) for v in data.xpos[base]], base)]
    swept = []
    for b in _subtree_body_ids(model, base):
        jadr, jnum = int(model.body_jntadr[b]), int(model.body_jntnum[b])
        for j in range(jadr, jadr + jnum):
            if int(model.jnt_type[j]) not in (
                    int(mujoco.mjtJoint.mjJNT_HINGE),
                    int(mujoco.mjtJoint.mjJNT_SLIDE)):
                continue
            name = mujoco.mj_id2name(
                model, mujoco.mjtObj.mjOBJ_JOINT, j) or f"joint_{j}"
            jb = int(model.jnt_bodyid[j])
            pts.append((name, _moving_part_center(model, data, jb), jb))
            if bool(model.jnt_limited[j]):
                swept.append((name, j, jb))
    if swept:
        q0 = np.array(data.qpos, dtype=float)
        try:
            for name, j, jb in swept:
                a = int(model.jnt_qposadr[j])
                for tag, qv in (("lo", float(model.jnt_range[j][0])),
                                ("hi", float(model.jnt_range[j][1]))):
                    data.qpos[:] = q0
                    data.qpos[a] = qv
                    mujoco.mj_kinematics(model, data)
                    pts.append((f"{name}@{tag}",
                                _moving_part_center(model, data, jb), jb))
        finally:
            data.qpos[:] = q0
            mujoco.mj_kinematics(model, data)
    return pts


def _moving_part_center(model, data, jb: int) -> list:
    """World centre of the joint body's subtree geometry (AABB of centres ± rbound).

    The joint anchor can sit far from the part (a lever tab ~17 cm away). Falls
    back to the body origin when the subtree has no geoms."""
    gids = [g for b in _subtree_body_ids(model, jb)
            for g in range(int(model.body_geomadr[b]),
                           int(model.body_geomadr[b])
                           + int(model.body_geomnum[b]))]
    if not gids:
        return [float(v) for v in data.xpos[int(jb)]]
    c = np.array([data.geom_xpos[g] for g in gids], dtype=float)
    rb = np.array([float(model.geom_rbound[g]) for g in gids])[:, None]
    lo = (c - rb).min(axis=0)
    hi = (c + rb).max(axis=0)
    return [float(v) for v in (lo + hi) / 2.0]


def selected_affordance_point(model, data, target_body_id: int, *,
                              affordance_name: str = "",
                              semantic_geom_name: str = ""):
    """Resolve one declared part selector to ``(xyz, part_body_id, source)``.

    Give exactly one of ``semantic_geom_name`` (source ``"geom"``) or
    ``affordance_name``: a site name (``"site"``) or a name from
    :func:`affordance_points` (``"site_or_joint"``). Returns None otherwise,
    or if the part is not in the target's subtree or the name is ambiguous."""
    import mujoco
    if bool(affordance_name) == bool(semantic_geom_name):
        return None
    body = int(target_body_id)
    mujoco.mj_kinematics(model, data)
    if semantic_geom_name:
        gid = mujoco.mj_name2id(
            model, mujoco.mjtObj.mjOBJ_GEOM, str(semantic_geom_name))
        if gid < 0 or gid not in body_geom_ids(model, body):
            return None
        return ([float(v) for v in data.geom_xpos[gid]],
                int(model.geom_bodyid[gid]), "geom")
    # Explicit selection does not require an English grasp/handle name.
    sid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, str(affordance_name))
    if sid >= 0:
        owner = int(model.site_bodyid[sid])
        if owner not in _subtree_body_ids(model, body):
            return None
        return ([float(v) for v in data.site_xpos[sid]], owner, "site")
    matches = [p for p in affordance_points(model, data, body)
               if p[0] == affordance_name]
    if len(matches) != 1:
        return None
    return (list(matches[0][1]), int(matches[0][2]), "site_or_joint")


# ── Camera frustum ───────────────────────────────────────────────────────────


class _CameraBasis(tuple):
    """3-tuple ``(cpos, R, tan_half_fovy)`` carrying default offscreen ``aspect``."""

    aspect: float = 4.0 / 3.0


def camera_basis(model, data, cam_name):
    """``(cpos (3,), R (3, 3), tan_half_fovy)`` of a named camera; None if unknown.

    Computed from the camera's body frame, so it is valid after
    ``mj_kinematics`` alone (``cam_xpos``/``cam_xmat`` are only filled by a
    full forward pass). Test points with :func:`point_in_frustum`, the full
    3D pinhole test; a horizontal-wedge approximation is wrong for a steeply
    pitched camera."""
    if not cam_name:
        return None
    try:
        import mujoco
        cid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_CAMERA,
                                str(cam_name))
        if cid < 0:
            return None
        bid = int(model.cam_bodyid[cid])
        bmat = np.asarray(data.xmat[bid], float).reshape(3, 3)
        cpos = (np.asarray(data.xpos[bid], float)
                + bmat @ np.asarray(model.cam_pos[cid], float))
        rq = np.zeros(9)
        mujoco.mju_quat2Mat(rq, np.asarray(model.cam_quat[cid], float))
        R = bmat @ rq.reshape(3, 3)
        half = float(np.tan(0.5 * np.deg2rad(float(model.cam_fovy[cid]))))
        out = _CameraBasis((cpos, R, half))
        with suppress(Exception):
            ow = float(model.vis.global_.offwidth)
            oh = float(model.vis.global_.offheight)
            if ow > 0.0 and oh > 0.0:
                out.aspect = ow / oh
        return out
    except Exception:
        return None


def point_in_frustum(basis, p, aspect: Optional[float] = None,
                     margin: float = 1.0) -> bool:
    """Whether world point ``p`` is inside the frustum from :func:`camera_basis`.

    Horizontal half-tan scales ``tan_half_fovy`` by ``aspect`` (defaulting to
    the model's offscreen ``offwidth / offheight`` when positive, else ``4/3``)
    and ``margin``."""
    cpos, R, half = basis[:3]
    if aspect is None:
        if len(basis) >= 4 and basis[3] is not None:
            aspect = float(basis[3])
        else:
            aspect = float(getattr(basis, "aspect", 4.0 / 3.0) or (4.0 / 3.0))
    else:
        aspect = float(aspect)
    if aspect <= 0.0:
        aspect = 4.0 / 3.0
    margin = float(margin)
    v = np.asarray(p, float) - cpos
    depth = float(-R[:, 2] @ v)
    if depth <= 1e-6:
        return False
    return (abs(float(R[:, 0] @ v)) <= depth * half * aspect * margin
            and abs(float(R[:, 1] @ v)) <= depth * half * margin)


# ── The robot's geoms and their clearance from fixed scene geoms ─────────────


def robot_geom_ids(model, base_body_id: int) -> set:
    """Geoms of the robot subtree plus those of rigid ancestors only it uses.

    A descriptor may name an arm root below its pedestal, so this climbs
    through parents that have no joint and no other child: a shared scene
    grouping is not robot geometry, and the world body never counts. Raises
    ValueError if ``base_body_id`` is the world body or out of range.
    """
    body = int(base_body_id)
    if not 0 < body < int(model.nbody):
        raise ValueError("Robot base must identify a native non-world body")
    geoms = body_geom_ids(model, body)
    while body > 0 and not int(model.body_jntnum[body]):
        parent = int(model.body_parentid[body])
        if (parent == 0 or int(model.body_jntnum[parent])
                or np.count_nonzero(model.body_parentid[1:] == parent) != 1):
            break
        start, count = int(model.body_geomadr[parent]), int(model.body_geomnum[parent])
        geoms.update(range(start, start + count))
        body = parent
    return geoms


def robot_geom_names(model, geom_ids) -> list:
    """Names for ``geom_ids``, ``geom<id>`` for unnamed ones, so contact
    partner names from ``stability.contact_partners`` can be matched against
    the robot's geoms."""
    out = []
    for g in sorted(int(x) for x in geom_ids):
        try:
            import mujoco
            nm = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_GEOM, g)
        except Exception:
            nm = None
        out.append(nm if nm else f"geom{g}")
    return out


def robot_static_clearance(model, data, base_body_id: int) -> dict:
    """Measure overlap between world-welded robot geoms and fixed scene geoms.

    MuJoCo makes no contacts between two bodies welded to the world, so a
    robot base sunk into a fixed counter is invisible to contact checks.
    Needs current transforms (``mj_forward``). Pairs that cannot collide
    (collision masks, explicit pairs and exclusions) and pairs with separated
    AABBs are skipped; the rest get a signed distance from
    ``mj_geomDistance``, or from MuJoCo's pair-collision functions on scratch
    data in bindings without it. Distances are capped at 1 cm, meshes are
    measured as their convex collision hulls, and without native CCD
    MuJoCo's MPR is reliable only near contact. Pairs outside
    primitive/convex/terrain geometry, and failed queries, count as unknown.

    Returns an evidence dict: ``status`` (``"complete"``, ``"partial"`` with
    unknown pairs, ``"unknown"`` on error), ``min_dist`` in m (negative for
    penetration), ``closest_pair`` and pair counts. This is geometric
    evidence, not contact generation or support certification.
    """
    evidence = {"status": "unknown", "method": "mj_geomDistance",
                "scope": "world-welded robot/scene collision geometry; convex meshes",
                "distance_cap_m": .01, "min_dist": None, "closest_pair": None,
                "eligible_pairs": 0, "bounds_separated_pairs": 0,
                "measured_pairs": 0, "nonpenetrating_pairs": 0,
                "unknown_pairs": 0, "unknown_examples": []}
    try:
        import mujoco
        evidence["mujoco_version"] = mujoco.__version__
        disable_ccd = getattr(mujoco.mjtDisableBit, "mjDSBL_NATIVECCD", None)
        enable_ccd = getattr(mujoco.mjtEnableBit, "mjENBL_NATIVECCD", None)
        native_ccd = (not bool(int(model.opt.disableflags) & int(disable_ccd))
                      if disable_ccd is not None else
                      bool(int(model.opt.enableflags) & int(enable_ccd))
                      if enable_ccd is not None else False)
        evidence["convex_distance_mode"] = "native_ccd" if native_ccd else "legacy_mpr_near_contact"
        for prefix in ("ccd", "mpr"):
            for suffix, cast in (("tolerance", float), ("iterations", int)):
                field = f"{prefix}_{suffix}"
                if hasattr(model.opt, field):
                    evidence[field] = cast(getattr(model.opt, field))
        distance_api = getattr(mujoco, "mj_geomDistance", None)
        collision_query = None
        if not callable(distance_api):
            evidence["method"] = "mjCOLLISIONFUNC"
        owned = robot_geom_ids(model, base_body_id)
        fixed = {g for g in range(int(model.ngeom))
                 if int(model.body_weldid[int(model.geom_bodyid[g])]) == 0}
        explicit = {tuple(sorted((int(a), int(b))))
                    for a, b in zip(model.pair_geom1, model.pair_geom2)}
        excluded = set(int(s) for s in model.exclude_signature)
        # MuJoCo 2.x stores one-based body IDs in exclusion signatures.
        exclude_offset = int(mujoco.mj_version() < 300)
        bounds = {}
        plane = int(mujoco.mjtGeom.mjGEOM_PLANE)
        terrain = {plane, int(mujoco.mjtGeom.mjGEOM_HFIELD)}
        convex = {int(getattr(mujoco.mjtGeom, "mjGEOM_" + name)) for name in
                  ("SPHERE", "CAPSULE", "ELLIPSOID", "CYLINDER", "BOX", "MESH")}

        def identity(geom):
            body = int(model.geom_bodyid[geom])
            return {"geom_id": geom, "geom_name": model.geom(geom).name or f"geom{geom}",
                    "body_id": body, "body_name": model.body(body).name or f"body{body}",
                    "geom_type": int(model.geom_type[geom])}

        for robot in sorted(owned & fixed):
            for scene in sorted(fixed - owned):
                pair = tuple(sorted((robot, scene)))
                if pair not in explicit:
                    if not ((int(model.geom_contype[robot]) & int(model.geom_conaffinity[scene]))
                            or (int(model.geom_contype[scene]) & int(model.geom_conaffinity[robot]))):
                        continue
                    b1, b2 = sorted((int(model.geom_bodyid[robot]), int(model.geom_bodyid[scene])))
                    if ((b1 + exclude_offset) << 16) + b2 + exclude_offset in excluded:
                        continue
                evidence["eligible_pairs"] += 1
                types = (int(model.geom_type[robot]), int(model.geom_type[scene]))
                if plane not in types:
                    r1 = float(model.geom_rbound[robot])
                    r2 = float(model.geom_rbound[scene])
                    if r1 > 0.0 and r2 > 0.0:
                        dx = float(data.geom_xpos[robot, 0] - data.geom_xpos[scene, 0])
                        dy = float(data.geom_xpos[robot, 1] - data.geom_xpos[scene, 1])
                        if float(np.hypot(dx, dy)) - r1 - r2 > .01:
                            evidence["bounds_separated_pairs"] += 1
                            continue
                    for geom in pair:
                        if geom not in bounds:
                            bounds[geom] = geoms_world_aabb(model, data, [geom])
                    a, b = bounds[robot], bounds[scene]
                    if a is not None and b is not None and (np.any(a[1] < b[0]) or np.any(b[1] < a[0])):
                        evidence["bounds_separated_pairs"] += 1
                        continue
                reason = None
                if not (all(t in convex for t in types)
                        or (any(t in terrain for t in types) and any(t in convex for t in types))):
                    reason = "Distance geometry outside supported primitive/convex/terrain scope"
                else:
                    try:
                        if callable(distance_api):
                            distance = float(distance_api(model, data, robot, scene, .01, None))
                        else:
                            if collision_query is None:
                                collision_query = _native_collision_query(model, data)
                            distance = collision_query(robot, scene, .01)
                        # MuJoCo 3.10 native CCD may report 0 (or no contact) for
                        # overlapping convex geoms with near-coincident origins.
                        if (native_ccd and distance in (None, 0.0) and all(t in convex for t in types)
                                and np.linalg.norm(data.geom_xpos[robot] - data.geom_xpos[scene])
                                <= float(model.opt.ccd_tolerance)):
                            raise ValueError("Native CCD zero distance within its origin tolerance is ambiguous")
                        if distance is None:
                            evidence["measured_pairs"] += 1
                            evidence["nonpenetrating_pairs"] += 1
                            continue
                        if not np.isfinite(distance):
                            raise ValueError("Native distance is not finite")
                        evidence["measured_pairs"] += 1
                        if evidence["min_dist"] is None or distance < evidence["min_dist"]:
                            evidence["min_dist"] = distance
                            evidence["closest_pair"] = {"robot": identity(robot), "scene": identity(scene)}
                    except Exception as exc:
                        reason = str(exc)
                if reason:
                    evidence["unknown_pairs"] += 1
                    if len(evidence["unknown_examples"]) < 3:
                        evidence["unknown_examples"].append({"robot": identity(robot),
                                                            "scene": identity(scene), "reason": reason})
        evidence["status"] = ("partial" if evidence["unknown_pairs"] else "complete")
    except Exception as exc:
        evidence["reason"] = str(exc)
    return evidence


def _native_collision_query(model, data):
    """Return ``query(g1, g2, margin)``: min native contact distance, or None for no contact.

    For bindings without mj_geomDistance. Calls the library's mjCOLLISIONFUNC
    table on scratch data; live contacts and model options are untouched.
    """
    import copy
    import ctypes
    import mujoco

    library = ctypes.CDLL(mujoco._functions.__file__)
    library.mj_version.restype = ctypes.c_int
    if library.mj_version() != mujoco.mj_version():
        raise RuntimeError("Native collision library/binding version mismatch")
    size = int(mujoco.mjtGeom.mjNGEOMTYPES)
    table = ((ctypes.c_void_p * size) * size).in_dll(library, "mjCOLLISIONFUNC")
    signature = ctypes.CFUNCTYPE(ctypes.c_int, ctypes.c_void_p, ctypes.c_void_p,
                                ctypes.c_void_p, ctypes.c_int, ctypes.c_int,
                                ctypes.c_double)
    scratch = copy.copy(data)
    scratch.ncon = 0
    for _ in range(mujoco.mjMAXCONPAIR):
        if mujoco.mj_addContact(model, scratch, mujoco.MjContact()):
            raise RuntimeError("Native collision contact buffer unavailable")
    # dist is the first field of mjContact; the native view provides its
    # address and stride, so allocation/layout follow the installed version.
    distances = scratch.contact.dist

    def query(g1, g2, margin):
        g1, g2 = sorted((g1, g2), key=lambda g: int(model.geom_type[g]))
        address = table[int(model.geom_type[g1])][int(model.geom_type[g2])]
        if not address:
            raise ValueError("Native collision callback unavailable for geometry pair")
        count = signature(address)(model._address, scratch._address,
                                   distances.ctypes.data, g1, g2, margin)
        if not 0 <= count <= mujoco.mjMAXCONPAIR:
            raise ValueError("Native collision callback returned invalid contact count")
        if count and not np.all(np.isfinite(distances[:count])):
            raise ValueError("Native collision distance is not finite")
        return float(np.min(distances[:count])) if count else None

    return query


# ── Reading the body tree ────────────────────────────────────────────────────


def _subtree_body_ids(model, body_id: int) -> list:
    """Sorted ids of ``body_id`` and all its descendants; for the world body, ``[0]``.

    MuJoCo orders parents before children, so one forward pass suffices."""
    if int(body_id) == 0:
        return [0]
    ids = {int(body_id)}
    for b in range(int(body_id) + 1, int(model.nbody)):
        if int(model.body_parentid[b]) in ids:
            ids.add(b)
    return sorted(ids)


def body_geom_ids(model, body_id: int) -> set:
    """Geom ids of ``body_id`` and all its descendants.

    Child bodies are included so an asset whose geoms sit on a welded child
    body still has its contacts found."""
    out: set = set()
    for b in _subtree_body_ids(model, body_id):
        gadr = int(model.body_geomadr[b])
        gnum = int(model.body_geomnum[b])
        out.update(range(gadr, gadr + gnum))
    return out


def _chain_leaf(model, base: int, sub=None) -> int:
    """Leaf body at the end of ``base``'s longest chain, the end-effector stand-in."""
    if sub is None:
        sub = set(_subtree_body_ids(model, int(base)))

    def _depth(bid: int) -> float:
        total, b = 0.0, bid
        for _ in range(64):
            if b == base or b <= 0:
                return total
            total += float(np.linalg.norm(model.body_pos[b]))
            b = int(model.body_parentid[b])
        return total

    return max((b for b in sub if b != base), key=_depth, default=int(base))


def _free_qpos_adr(model, body_id: int) -> Optional[int]:
    """qpos start index of ``body_id``'s free joint, or None if it has none."""
    import mujoco
    jadr = int(model.body_jntadr[body_id])
    jnum = int(model.body_jntnum[body_id])
    for j in range(jadr, jadr + jnum):
        if int(model.jnt_type[j]) == int(mujoco.mjtJoint.mjJNT_FREE):
            return int(model.jnt_qposadr[j])
    return None


def _free_dofadr(model, body_id: int) -> Optional[int]:
    """dof (qvel) start index of ``body_id``'s free joint, or None if it has none."""
    import mujoco
    jadr = int(model.body_jntadr[body_id])
    jnum = int(model.body_jntnum[body_id])
    for j in range(jadr, jadr + jnum):
        if int(model.jnt_type[j]) == int(mujoco.mjtJoint.mjJNT_FREE):
            return int(model.jnt_dofadr[j])
    return None

