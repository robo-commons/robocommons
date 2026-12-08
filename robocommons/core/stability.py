"""Physical stability facts for validation, from quaternion math and raw MuJoCo reads.

Nothing here uses a framework's prop classes, so the same checks apply to
any framework and any support fixture (table, counter, stove, tray).
RoboEval's ``PlacementMixin.is_stably_settled`` serves that framework's own
success predicates; validation uses this module.

- ``tilt_deg``: yaw-invariant angle between up axes, measured against the
  prop's stable orientations; ``TILT_TOL_DEG`` is the shared tolerance.
- ``collision_speed``: upper bound on the speed of the body's collision
  surface.
- ``contact_between`` / ``contact_partners``: contact reads.
- ``classify_physics_role``: whether a body's base falls under gravity.
- ``stability_verdict``: combines the facts into stable or not, with
  reasons; a prop that settled more than ``SINK_TOL_M`` below its placement
  also fails.
"""
from __future__ import annotations

from contextlib import suppress
from typing import Any, Iterable, Optional, Sequence

import numpy as np

# Tilt tolerance (degrees) shared by placement checks and validation.
TILT_TOL_DEG = 8.0
# A settled center this far below its intended z fell through or penetrated.
SINK_TOL_M = 0.01
# Instantaneous collision-surface speed bound. Finite geometry holds remain
# a separate, stricter displacement criterion; this is not an equilibrium proof.
REST_SPEED_TOL_M_S = 0.05
# Generalized-velocity tolerance (mixed units) for joint rest and placement
# heuristics; not interchangeable with the surface-speed bound above.
QVEL_REST_TOL = 0.05
# Position drift (m) below which a prop counts as not moving (quiesce_props).
REST_DRIFT_TOL_M = 2e-3


def _up_in_body(quat_wxyz: Sequence[float]) -> np.ndarray:
    """World up expressed in the body frame (R^T @ z_hat) — pure math."""
    from scipy.spatial.transform import Rotation as R
    w, x, y, z = [float(v) for v in quat_wxyz]
    return R.from_quat([x, y, z, w]).inv().apply([0.0, 0.0, 1.0])


def tilt_deg(quat_now_wxyz: Sequence[float],
             ref_quats_wxyz: Iterable[Any]) -> Optional[float]:
    """Yaw-invariant tilt (degrees) between the body's up axis now and in the nearest reference.

    Yaw is free on a horizontal support, so a full quaternion distance would
    flag every rotated-but-flat pose. ``ref_quats_wxyz`` entries are
    4-sequences or ``{"quat": (...)}`` dicts (the stable-orientations shape).
    None when there is no usable reference; the caller decides what that
    means."""
    refs = []
    for entry in ref_quats_wxyz or ():
        q = entry.get("quat") if isinstance(entry, dict) else entry
        if q is not None and len(q) == 4:
            refs.append(q)
    if not refs:
        return None
    u_now = _up_in_body(quat_now_wxyz)
    best = 180.0
    for q in refs:
        cosang = float(np.clip(np.dot(u_now, _up_in_body(q)), -1.0, 1.0))
        best = min(best, float(np.degrees(np.arccos(cosang))))
    return best


def freejoint_qvel_norm(physics: Any, body_elem: Any) -> Optional[float]:
    """Norm of a body's root free-joint velocity (6 DoF, mixed units), read via ``physics.bind``.

    None for a body without a free joint (a welded fixture) or when binding
    fails."""
    fj = getattr(getattr(body_elem, "mjcf", body_elem), "freejoint", None)
    if fj is None:
        return None
    try:
        return float(np.linalg.norm(np.asarray(physics.bind(fj).qvel, float)))
    except Exception:
        return None


def collision_speed(model: Any, data: Any, body_id: int) -> dict:
    """Native collision-surface speed upper bound in m/s; no state writes.

    Requires current native velocity/geometry transforms (mj_forward). A geom's
    centre velocity includes parent rotation and offset; its native bounding
    radius converts angular velocity to a conservative material-point speed.
    Missing evidence raises, never fabricates rest. Visual-only geoms do not
    contribute; explicit collision pairs remain eligible with inactive masks.
    """
    import mujoco
    from robocommons.core.control import body_geom_ids

    if not isinstance(model, mujoco.MjModel) or not isinstance(data, mujoco.MjData):
        raise TypeError("Collision speed requires native model/data")
    if (getattr(data, "model", model) is not model
            or data.qvel.shape != (model.nv,)):
        raise ValueError("Collision speed model/data do not match")
    if (isinstance(body_id, (bool, np.bool_)) or not isinstance(body_id, (int, np.integer))
            or not 0 < int(body_id) < model.nbody):
        raise ValueError("Collision speed requires a valid native body id")
    colliders = set(np.flatnonzero(model.geom_contype | model.geom_conaffinity))
    colliders.update(int(g) for g in model.pair_geom1)
    colliders.update(int(g) for g in model.pair_geom2)
    geoms = sorted(body_geom_ids(model, int(body_id)) & colliders)
    if not geoms:
        raise ValueError("Collision speed unverified: no native collision geometry")
    worst = None
    velocity = np.empty(6)
    for geom in geoms:
        radius = float(model.geom_rbound[geom])
        if not np.isfinite(radius) or radius <= 0:
            raise ValueError(f"Collision speed unverified: invalid radius for geom {geom}")
        mujoco.mj_objectVelocity(model, data, mujoco.mjtObj.mjOBJ_GEOM, geom, velocity, 0)
        if not np.all(np.isfinite(velocity)):
            raise ValueError(f"Collision speed unverified: nonfinite velocity for geom {geom}")
        angular = float(np.linalg.norm(velocity[:3]))
        linear = float(np.linalg.norm(velocity[3:]))
        bound = linear + radius * angular
        if not np.isfinite(bound):
            raise ValueError(f"Collision speed unverified: nonfinite bound for geom {geom}")
        if worst is None or bound > worst["bound_m_s"]:
            worst = {"bound_m_s": bound, "geom_id": int(geom),
                     "body_id": int(model.geom_bodyid[geom]), "linear_m_s": linear,
                     "angular_rad_s": angular, "radius_m": radius}
    return worst


def contact_between(physics: Any, geom_ids_a: Sequence[int],
                    geom_ids_b: Sequence[int]) -> bool:
    """True if any active contact pairs a geom in ``geom_ids_a`` with one in ``geom_ids_b``.

    ``physics`` is a dm_control-style wrapper (``.data``) or a raw
    ``MjData``. All placement code reads contacts through this."""
    a, b = set(int(g) for g in geom_ids_a), set(int(g) for g in geom_ids_b)
    if not a or not b:
        return False
    data = getattr(physics, "data", physics)
    for i in range(int(data.ncon)):
        c = data.contact[i]
        g1, g2 = int(c.geom1), int(c.geom2)
        if (g1 in a and g2 in b) or (g1 in b and g2 in a):
            return True
    return False


KINEMATIC_DYNAMIC = "kinematic_dynamic"   # base falls under gravity
COLLIDABLE_PINNED = "collidable_pinned"   # base held; seat precisely


def classify_physics_role(model: Any, data: Any, body_id: int, *,
                          lift: float = 0.5, steps: int = 150,
                          drop_threshold: float = 0.1) -> dict:
    """Classify a fixed base or measure a free base's fall on copied native data.

    No live pose, time, control or solver state is changed. Missing handles,
    constrained motion and inconclusive probes raise rather than inventing a
    pinned result. This describes native MuJoCo, not a framework's Python
    per-step clamps or the success of a later placement/settling operation.
    """
    import copy
    import mujoco
    from robocommons.core.control import _free_qpos_adr, _free_dofadr, body_geom_ids, _subtree_body_ids

    if not isinstance(model, mujoco.MjModel) or not isinstance(data, mujoco.MjData):
        raise TypeError("Physics role requires native MjModel and MjData handles")
    # Older native bindings expose sizes but no data.model owner reference.
    if (getattr(data, "model", model) is not model or
            data.qpos.shape != (model.nq,) or data.qvel.shape != (model.nv,) or
            data.ctrl.shape != (model.nu,) or data.act.shape != (model.na,) or
            data.xpos.shape != (model.nbody, 3)):
        raise ValueError("Physics role model/data do not match")
    if (isinstance(body_id, (bool, np.bool_)) or not isinstance(body_id, (int, np.integer))
            or not 0 < int(body_id) < model.nbody):
        raise ValueError("Physics role requires a valid non-world body id")
    if (isinstance(steps, (bool, np.bool_)) or not isinstance(steps, (int, np.integer))
            or steps <= 0 or not np.isfinite([lift, drop_threshold]).all()
            or lift <= 0 or drop_threshold <= 0):
        raise ValueError("Physics role probe parameters must be finite and positive")

    body_id = int(body_id)
    base = body_id
    while base:
        if model.body_mocapid[base] >= 0:
            raise ValueError("Physics role unverified: mocap-controlled body chain")
        if _free_qpos_adr(model, base) is not None:
            break
        if model.body_jntnum[base]:
            raise ValueError("Physics role unverified: articulated body without a free base")
        base = int(model.body_parentid[base])
    facts = {"body_id": body_id, "probe_body_id": base or body_id,
             "live_state_modified": False}
    if not base:
        return {**facts, "physics_role": COLLIDABLE_PINNED,
                "basis": "fixed_body_chain", "measured_drop_m": None,
                "probe_steps": 0, "probe_duration_s": 0.0}

    # External callbacks can mutate Python/model state even when data is copied.
    if any(getattr(mujoco, name)() is not None
           for name in dir(mujoco) if name.startswith("get_mjcb_")):
        raise ValueError("Physics role unverified: native callback installed")
    if getattr(model, "nplugin", 0):
        raise ValueError("Physics role unverified: native model plugin installed")
    bodies = set(_subtree_body_ids(model, base))
    joints = {j for b in bodies for j in range(int(model.body_jntadr[b]),
              int(model.body_jntadr[b] + model.body_jntnum[b]))}
    active = getattr(data, "eq_active", getattr(model, "eq_active", ()))
    for eq in range(model.neq):
        if not active[eq]:
            continue
        kind = int(model.eq_type[eq])
        ids = {int(model.eq_obj1id[eq]), int(model.eq_obj2id[eq])}
        if ((kind in (int(mujoco.mjtEq.mjEQ_CONNECT), int(mujoco.mjtEq.mjEQ_WELD))
             and ids & bodies) or (kind == int(mujoco.mjtEq.mjEQ_JOINT) and ids & joints)
                or kind not in (int(mujoco.mjtEq.mjEQ_CONNECT), int(mujoco.mjtEq.mjEQ_WELD),
                                int(mujoco.mjtEq.mjEQ_JOINT))):
            raise ValueError("Physics role unverified: active equality may constrain the probed base")
    duration = int(steps) * float(model.opt.timestep)
    gravity_z = float(model.opt.gravity[2])
    if (not np.isfinite([duration, gravity_z]).all() or duration <= 0 or gravity_z >= 0
            or .5 * -gravity_z * duration ** 2 <= drop_threshold):
        raise ValueError("Physics role unverified: gravity or probe duration is insufficient")

    # MuJoCo 2.3.7 (LIBERO) exposes native MjData.__copy__, but not mj_copyData.
    copier = getattr(mujoco, "mj_copyData", None)
    if callable(copier):
        scratch = mujoco.MjData(model)
        copier(scratch, model, data)
        copy_method = "mj_copyData"
    else:
        scratch = copy.copy(data)
        copy_method = "MjData.__copy__"
    if (not isinstance(scratch, mujoco.MjData) or scratch is data or
            np.shares_memory(scratch.qpos, data.qpos)):
        raise RuntimeError("Physics role probe could not obtain independent native data")
    qa, va = _free_qpos_adr(model, base), _free_dofadr(model, base)
    scratch.qpos[qa + 2] += float(lift)
    scratch.qvel[va:va + 6] = 0
    mujoco.mj_forward(model, scratch)
    geoms = body_geom_ids(model, base)
    if any(c.dist <= 0 and ((int(c.geom1) in geoms) != (int(c.geom2) in geoms))
           for c in scratch.contact):
        raise ValueError("Physics role unverified: lifted base is not in free space")
    z0 = float(scratch.xpos[base, 2])
    for _ in range(int(steps)):
        mujoco.mj_step(model, scratch)
    mujoco.mj_forward(model, scratch)
    drop = z0 - float(scratch.xpos[base, 2])
    if not np.isfinite(drop) or drop <= drop_threshold:
        raise ValueError(f"Physics role unverified: measured drop {drop!r} m is inconclusive")
    return {**facts, "physics_role": KINEMATIC_DYNAMIC, "basis": "native_drop_probe",
            "measured_drop_m": drop, "lift_m": float(lift), "probe_steps": int(steps),
            "probe_duration_s": duration, "data_copy": copy_method}


def contact_partners(physics: Any, geom_ids: Sequence[int],
                     max_partners: int = 8) -> dict:
    """Active contacts of one prop's geoms and what they touch.

    Returns ``{"count", "partners", "min_dist", "pairs"}``: the number of
    contacts; up to ``max_partners`` partner names (geom name, else body name,
    else ``geom<id>``); the deepest contact distance in m (negative is
    penetration); and per partner geom, its minimum distance and owning body.
    This is the detail a single ``is_colliding`` boolean hides, e.g. "plate: 3
    contacts, partners=[tray_collision, fork_geom]"."""
    ids = set(int(g) for g in geom_ids)
    if not ids:
        return {"count": 0, "partners": [], "min_dist": None, "pairs": []}
    data = physics.data
    partners: list = []
    count = 0
    # min_dist: the deepest contact distance across this prop's contacts —
    # negative = penetration depth.
    min_dist: Optional[float] = None
    pair_distances = {}
    for i in range(int(data.ncon)):
        c = data.contact[i]
        g1, g2 = int(c.geom1), int(c.geom2)
        other = g2 if g1 in ids else (g1 if g2 in ids else None)
        if other is None or other in ids:
            continue
        with suppress(Exception):
            d = float(c.dist)
            min_dist = d if min_dist is None else min(min_dist, d)
            pair_distances[other] = min(pair_distances.get(other, d), d)
        count += 1
        nm = ""
        try:
            nm = physics.model.id2name(other, "geom") or ""
        except Exception:
            nm = ""
        if not nm:
            # Raw scenes and unnamed geoms: use the body name instead, since
            # molmo/robocasa scenes name bodies, not geoms.
            try:
                import mujoco
                mdl = physics.model
                raw = getattr(mdl, "ptr", None) or getattr(mdl, "_model", None) or mdl
                nm = mujoco.mj_id2name(
                    raw, mujoco.mjtObj.mjOBJ_GEOM, other) or ""
                if not nm:
                    bid = int(raw.geom_bodyid[other])
                    nm = mujoco.mj_id2name(
                        raw, mujoco.mjtObj.mjOBJ_BODY, bid) or ""
            except Exception:
                nm = ""
        if not nm:
            nm = f"geom{other}"
        if nm not in partners and len(partners) < max_partners:
            partners.append(nm)
    pairs = []
    for geom_id, distance in sorted(pair_distances.items()):
        body_id = body_name = None
        with suppress(Exception):  # Preserve unknown ownership; do not infer it from display names.
            model = physics.model
            raw = getattr(model, "ptr", None) or getattr(model, "_model", None) or model
            body_id = int(raw.geom_bodyid[geom_id])
            import mujoco
            body_name = mujoco.mj_id2name(raw, mujoco.mjtObj.mjOBJ_BODY, body_id)
        pairs.append({"geom_id": geom_id, "body_id": body_id,
                      "body_name": body_name, "min_dist": distance})
    return {"count": count, "partners": partners, "min_dist": min_dist,
            "pairs": pairs}


def stability_verdict(*, speed_m_s: Optional[float],
                      tilt: Optional[float],
                      on_support: Optional[bool],
                      sank: Optional[bool] = None,
                      contacted: Optional[bool] = None,
                      speed_tol_m_s: float = REST_SPEED_TOL_M_S,
                      tilt_tol_deg: float = TILT_TOL_DEG) -> dict:
    """Combine measured facts into ``{"stable", "reasons", "facts"}``.

    Unstable when the collision-surface speed is missing or above
    ``speed_tol_m_s``, the tilt exceeds ``tilt_tol_deg`` (ignored for a prop at
    rest in contact), ``on_support`` is False or ``sank`` is True. ``facts``
    records which inputs were measured. Pass a speed from ``collision_speed``,
    not a raw qvel norm, which mixes units.
    """
    reasons = []
    try:
        if isinstance(speed_m_s, (bool, np.bool_)):
            raise ValueError("Invalid physical speed")
        speed = float(speed_m_s)
        if not np.isfinite(speed) or speed < 0:
            raise ValueError("Invalid physical speed")
    except (TypeError, ValueError):
        speed = None
    if speed is None:
        reasons.append("collision-surface speed was not measured")
    elif speed > speed_tol_m_s:
        reasons.append(f"moving (surface_speed={speed:.4g} m/s > {speed_tol_m_s})")
    _at_rest_in_contact = bool(contacted) and speed is not None and speed <= speed_tol_m_s
    if tilt is not None and tilt > tilt_tol_deg and not _at_rest_in_contact:
        reasons.append(f"tilted (tilt_deg={tilt:.1f} > {tilt_tol_deg})")
    if on_support is False:
        reasons.append("not in contact with its intended support")
    if sank:
        reasons.append(f"sank below its placement (> {SINK_TOL_M} m)")
    facts = {
        "collision_speed": speed is not None,
        "tilt": tilt is not None,
        "on_support": on_support is not None,
        "sank": sank is not None,
    }
    return {"stable": not reasons, "reasons": reasons, "facts": facts}


__all__ = [
    "TILT_TOL_DEG", "SINK_TOL_M", "REST_SPEED_TOL_M_S", "KINEMATIC_DYNAMIC", "COLLIDABLE_PINNED",
    "classify_physics_role", "tilt_deg", "freejoint_qvel_norm",
    "contact_between", "contact_partners", "collision_speed", "stability_verdict",
]
