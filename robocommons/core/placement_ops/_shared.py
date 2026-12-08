"""Helpers shared by the placement verbs.

Raw MuJoCo handles for a prop, support records, occupancy circles for
siblings and the parked robot, the free-spot fallback for ``place_on``, the
world direction tokens, the placement-time penetration check and the
episode-reset pose stash that orientation and in-place checks measure from."""
from __future__ import annotations

from contextlib import suppress
from typing import Optional

import numpy as np

from robocommons.core.env import genv
from robocommons.core.errors import PrimitiveResolutionError
from robocommons.core.snapshot_integrity import BEARING_FRACTION, RESTING_TOL


# Physics trace print (PHYSICS_TRACE=0 disables); it never affects poses.
_PHYSICS_TRACE = genv("PHYSICS_TRACE", "1") != "0"

def _phys_log(line: str) -> None:
    if _PHYSICS_TRACE:
        print(line)


def reach_disk_radius(reach, footprint_radius) -> float:
    """Radius (m) around the reach base within which a prop's center may sit.

    Returns ``reach - footprint_radius - 0.02``: a prop's interaction points
    (a toaster's lever) lie within one footprint radius of its center, and
    2 cm covers settling drift. Floored at ``0.3 * reach`` so a large prop
    still gets a usable disk; the reachability checks make the final call."""
    fpr = float(footprint_radius or 0.0)
    return max(0.3 * float(reach), float(reach) - fpr - 0.02)

def record_relocation(prop, requested_xy, final_xy, reason: str) -> None:
    """Log a placement that landed away from its requested XY.

    Appends to ``env._relocation_log`` when the XY shift exceeds a quarter of
    the prop's footprint radius. A silent move can break an authored
    arrangement while the scene still looks physically fine, so the goal
    probe exports this log and ``_check_phase5_success_check`` fails the task
    when settle drift or a recovery re-seat moved a prop by two footprint
    radii or more. Does nothing without an env or footprint, and swallows
    errors."""
    with suppress(Exception):
        env = getattr(prop, "_env", None)
        if env is None:
            return
        r = float(getattr(prop, "footprint_radius", 0.0) or 0.0)
        dx = float(final_xy[0]) - float(requested_xy[0])
        dy = float(final_xy[1]) - float(requested_xy[1])
        delta = float((dx * dx + dy * dy) ** 0.5)
        if r <= 0.0 or delta <= 0.25 * r:
            return
        log = getattr(env, "_relocation_log", None)
        if log is None:
            log = []
            env._relocation_log = log
        log.append({
            "prop": type(prop).__name__,
            "requested_xy": [float(requested_xy[0]), float(requested_xy[1])],
            "final_xy": [float(final_xy[0]), float(final_xy[1])],
            "delta_m": delta,
            "footprint_radius": r,
            "reason": reason,
        })
        _phys_log(
            f"[placement][relocated] {type(prop).__name__} {reason} "
            f"delta={delta:.3f}m (r={r:.3f})"
        )


def support_props(prop) -> list:
    """A prop's recorded supports as a list, empty if it has none.

    ``_support_surface`` holds a single prop (other code reads it directly);
    ``_support_surfaces`` holds the full list when a prop rests on several,
    as in a saddle stack. Read the pair through this function."""
    v = getattr(prop, "_support_surfaces", None)
    if v:
        return list(v)
    v = getattr(prop, "_support_surface", None)
    if v is None:
        return []
    return list(v) if isinstance(v, (list, tuple)) else [v]


def record_placement(prop, surface=None, *, supports=None) -> None:
    """Replace the recovery seat after a placement, before physics settling.

    Pose and support belong to one placement: keeping any field from an older
    seat can make recovery undo a valid arrangement. A cavity has no flat
    recovery surface. Episode-reset references are deliberately untouched.
    """
    position = np.asarray(prop.body.get_position(), float)
    prop._placed_xy = tuple(float(v) for v in position[:2])
    prop._placed_z = float(position[2])
    prop._placed_quat = tuple(float(v) for v in prop.body.get_quaternion())
    prop._support_surface = surface
    prop._support_surfaces = list(supports) if supports is not None else (
        [surface] if surface is not None else [])
    if hasattr(prop, "support_body"):
        prop.support_body = _raw_handles_of(surface)[2] if surface is not None else -1
    if hasattr(prop, "support_bodies"):
        prop.support_bodies = [bid for p in prop._support_surfaces
                               if (bid := _raw_handles_of(p)[2]) >= 0]


def _raw_handles_of(prop):
    """Raw ``(model, data, body_id)`` for a prop, or ``(None, None, -1)``.

    Direct attributes on a ``MeasuredProp``; resolved through the mojo physics
    handle for framework props."""
    m = getattr(prop, "model", None)
    d = getattr(prop, "data", None)
    bid = getattr(prop, "body_id", None)
    if m is None or d is None:
        try:
            phys = prop._mojo.physics
            m = phys.model.ptr if hasattr(phys.model, "ptr") else phys.model
            d = phys.data.ptr if hasattr(phys.data, "ptr") else phys.data
        except Exception:
            return None, None, -1
    if not isinstance(bid, (int, np.integer)) or int(bid) < 0:
        try:
            bid = int(prop._mojo.physics.bind(prop.body.mjcf).element_id)
        except Exception:
            bid = -1
    return m, d, int(bid)

def _occupied_circles(prop, surface, *, with_body: bool = False,
                      per_axis: bool = False):
    """``(x, y, r)`` (or ``(x, y, hx, hy)`` when ``per_axis=True``) of free sibling bodies over ``surface``.

    ``with_body=True`` yields ``(body_id, entry)`` so multi-prop verbs can
    exclude their own set."""
    from robocommons.core import control
    m, d, pid = _raw_handles_of(prop)
    _, _, sid = _raw_handles_of(surface)
    if m is None or d is None or sid < 0 or pid < 0:
        return []
    # Band around the placeable plane (a compound fixture's plateau), not the
    # subtree AABB top.
    try:
        _site = (surface.get_affordance("top_surface")
                 if hasattr(surface, "get_affordance") else None)
    except Exception:
        _site = None
    s_top = (float(_site[2]) if _site is not None and len(_site) >= 3
             else float(surface.surface_z))
    out = []
    for b in range(1, int(m.nbody)):
        if b in (sid, pid):
            continue
        if control._free_qpos_adr(m, b) is None:
            continue
        ab = control.body_world_aabb(m, d, b)
        if ab is None:
            continue
        mn, mx = ab
        # "over the surface" = the sibling's z-band brackets the support top
        if mx[2] < s_top - 0.02 or mn[2] > s_top + 0.5:
            continue
        hx = float((mx[0] - mn[0]) / 2.0)
        hy = float((mx[1] - mn[1]) / 2.0)
        entry = ((float(d.xpos[b][0]), float(d.xpos[b][1]), hx, hy)
                 if per_axis
                 else (float(d.xpos[b][0]), float(d.xpos[b][1]), max(hx, hy)))
        out.append((b, entry) if with_body else entry)
    return out

def _cavity_occupied_circles(container, cavity, *, exclude_ids=()):
    """``(x, y, r)`` of free bodies inside ``container``'s measured cavity box.

    The cavity analog of ``_occupied_circles``, whose z-band sees only the
    exterior top."""
    from robocommons.core import control
    m, d, sid = _raw_handles_of(container)
    if m is None or d is None or sid < 0:
        return []
    c = np.asarray(cavity["center"], dtype=float)
    h = np.asarray(cavity["half_extents"], dtype=float)
    out = []
    for b in range(1, int(m.nbody)):
        if b == sid or b in exclude_ids:
            continue
        if control._free_qpos_adr(m, b) is None:
            continue
        ab = control.body_world_aabb(m, d, b)
        if ab is None:
            continue
        mn, mx = ab
        # same slack as place_inside's live-occupant re-verify (0.02 xy/0.05 z)
        if (mx[0] < c[0] - h[0] - 0.02 or mn[0] > c[0] + h[0] + 0.02
                or mx[1] < c[1] - h[1] - 0.02 or mn[1] > c[1] + h[1] + 0.02
                or mx[2] < c[2] - h[2] - 0.05 or mn[2] > c[2] + h[2] + 0.05):
            continue
        out.append((float(d.xpos[b][0]), float(d.xpos[b][1]),
                    float(max((mx[0] - mn[0]) / 2.0, (mx[1] - mn[1]) / 2.0))))
    return out

def _free_default_xy(prop, surface, center, clearance: float = 0.0):
    """Default XY for ``place_on(position=None)``: ``center`` unless something occupies it.

    Otherwise one sampler draw, then a ring scan inside the support; falls back
    to ``center``. ``clearance`` widens the occupancy test (the feasibility
    retry passes the gripper envelope radius)."""
    occ = _occupied_circles(prop, surface, per_axis=True)
    # The parked robot occupies the surface too.
    env = getattr(prop, "_env", None)
    occ = list(occ) + _robot_circles(env, surface,
                                     z_extent=_prop_band([prop]),
                                     per_axis=True)
    if not occ:
        return np.asarray(center, float)
    r_self = float(getattr(prop, "footprint_radius", 0.0) or 0.0)
    he_self = getattr(prop, "half_extents_xy", None)
    hx_self, hy_self = ((float(he_self[0]), float(he_self[1]))
                        if isinstance(he_self, (list, tuple)) and len(he_self) == 2
                        else (r_self, r_self))
    _extra = float(clearance or 0.0)
    occ_rects = [
        (float(ox), float(oy),
         float(oext[0]), float(oext[1] if len(oext) == 2 else oext[0]))
        for ox, oy, *oext in occ if oext
    ]

    def _clear(x, y):
        return not any(
            abs(x - ox) < hx_self + ohx + 0.01 + _extra
            and abs(y - oy) < hy_self + ohy + 0.01 + _extra
            for ox, oy, ohx, ohy in occ_rects
        )

    if _clear(float(center[0]), float(center[1])):
        return np.asarray(center, float)
    # Deflect with one sampler draw: the circle ring over-claims a long tray's
    # footprint ~4x and can find no legal point.
    if env is not None and hasattr(env, "sample_placement_poses"):
        with suppress(Exception):  # dense/unresolvable: ring scan below
            pose = env.sample_placement_poses(
                surface, [prop], occupied=occ or None,
                rng=getattr(env, "np_random", None),
                **({"clearance": _extra} if _extra else {}))[0]
            return np.asarray(pose[:2], float)
    ab = getattr(surface, "_aabb", None)
    ab = ab() if callable(ab) else None
    s = np.asarray(surface.body.get_position(), float)[:2]
    # Framework fixtures (RoboEval Table) have no footprint_radius; use the AABB.
    fr = getattr(surface, "footprint_radius", None)
    if not fr:
        if ab is None:
            from robocommons.core import control
            m2, d2, sid2 = _raw_handles_of(surface)
            if m2 is not None and sid2 >= 0:
                ab = control.body_world_aabb(m2, d2, sid2)
        if ab is not None:
            mn0, mx0 = ab
            fr = max(float(mx0[0] - mn0[0]), float(mx0[1] - mn0[1])) / 2.0
    R = float(fr or 0.0) - r_self - 0.01

    # Ring points must also lie in the env's workspace region, when it has one.
    wsr = None
    if env is not None and hasattr(env, "_resolve_placement_region"):
        try:
            wsr = env._resolve_placement_region(surface)
        except Exception:
            wsr = None

    def _inside(x, y):
        if wsr is not None:
            (rx0, rx1), (ry0, ry1) = wsr
            if not (rx0 + r_self <= x <= rx1 - r_self
                    and ry0 + r_self <= y <= ry1 - r_self):
                return False
        if ab is not None:
            mn, mx = ab
            return (mn[0] + r_self <= x <= mx[0] - r_self
                    and mn[1] + r_self <= y <= mx[1] - r_self)
        return (x - s[0]) ** 2 + (y - s[1]) ** 2 <= R * R

    # Fixed 8-ray ring at 4 radii, deterministic but not a true
    # free-region sampler; upgrade = sample inside measure_free_placement_region's rects.
    if R > 0:
        for frac in (0.45, 0.65, 0.85, 1.0):
            rad = R * frac
            for k in range(8):
                ang = k * (2.0 * np.pi / 8.0)
                x = float(s[0] + rad * np.cos(ang))
                y = float(s[1] + rad * np.sin(ang))
                if _inside(x, y) and _clear(x, y):
                    _phys_log(
                        f"[physics][place_on][free-xy] {type(prop).__name__} "
                        f"centre occupied → ring offset [{x:+.3f},{y:+.3f}]")
                    return np.array([x, y])
    return np.asarray(center, float)

# World-axis tokens shared by place_beside and is_beside. Relative words
# (left/front/...) resolve through resolve_relative_direction instead; the
# aliases here only feed the ``world`` report in direction_frames().
# Drop the aliases once direction_frames stops publishing a world frame.
_WORLD_DIRECTIONS = {"+x": (1, 0, 0), "-x": (-1, 0, 0),
                     "+y": (0, 1, 0), "-y": (0, -1, 0),
                     "right": (1, 0, 0), "left": (-1, 0, 0),
                     "front": (0, -1, 0), "behind": (0, 1, 0),
                     "back": (0, 1, 0)}

def _context_of(props, surface):
    """The env for an arrangement verb: the first ``_env`` a party carries, else a
    ``SceneContext`` built from the surface's raw handles."""
    for p in list(props) + [surface]:
        env = getattr(p, "_env", None)
        if env is not None and hasattr(env, "sample_placement_poses"):
            return env
    m = getattr(surface, "model", None)
    d = getattr(surface, "data", None)
    if m is not None and d is not None:
        from robocommons.core.scene_context import SceneContext
        return SceneContext(m, d)
    raise PrimitiveResolutionError(
        "arrangement verbs need an env/SceneContext on a party or raw "
        "model/data handles on the surface")

def _prop_band(props) -> Optional[float]:
    """Height above the surface the placed props reach (tallest prop + 1 cm), or None.

    Robot parts above this band cannot hit a seated prop; a fatter margin can
    falsely block spots under a parked gripper."""
    h = 0.0
    for p in props:
        try:
            h = max(h, 2.0 * float(getattr(p, "footprint_radius_z", 0.0)
                                   or 0.0))
        except Exception:
            continue
    return (h + 0.01) if h > 0 else None

def _robot_circles(env, surface, *, z_extent=None, per_axis=False) -> list:
    """The parked robot's footprint on ``surface`` as ``(x, y, r)`` circles.

    ``per_axis=True`` asks for per-axis bounds for the sampler instead.
    Returns [] on any error."""
    if env is None or not hasattr(env, "_robot_occupancy_circles"):
        return []
    try:
        try:
            raw = env._robot_occupancy_circles(
                surface, z_extent=z_extent, per_axis=per_axis)
        except TypeError:  # envs whose method lacks per_axis / z_extent
            try:
                raw = env._robot_occupancy_circles(surface, z_extent=z_extent)
            except TypeError:
                raw = env._robot_occupancy_circles(surface)
        return [tuple(map(float, row)) for row in (raw or [])]
    except Exception:
        return []

def _occupied_seed(props, surface, env, *, per_axis=True) -> list:
    """Sibling bounds plus measured robot bounds, banded to prop height.

    Excludes the arranged props themselves. ``per_axis=False`` returns circles
    for radial callers.
    """
    ids = {_raw_handles_of(p)[2] for p in props}
    occ = [c for b, c in _occupied_circles(
               props[0], surface, with_body=True, per_axis=per_axis)
           if b not in ids]
    return occ + _robot_circles(env, surface, z_extent=_prop_band(props),
                                per_axis=per_axis)


def _selected_interaction_points(env, prop):
    """Resolve each explicitly required part; retain None for an unresolved one."""
    out = []
    with suppress(Exception):
        import mujoco
        from robocommons.core.control import selected_affordance_point

        model, data = env.model, env.data
        body = int(prop.body_id)
        aliases = dict(getattr(getattr(env, "object_manager", None),
                               "_aliases", None) or {})
        from robocommons.core.framework import robocommons_stash
        for target in robocommons_stash(env, "_robocommons_interaction_targets") or ():
            if not isinstance(target, dict) or not target.get("prop"):
                continue
            name = str(aliases.get(str(target["prop"]), target["prop"]))
            if mujoco.mj_name2id(
                    model, mujoco.mjtObj.mjOBJ_BODY, name) != body:
                continue
            try:
                resolved = selected_affordance_point(
                    model, data, body,
                    affordance_name=str(target.get("affordance_name") or ""),
                    semantic_geom_name=str(target.get("semantic_geom_name") or ""))
            except Exception:
                resolved = None
            out.append(resolved)
    return out


def _centroid_reach_ok(env, prop):
    """Whether IK reaches the prop's centroid (``measure_centroid_reach``); None if unmeasurable.

    Seat checks use the same IK test as validation."""
    if env is None:
        return None
    try:
        if env._reach_base_and_radius() is None:
            return None
        base = getattr(env, "_robot_base_cache", None)
        if base is None:
            return None
        from robocommons.core.reachability import measure_centroid_reach
        m, d, body = _raw_handles_of(prop)
        if m is None or d is None or body < 1:
            return None
        return measure_centroid_reach(
            env, m, d, int(base), body)["ik_feasible"]
    except Exception:
        return None


def t0_contact_offenders(props, *, allowed_bodies=(),
                         dist_tol=RESTING_TOL) -> list:
    """Props that penetrate a geom outside their own subtree at the current poses.

    Runs one ``mj_forward`` and flags contacts with ``dist < -dist_tol``
    (m). The rule is no penetration at the moment of placement; contact
    after settling is fine. The depth margin is needed because props are
    seated exactly on their support, so a clean resting contact reads about
    zero. Contacts with ``allowed_bodies`` (props or body ids, usually the
    support) are waived up to what
    ``snapshot_integrity.penetration_convictions`` tolerates: ``dist_tol``
    against a welded fixture, ``BEARING_FRACTION`` of the smaller half-height
    against a prop. When two props in ``props`` penetrate each other only the
    later one is flagged, since re-sampling it resolves the pair.

    Each offender gets a ``_t0_offense`` attribute ``(own_body_name,
    partner_body_name, depth_m)`` for its deepest contact, which error
    messages report. Returns [] on any error."""
    try:
        import mujoco

        from robocommons.core.control import body_geom_ids
        rows = []  # (prop, subtree geom set, body id) in call order
        m = d = None
        for p in props:
            pm, pd, pb = _raw_handles_of(p)
            if pm is None or pd is None or pb < 0:
                continue
            m, d = pm, pd
            rows.append((p, body_geom_ids(pm, int(pb)), int(pb)))
        if m is None or not rows:
            return []
        allowed: set = set()
        for a in allowed_bodies:
            if a is None:
                continue
            if isinstance(a, (int, np.integer)):
                ab = int(a)
            else:
                _, _, ab = _raw_handles_of(a)
            if ab is not None and int(ab) >= 0:
                allowed |= body_geom_ids(m, int(ab))
        mujoco.mj_forward(m, d)
        bad_idx: set = set()
        detail: dict = {}  # idx -> (own_body, partner_body, depth)

        def _note(i, g_own, g_other, depth):
            if i not in detail or depth > detail[i][2]:
                bo = int(m.geom_bodyid[int(g_own)])
                bp = int(m.geom_bodyid[int(g_other)])
                detail[i] = (
                    mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_BODY, bo)
                    or f"body{bo}",
                    mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_BODY, bp)
                    or f"body{bp}",
                    float(depth))

        def _allowed_tol(i, g_other):
            # Match snapshot_integrity.penetration_convictions: a welded support
            # allows only dist_tol; a prop support bears up to BEARING_FRACTION
            # of the smaller half-height.
            # weldid==0 means welded, so a drawer counts as a prop
            # support; refine if a task trips on it.
            from robocommons.core.control import body_world_aabb
            b = int(m.geom_bodyid[int(g_other)])
            if int(m.body_weldid[b]) == 0:
                return float(dist_tol)
            hh = []
            for bb in (rows[i][2], b):
                ab = body_world_aabb(m, d, bb)
                if ab is not None:
                    hh.append((float(ab[1][2]) - float(ab[0][2])) / 2.0)
            return max(float(dist_tol), BEARING_FRACTION * min(hh)) if hh \
                else float(dist_tol)

        for ci in range(int(d.ncon)):
            c = d.contact[ci]
            if float(c.dist) >= -float(dist_tol):
                continue
            g1, g2 = int(c.geom1), int(c.geom2)
            hits = [i for i, (_p, gs, _b) in enumerate(rows)
                    if g1 in gs or g2 in gs]
            if not hits:
                continue
            depth = -float(c.dist)
            if len(hits) >= 2:  # prop-vs-prop within the set → later one
                i = max(hits)
                bad_idx.add(i)
                own = rows[i][1]
                _note(i, g1 if g1 in own else g2,
                      g2 if g1 in own else g1, depth)
                continue
            i = hits[0]
            own = rows[i][1]
            other = g2 if g1 in own else g1
            if other in own:
                continue  # intra-prop articulation
            if other in allowed and depth <= _allowed_tol(i, other):
                continue  # resting / bearing contact on the support
            bad_idx.add(i)
            _note(i, g1 if g1 in own else g2, other, depth)
        out = []
        for i in sorted(bad_idx):
            p = rows[i][0]
            with suppress(Exception):
                p._t0_offense = detail.get(i)
            out.append(p)
        return out
    except Exception:
        return []


# --- episode-t0 stash -------------------------------------------------------
# Each prop's pose at episode reset, the baseline rotation and in-place checks
# measure from. The initial draw may have re-yawed a prop, so spawn_quat is the
# wrong baseline. Keyed on the live MjData, since layout code and success-check
# code hold different _env objects. Draw verbs invalidate an entry;
# quiesce_props, which ends each layout, captures with setdefault, so goal-stage
# re-seats keep the initial baseline.
import weakref
from contextlib import contextmanager

_EPISODE_T0_QUATS: "weakref.WeakKeyDictionary" = weakref.WeakKeyDictionary()
_EPISODE_T0_POSITIONS: "weakref.WeakKeyDictionary" = weakref.WeakKeyDictionary()
_EPISODE_T0_SEATS: "weakref.WeakKeyDictionary" = weakref.WeakKeyDictionary()
_GOAL_STAGING_DATA: "weakref.WeakSet" = weakref.WeakSet()


@contextmanager
def preserve_episode_t0(props):
    """Capture the baseline now and keep draw verbs inside the block from resetting it.

    Used while staging the goal scene, which must not redefine the episode
    baseline."""
    props = list(props)
    capture_episode_t0(props)
    owned = []
    for prop in props:
        _, data, _ = _raw_handles_of(prop)
        if data is not None and data not in _GOAL_STAGING_DATA:
            _GOAL_STAGING_DATA.add(data)
            owned.append(data)
    try:
        yield
    finally:
        for data in owned:
            _GOAL_STAGING_DATA.discard(data)


def _t0_slot(prop, cache=_EPISODE_T0_QUATS):
    """``(per-scene dict, body_id)`` for a prop, or ``(None, -1)`` when unresolvable."""
    _, d, bid = _raw_handles_of(prop)
    if d is None or bid < 0:
        return None, -1
    try:
        return cache.setdefault(d, {}), int(bid)
    except TypeError:  # un-weakref-able data handle → no stash, spawn fallback
        return None, -1


def episode_t0_quat_of(prop):
    """The prop's captured episode-reset quaternion (w, x, y, z), or None.

    None when nothing was captured or the handles do not resolve; callers
    then fall back to ``spawn_quat``."""
    per, bid = _t0_slot(prop)
    q = per.get(bid) if per is not None else None
    return tuple(float(v) for v in q) if q is not None else None


def episode_t0_position_of(prop):
    """The prop's captured episode-reset position, or None."""
    per, bid = _t0_slot(prop, _EPISODE_T0_POSITIONS)
    p = per.get(bid) if per is not None else None
    return tuple(float(v) for v in p) if p is not None else None



def capture_episode_t0(props) -> None:
    """Store each prop's current quaternion, position and supports as its reset baseline.

    The first capture wins. Called when ``quiesce_props`` exits, which every
    generated layout ends with, so the baseline is the settled pose the
    policy sees."""
    for p in props:
        with suppress(Exception):
            per, bid = _t0_slot(p)
            if per is not None:
                per.setdefault(
                    bid, tuple(float(v) for v in p.body.get_quaternion()))
            per, bid = _t0_slot(p, _EPISODE_T0_POSITIONS)
            if per is not None:
                per.setdefault(
                    bid, tuple(float(v) for v in p.body.get_position()))
            per, bid = _t0_slot(p, _EPISODE_T0_SEATS)
            supports = list(getattr(p, "support_bodies", None) or ())
            support = getattr(p, "support_body", None)
            if support is not None and int(support) >= 0 and int(support) not in supports:
                supports.append(int(support))
            if per is not None and (supports or getattr(p, "_placed_z", None) is not None):
                per.setdefault(bid, {
                    "supports": [int(v) for v in supports if int(v) >= 0],
                    "placed_z": getattr(p, "_placed_z", None),
                })


def invalidate_episode_t0(props) -> None:
    """Drop the stored baseline of props that were re-drawn.

    Called by ``scatter_on``, ``scatter_in``, ``jitter_pose`` and
    ``orient_affordance_to_base``; the next quiesce captures the new pose.
    Has no effect inside ``preserve_episode_t0``, so goal staging keeps the
    initial baseline."""
    for p in props:
        _, data, _ = _raw_handles_of(p)
        if data is not None and data in _GOAL_STAGING_DATA:
            continue
        for cache in (_EPISODE_T0_QUATS, _EPISODE_T0_POSITIONS,
                      _EPISODE_T0_SEATS):
            per, bid = _t0_slot(p, cache)
            if per is not None:
                per.pop(bid, None)


def recapture_episode_t0(props) -> None:
    """Replace reset-relative baselines after a framework replays poses."""
    props = list(props)
    invalidate_episode_t0(props)
    capture_episode_t0(props)
