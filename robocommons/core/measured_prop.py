"""``MeasuredProp``: the prop interface the placement verbs need, measured from raw MuJoCo.

The verbs in ``placement_ops`` read a duck-typed prop, surface, reference
or container. ``MeasuredProp`` provides that interface for any body given
only ``(model, data, body_id)``: footprint, seat offset, top surface,
interior cavity, stable orientations, settling and articulated state, all
measured from the model's geoms and joints. It is both a prop and a surface,
since props can be placed on props. A framework whose props already provide
the interface (RoboEval) uses its own; one whose objects are raw MjData
views (MolmoSpaces) wraps its bodies in this, so supporting a framework
needs only a physics handle and a way to map objects to body ids
(``measured_prop_for``).

Measurements reuse ``control`` (AABBs, rays, geom ids) and ``stability``
(tilt, contact, stability verdict), not ``placement``, which needs a
``mojo`` physics handle. The verbs wrap their ``mojo``-only calls
(``stack_on``'s ``_world_aabb``, ``place_beside``'s
``measure_footprint_radius_in_band``) in try/except with raw fallbacks, so
they run on a MeasuredProp.

Sections, in order:

- building one for a framework body: ``measured_prop_for`` finds the raw
  model, data and body id behind an env and an object;
- the ``MeasuredProp`` class, with its per-model caches;
- gap tokens and a prop's extent along a direction, shared with the
  placement verbs and ``cavity``;
- probe scenes and asset facts: ``build_raw_probe_scene``,
  ``measure_asset_facts``, ``settled_object_poses`` and
  ``articulation_probe_state``.
"""
from __future__ import annotations

from contextlib import suppress
from typing import Optional

import numpy as np

from robocommons.core import control, stability


# ── Building a MeasuredProp for a framework body ─────────────────────────────


def measured_prop_for(descriptor, env, obj, *, support_body=-1, context=None):
    """Build a ``MeasuredProp`` for a framework body.

    The descriptor may provide ``raw_model(env)``, ``raw_data(env)`` and
    ``resolve_body_id(env, obj)``. Without them, the model and data are
    found at ``env.mj_model``/``env.model`` and ``env.current_data``/
    ``env.data`` (also under ``sim``, ``physics``, ``mojo``), and body ids
    via ``env.object_manager.get_object_body_id`` or the model's body names,
    so a framework using those names (MolmoSpaces) needs no descriptor
    methods. ``obj`` and ``support_body`` are body ids or objects/names the
    resolver maps. Raises ``TypeError`` when the model, data or body id
    cannot be found.

    ``context`` (a ``scene_context.SceneContext``) becomes the prop's
    ``_env``; without it the verbs skip their region, robot and sampling
    logic."""
    model = _raw_model(descriptor, env)
    data = _raw_data(descriptor, env)
    bid = _body_id(descriptor, env, obj)
    sb = (int(support_body) if isinstance(support_body, (int, np.integer))
          else _body_id(descriptor, env, support_body))
    prop = MeasuredProp(model, data, int(bid), env=context,
                        support_body=int(sb))
    # The boot-time native orientation is a settled pose; as an extra rest
    # reference it can only lower the measured tilt.
    with suppress(Exception):
        _nrq = getattr(env, "_native_rest_quats", None)
        if _nrq and isinstance(obj, str) and obj in _nrq:
            prop._measured_rest_quats = [tuple(_nrq[obj])]
    return prop


# Wrapper attributes probed for env.<h>.model / env.<h>.data; shared with
# descriptor_crawl so its "no method needed" evidence matches this fallback.
_NESTED_HANDLE_NAMES = ("sim", "physics", "mojo", "_mojo")


def _raw_model(descriptor, env):
    fn = getattr(descriptor, "raw_model", None)
    if callable(fn):
        m = fn(env)
        if m is not None:                     # explicit accessor is trusted
            return m
    import mujoco
    # Only a native MjModel: a dm_control/mjx wrapper also has .nbody but
    # mj_forward rejects it, so fail here with the error below instead.
    for a in ("mj_model", "model"):
        m = getattr(env, a, None)
        # dm_control wraps in .ptr; robosuite's binding wraps in ._model
        for cand in (m, getattr(m, "ptr", None), getattr(m, "_model", None)):
            if isinstance(cand, mujoco.MjModel):
                return cand
    # Nested: robosuite env.sim.model, dm_control env.physics.model.
    for h in _NESTED_HANDLE_NAMES:
        hd = getattr(env, h, None)
        if hd is None:
            continue
        m = getattr(hd, "model", None)
        for cand in (m, getattr(m, "ptr", None), getattr(m, "_model", None)):
            if isinstance(cand, mujoco.MjModel):
                return cand
    raise TypeError(
        "MeasuredProp: no raw mujoco.MjModel found (a dm_control/mjx wrapper is not "
        "accepted) — add raw_model(env)->MjModel to the descriptor, or expose the "
        "native struct as env.mj_model / env.model (nested sim/physics + .ptr "
        "conventions are also probed)."
    )


def _raw_data(descriptor, env):
    fn = getattr(descriptor, "raw_data", None)
    if callable(fn):
        d = fn(env)
        if d is not None:                     # explicit accessor is trusted
            return d
    import mujoco
    for a in ("current_data", "data"):        # native MjData only (see _raw_model)
        d = getattr(env, a, None)
        for cand in (d, getattr(d, "ptr", None), getattr(d, "_data", None)):
            if isinstance(cand, mujoco.MjData):
                return cand
    for h in _NESTED_HANDLE_NAMES:                   # nested conventions
        hd = getattr(env, h, None)
        if hd is None:
            continue
        d = getattr(hd, "data", None)
        for cand in (d, getattr(d, "ptr", None), getattr(d, "_data", None)):
            if isinstance(cand, mujoco.MjData):
                return cand
    raise TypeError(
        "MeasuredProp: no raw mujoco.MjData found (a dm_control/mjx wrapper is not "
        "accepted) — add raw_data(env)->MjData to the descriptor, or expose the "
        "native struct as env.current_data / env.data (nested sim/physics + .ptr "
        "conventions are also probed)."
    )


def _body_id(descriptor, env, obj):
    if isinstance(obj, (int, np.integer)):
        return int(obj)
    fn = getattr(descriptor, "resolve_body_id", None)
    if callable(fn):
        with suppress(Exception):  # crawled resolvers may fail under RawSceneEnv; fall through
            return int(fn(env, obj))
    om = getattr(env, "object_manager", None)
    if om is None:
        # Batched env (MolmoSpaces object_managers): body ids are model-level,
        # so any manager resolves them.
        oms = getattr(env, "object_managers", None)
        try:
            om = oms[0] if oms else None
        except (TypeError, IndexError):
            om = None
    if om is not None and hasattr(om, "get_object_body_id"):
        return int(om.get_object_body_id(obj))
    # Last resort: the model's own body names.
    with suppress(Exception):
        import mujoco
        bid = mujoco.mj_name2id(_raw_model(descriptor, env),
                                mujoco.mjtObj.mjOBJ_BODY, str(obj))
        if bid >= 0:
            return int(bid)
    raise TypeError(
        f"MeasuredProp: cannot resolve body id for {obj!r} — add "
        f"resolve_body_id(env, obj)->int to the descriptor (or expose "
        f"env.object_manager[s].get_object_body_id, or name the body in "
        f"the model)."
    )


# ── MeasuredProp and its per-model caches ────────────────────────────────────


# Stable-pose sets per compiled model (seconds to compute; MeasuredProp is
# rebuilt per op, so an instance memo never hits). Weak keys are required: an
# id(model) key would serve a freed model's entries to a model reusing its id.
import weakref


_STABLE_POSE_CACHE: "weakref.WeakKeyDictionary" = weakref.WeakKeyDictionary()


# Placeable planes of world-welded fixtures; free-joint surfaces move, so are never cached.
_PLANE_CACHE: "weakref.WeakKeyDictionary" = weakref.WeakKeyDictionary()


class _MeasuredBody:
    """The ``prop.body`` sub-object the verbs read: world pose off raw handles."""

    def __init__(self, model, data, body_id: int):
        self._m, self._d, self._b = model, data, int(body_id)

    def get_position(self):
        return np.asarray(self._d.xpos[self._b], dtype=float)

    def get_quaternion(self):
        return np.asarray(self._d.xquat[self._b], dtype=float)  # wxyz


class MeasuredProp:
    """Placement interface for one MuJoCo body, usable as both prop and surface.

    ``env`` (optional) is the scene context the verbs use for regions, the
    robot and sampling; ``support_body`` is the body it rests on (-1 if
    unknown); ``mesh_path`` feeds ``stable_orientations``."""

    def __init__(self, model, data, body_id: int, *, env=None,
                 support_body: int = -1, mesh_path: Optional[str] = None):
        self.model = model
        self.data = data
        self.body_id = int(body_id)
        self.body = _MeasuredBody(model, data, body_id)
        self._env = env                       # optional; verbs guard every use
        self.support_body = int(support_body)  # for contact/rest reads (-1 = unknown)
        # Every support of a saddle/bridge rest; support_body stays the primary.
        self.support_bodies: list = (
            [int(support_body)] if int(support_body) >= 0 else [])
        self._mesh_path = mesh_path
        # write slots the verbs record intent into (also getattr-read)
        self._support_surface = None
        self._placed_xy = None
        self._placed_quat = None
        self._measured_rest_quats: list = []

    # Authors call prop.get_position(); delegate to .body.
    def get_position(self):
        return self.body.get_position()

    def get_quaternion(self):
        return self.body.get_quaternion()  # wxyz

    # ── measured geometry (all from one world AABB) ───────────────────────────
    def _aabb(self):
        """World AABB of the subtree's collidable geoms (all geoms if none collide)."""
        import mujoco
        mujoco.mj_forward(self.model, self.data)
        return control.body_world_aabb(self.model, self.data, self.body_id)

    _aabb_collidable = _aabb  # name read by exported tasks and the verbs

    @property
    def footprint_radius(self) -> float:
        ab = self._aabb()
        if ab is None:
            return 0.02
        mn, mx = ab
        return float(max((mx[0] - mn[0]) / 2.0, (mx[1] - mn[1]) / 2.0))

    @property
    def footprint_radius_z(self) -> float:
        ab = self._aabb()
        if ab is None:
            return 0.02
        mn, mx = ab
        return float((mx[2] - mn[2]) / 2.0)

    @property
    def half_extents_xy(self):
        """Per-axis world-AABB half-extents ``(hx, hy)`` in meters.

        From the same ``_aabb()`` that ``footprint_radius`` reduces to its larger
        half-extent. ``place_beside``, ``is_beside`` and the geometric audit read
        this rectangle, so an elongated prop is placed and checked on the same
        shape."""
        ab = self._aabb()
        if ab is None:
            return (0.02, 0.02)
        mn, mx = ab
        return (float((mx[0] - mn[0]) / 2.0), float((mx[1] - mn[1]) / 2.0))

    half_extents_collidable_xy = half_extents_xy  # ``_aabb`` is collidable-only

    @property
    def surface_z(self) -> float:
        """Top-surface z another object rests on = world-AABB max-z."""
        ab = self._aabb()
        if ab is None:
            return float(self.data.xpos[self.body_id][2])
        return float(ab[1][2])

    def get_affordance(self, name):
        """A measured affordance point, or None.

        ``"top_surface"``: a point on the dominant placeable plane of the
        subtree (``control.placeable_plane``); for a compound fixture such as a
        kitchen counter that is the countertop, not the backsplash at the AABB
        top. Cached for welded fixtures; a free-joint surface is re-measured.
        ``"interior_floor"``: ``(cx, cy, floor_z)`` of the measured interior
        cavity (a sink basin, a microwave floor); never cached, since it depends
        on door state. Any other name, or a failed measurement, gives None, and
        callers fall back to ``surface_z``."""
        if name == "interior_floor":
            cav = self.interior_cavity()
            if cav is None:
                return None
            c, h = cav["center"], cav["half_extents"]
            return (float(c[0]), float(c[1]), float(c[2]) - float(h[2]))
        if name != "top_surface":
            return None
        per = _PLANE_CACHE.setdefault(self.model, {})
        cached = per.get(self.body_id)
        if cached is not None:
            return cached
        try:
            plane = control.placeable_plane(self.model, self.data,
                                            self.body_id)
        except Exception:
            return None
        if (plane is not None
                and control._free_qpos_adr(self.model, self.body_id) is None):
            per[self.body_id] = plane
        return plane

    def _seat_offset_z(self) -> float:
        """Height of the body origin above its lowest collision point, at the current orientation."""
        ab = self._aabb()
        origin_z = float(self.data.xpos[self.body_id][2])
        if ab is None:
            return float(self.footprint_radius_z)
        off = origin_z - float(ab[0][2])
        return float(off) if np.isfinite(off) else float(self.footprint_radius_z)

    def _resolve_gap(self, token: str, other=None, *, other_radius=None) -> float:
        """Gap token to metres from both props' isotropic footprints (see ``_gap_from_touching``)."""
        r_self = self.footprint_radius
        if other_radius is not None:
            r_other = float(other_radius)
        else:
            r_other = other.footprint_radius if other is not None else 0.0
        return _gap_from_touching(token, r_self + r_other)

    def _xy_over_support(self, x: float, y: float, surface_z: float,
                         *, default: bool = True) -> bool:
        """True if a surface top within 0.12 m of ``surface_z`` lies below (x, y).

        Returns ``default`` (True by default) on error so it never blocks a valid placement."""
        try:
            top = control.support_top_z(self.model, self.data,
                                        (float(x), float(y)),
                                        exclude_body=self.body_id)
            if top is None:
                return False
            return abs(float(top) - float(surface_z)) <= 0.12
        except Exception:
            return default

    def interior_cavity(self):
        """Largest measured interior cavity of the subtree; None if the body encloses nothing.

        See ``cavity.measure_interior_cavity_raw``. A measurement error
        propagates rather than reading as "no interior", which would tell the
        caller to open a door that is not the problem."""
        from robocommons.core.cavity import measure_interior_cavity_raw
        return measure_interior_cavity_raw(self.model, self.data,
                                           self.body_id)

    @property
    def spawn_quat(self):
        """The asset's model-declared rest orientation: the free joint's ``qpos0`` quat (wxyz).

        For example a tray whose root quaternion (0.5, 0.5, 0.5, 0.5) lays it
        flat. Identity when there is no free joint or the quaternion is
        degenerate. ``place_on`` seats at this by default; seating a mesh at
        identity can stand it on its side."""
        adr = control._free_qpos_adr(self.model, self.body_id)
        if adr is None:
            return (1.0, 0.0, 0.0, 0.0)
        q = np.asarray(self.model.qpos0[adr + 3:adr + 7], dtype=float)
        n = float(np.linalg.norm(q))
        if not np.isfinite(n) or n < 1e-9:
            return (1.0, 0.0, 0.0, 0.0)
        return tuple(float(v) for v in (q / n))

    def _subtree_trimesh(self):
        """The subtree's mesh geoms as one trimesh in the root-body frame, from the compiled model.

        None when there are no mesh geoms or trimesh is unavailable."""
        try:
            import trimesh
        except Exception:
            return None
        import copy
        import mujoco
        m, d = self.model, copy.copy(self.data)
        # Geometry needs current kinematics, not a solve that mutates the
        # live state's warmstart or other integration inputs.
        mujoco.mj_kinematics(m, d)
        rot = np.asarray(d.xmat[self.body_id], float).reshape(3, 3)
        org = np.asarray(d.xpos[self.body_id], float)
        verts, faces, off = [], [], 0
        for g in sorted(control.body_geom_ids(m, self.body_id)):
            if int(m.geom_type[g]) != int(mujoco.mjtGeom.mjGEOM_MESH):
                continue
            mid = int(m.geom_dataid[g])
            if mid < 0:
                continue
            va, vn = int(m.mesh_vertadr[mid]), int(m.mesh_vertnum[mid])
            fa, fn = int(m.mesh_faceadr[mid]), int(m.mesh_facenum[mid])
            gr = np.asarray(d.geom_xmat[g], float).reshape(3, 3)
            gt = np.asarray(d.geom_xpos[g], float)
            vw = np.asarray(m.mesh_vert[va:va + vn], float).dot(gr.T) + gt
            verts.append((vw - org).dot(rot))  # world → root-body frame
            faces.append(np.asarray(m.mesh_face[fa:fa + fn], int) + off)
            off += vn
        if not verts:
            return None
        try:
            return trimesh.Trimesh(vertices=np.vstack(verts),
                                   faces=np.vstack(faces), process=False)
        except Exception:
            return None

    @property
    def stable_orientations(self):
        """Candidate resting orientations as dicts with ``"quat"`` (wxyz).

        The spawn pose comes first, then the stable poses of the prop's mesh
        (``stable_poses.compute_stable_orientations`` on ``mesh_path``, else the
        subtree's compiled meshes), most probable first. Spawn only when that
        fails or there is no mesh. Cached per (model, body), since it takes
        seconds. These are analytic proposals; settling decides which hold."""
        per = _STABLE_POSE_CACHE.setdefault(self.model, {})
        cached = per.get(self.body_id)
        if cached is not None:
            return cached
        spawn = {"quat": self.spawn_quat, "probability": 1.0,
                 "source": "declared_spawn", "probability_scope": "selection_weight"}
        out = [spawn]
        with suppress(Exception):
            from robocommons.core.stable_poses import compute_stable_orientations
            src = self._mesh_path or self._subtree_trimesh()
            if src is not None:
                for p in compute_stable_orientations(src):
                    if tuple(p["quat"]) != tuple(spawn["quat"]):
                        out.append(dict(p))
        per[self.body_id] = out
        return out

    # ── pose actuation (raw qpos write) ──────────────────────────────────────
    def set_pose(self, position=None, quat=None) -> None:
        import mujoco
        adr = control._free_qpos_adr(self.model, self.body_id)
        if adr is None:
            # Raise, never no-op: a fixture that "moved" without moving is a
            # false success. Verbs check is_welded first.
            raise ValueError(
                "body is welded (a scene fixture) — no free-joint root pose "
                "to write; place a movable prop instead, or drive its "
                "joints via mujoco_set_state")
        if position is not None:
            self.data.qpos[adr:adr + 3] = np.asarray(position, dtype=float)[:3]
        if quat is not None:
            self.data.qpos[adr + 3:adr + 7] = np.asarray(quat, dtype=float)[:4]
        # A teleported body must not keep its old velocity: even a small
        # residual spin can tip a placed prop over.
        dof = control._free_dofadr(self.model, self.body_id)
        if dof is not None:
            self.data.qvel[dof:dof + 6] = 0.0
        mujoco.mj_forward(self.model, self.data)

    # ── settle + stability (raw) ─────────────────────────────────────────────
    def get_velocities(self):
        dof = control._free_dofadr(self.model, self.body_id)
        if dof is None:
            return np.zeros(6)
        return np.asarray(self.data.qvel[dof:dof + 6], dtype=float)

    @property
    def is_welded(self) -> bool:
        """True when the body has no free joint: a scene fixture (sink, microwave, counter).

        Props can be placed on, in or beside a fixture, but it is never moved.
        Unlike ``is_static``, which only says the body is not moving."""
        return control._free_qpos_adr(self.model, self.body_id) is None

    def is_static(self, atol: float = 1e-3) -> bool:
        return bool(np.allclose(self.get_velocities(), 0.0, atol=atol))

    def is_colliding(self, other) -> bool:
        """Whether this subtree touches ``other``'s.

        ``other`` is a MeasuredProp, anything with ``body_id``, or a body id.
        Uses ``stability.contact_between``, as the placement verbs do."""
        obid = int(getattr(other, "body_id", other))
        return stability.contact_between(
            self.data, control.body_geom_ids(self.model, self.body_id),
            control.body_geom_ids(self.model, obid))

    def settle_until_static(self, max_steps: int = 500, *, atol: float = 1e-3,
                            past_n: int = 3) -> int:
        """Step physics until the body rests; returns the steps taken (at most ``max_steps``).

        Rest is a velocity norm below ``atol`` for ``past_n`` consecutive steps,
        or, while in contact, a pose that stays put: under 0.1 mm and 0.02° over 30
        steps, or under 0.5 mm and 0.1° over 100 steps. The pose tests are needed
        because contact chatter on nonconvex meshes can hold the velocity above
        ``atol`` while the pose is static. Records settle evidence
        (``control.record_settle_evidence``). Velocities are not zeroed;
        validation's hold window decides real stability."""
        import mujoco
        static_run = 0
        i = 0
        ring: list = []
        start_time = float(self.data.time)
        initial_qvel_norm = float(np.linalg.norm(self.get_velocities()))
        pre_qvel_norm = initial_qvel_norm
        mode, observed_window = "step_limit", ()
        # Chatter exit (as in settle_raw): a prop chattering against an
        # articulated fixture never meets the short gate. Bounded motion over
        # 100 steps (<0.5 mm, <0.1°, in contact) counts as rest; real falls and
        # rolls leave that envelope within ~20 steps.
        win = 100
        for i in range(1, int(max_steps) + 1):
            mujoco.mj_step(self.model, self.data)
            pre_qvel_norm = float(np.linalg.norm(self.get_velocities()))
            if float(np.linalg.norm(self.get_velocities())) < atol:
                static_run += 1
                if static_run >= past_n:
                    mode = "natural_static"
                    observed_window = (ring + [(
                        np.asarray(self.body.get_position(), float).copy(),
                        np.asarray(self.body.get_quaternion(), float).copy())])[-win:]
                    break
            else:
                static_run = 0
            # Native xpos/xquat are mutable views: past samples must not track
            # the current body and falsely prove zero drift during a real fall.
            ring.append((np.asarray(self.body.get_position(), float).copy(),
                         np.asarray(self.body.get_quaternion(), float).copy()))
            if len(ring) > win:
                ring.pop(0)
            if len(ring) > 30:
                p0, q0 = ring[-31]
                p1, q1 = ring[-1]
                if float(np.linalg.norm(p1 - p0)) < 1e-4:
                    dot = min(1.0, abs(float(np.dot(q0, q1))))
                    if (2.0 * float(np.degrees(np.arccos(dot))) < 0.02
                            and self._in_any_contact()):
                        mode, observed_window = "pose_window_observed", ring[-31:]
                        break
            if len(ring) == win and i % 10 == 0:
                P = np.stack([p for p, _ in ring])
                Q = np.stack([q for _, q in ring])
                if float(np.linalg.norm(P - P[0], axis=1).max()) < 5e-4:
                    dots = np.clip(np.abs(Q @ Q[0]), 0.0, 1.0)
                    if (float(np.max(2.0 * np.degrees(np.arccos(dots)))) < 0.1
                            and self._in_any_contact()):
                        mode, observed_window = "chatter_window_observed", ring[:]
                        break
        control.record_settle_evidence(self.model, self.data,
            source="MeasuredProp.settle_until_static", mode=mode,
            steps=i, start_time=start_time, initial_qvel_norm=initial_qvel_norm,
            pre_qvel_norm=pre_qvel_norm, window=observed_window or ring,
            body_id=self.body_id, contact_required=mode.startswith(("pose_window", "chatter_window")))
        return i

    @property
    def settle_evidence(self):
        return control.settle_evidence(self.data, self.body_id)

    def _in_any_contact(self) -> bool:
        """True if any subtree geom is in an active contact (free fall is not rest)."""
        try:
            gids = control.body_geom_ids(self.model, self.body_id)
            d = self.data
            return any(int(d.contact[k].geom1) in gids
                       or int(d.contact[k].geom2) in gids
                       for k in range(int(d.ncon)))
        except Exception:
            return False

    def _on_support(self) -> Optional[bool]:
        # Any recorded support counts (saddle, bridge, nested stack); same
        # control.on_support_fact the probe tier uses.
        bodies = [int(b) for b in (getattr(self, "support_bodies", None) or ())
                  if int(b) >= 0]
        if (self.support_body is not None and int(self.support_body) >= 0
                and int(self.support_body) not in bodies):
            bodies.append(int(self.support_body))
        if not bodies:
            return None
        try:
            return control.on_support_fact(
                self.model, self.data, self.body_id, bodies)
        except Exception:
            return None

    def is_stably_settled(self, tilt_tol_deg: float = stability.TILT_TOL_DEG) -> bool:
        refs = list(self.stable_orientations) + list(self._measured_rest_quats)
        try:
            _contacted = bool(self._in_any_contact())
        except Exception:
            _contacted = None
        try:
            speed = stability.collision_speed(self.model, self.data, self.body_id)["bound_m_s"]
        except Exception:
            speed = None
        v = stability.stability_verdict(
            speed_m_s=speed,
            tilt=stability.tilt_deg(self.body.get_quaternion(), refs),
            on_support=self._on_support(),
            contacted=_contacted,
            tilt_tol_deg=tilt_tol_deg,
        )
        return bool(v["stable"])

    def _record_rest_orientation(self) -> None:
        """Record the current quat as a rest pose (up to 8) when static on a world-rooted support."""
        with suppress(Exception):
            if self.support_body is None or int(self.support_body) < 0:
                return
            # support must be world-rooted (not itself a free body)
            if control._free_qpos_adr(self.model, int(self.support_body)) is not None:
                return
            if not self.is_static() or not self._on_support():
                return
            q = tuple(float(v) for v in self.body.get_quaternion())
            seen = [tuple(x) for x in self._measured_rest_quats]
            if q not in seen and len(self._measured_rest_quats) < 8:
                self._measured_rest_quats.append(q)

    # ── articulated state (raw joint writes) ──────────────────────────────────
    def _articulated_joints(self) -> list:
        """Hinge/slide joints of the subtree as ``(name, jid, qposadr, range)``.

        ``range`` is None unless the joint is limited."""
        import mujoco
        out = []
        for b in control._subtree_body_ids(self.model, self.body_id):
            jadr = int(self.model.body_jntadr[b])
            jnum = int(self.model.body_jntnum[b])
            for j in range(jadr, jadr + jnum):
                if int(self.model.jnt_type[j]) not in (
                        int(mujoco.mjtJoint.mjJNT_HINGE),
                        int(mujoco.mjtJoint.mjJNT_SLIDE)):
                    continue
                name = mujoco.mj_id2name(
                    self.model, mujoco.mjtObj.mjOBJ_JOINT, j) or f"joint_{j}"
                rng = np.asarray(self.model.jnt_range[j], float)
                limited = (bool(self.model.jnt_limited[j])
                           and np.all(np.isfinite(rng)) and rng[1] > rng[0])
                out.append((name, j, int(self.model.jnt_qposadr[j]),
                            rng if limited else None))
        return out

    def get_state(self) -> dict:
        """``{joint_name: fraction}`` for each limited hinge or slide joint in the subtree.

        The fraction is the position within the joint's range: 0 at the lower
        limit, 1 at the upper. Joints without a range are left out. The read
        side of ``set_state``; ``is_at_state`` checks it."""
        out = {}
        for name, _jid, qadr, rng in self._articulated_joints():
            if rng is None:
                continue
            span = float(rng[1]) - float(rng[0])
            if span <= 0:
                continue
            out[name] = float(
                (float(self.data.qpos[qadr]) - float(rng[0])) / span)
        return out

    def set_state(self, state=None, target_state=None) -> None:
        """Set joints to fractions of their range: 0 is the lower limit, 1 the upper.

        A scalar ``state`` (default 1.0) drives every limited hinge or slide
        joint in the subtree. A dict, as ``state`` or ``target_state``, maps
        joint names to fractions; a key matches joints named exactly that or
        ending in ``/key`` or ``_key`` (so attach-prefixed names match), else
        any name ending in ``key``, and one value drives every joint it
        matches. Values are clipped to [0, 1].

        Raises ``PrimitiveResolutionError`` before writing anything when the body
        has no hinge or slide joints, a key matches no joint, a matched joint
        has no range (a fraction is undefined, and skipping it would pass with
        the joint unmoved), or a scalar finds no limited joint. Zeroes the
        joints' velocity and acceleration, then runs ``mj_forward``. Joint
        friction and actuators are unchanged, so a set pose does not show the
        robot can actuate it."""
        import mujoco

        from robocommons.core.errors import PrimitiveResolutionError
        joints = self._articulated_joints()
        if not joints:
            raise PrimitiveResolutionError(
                f"set_state: body {self.body_id} has no hinge/slide joints "
                f"in its subtree — not an articulated prop")
        mapping = (target_state if isinstance(target_state, dict)
                   else state if isinstance(state, dict) else None)
        if mapping is not None:
            sel = []
            for key, val in mapping.items():
                k = str(key)
                # Separator-bounded first ('door' must not match 'trapdoor');
                # bare suffix only as a fallback.
                match = [jt for jt in joints
                         if jt[0] == k or jt[0].endswith("/" + k)
                         or jt[0].endswith("_" + k)]
                if not match:
                    match = [jt for jt in joints if jt[0].endswith(k)]
                if not match:
                    raise PrimitiveResolutionError(
                        f"set_state: no subtree joint matches {k!r} "
                        f"(have: {[jt[0] for jt in joints]})")
                # One value drives every match ({'door': 1.0} opens both doors).
                # An unlimited match raises before any write: a fraction needs a
                # range, and skipping the write would pass with qpos unmoved.
                unl = [mt[0] for mt in match if mt[3] is None]
                if unl:
                    raise PrimitiveResolutionError(
                        f"set_state: joint(s) {unl} matching {k!r} are "
                        f"UNLIMITED (no compiled range) — a normalized [0,1] "
                        f"fraction is undefined; drive the qpos directly or "
                        f"give the joint a range "
                        f"(matched: {[mt[0] for mt in match]})")
                sel.extend((mt, float(val)) for mt in match)
        else:
            v = float(state if state is not None else
                      target_state if target_state is not None else 1.0)
            sel = [(jt, v) for jt in joints if jt[3] is not None]
            if not sel:
                raise PrimitiveResolutionError(
                    f"set_state: no LIMITED hinge/slide joint in body "
                    f"{self.body_id}'s subtree to drive with a normalized "
                    f"scalar")
        # Every selected joint has a range; never skip one (a silent no-op).
        for (name, j, qadr, rng), v in sel:
            target_q = float(
                np.interp(np.clip(v, 0.0, 1.0), [0.0, 1.0], rng))
            self.data.qpos[qadr] = target_q
            if hasattr(self.model, "qpos_spring"):
                self.model.qpos_spring[qadr] = target_q
            dadr = int(self.model.jnt_dofadr[j])
            self.data.qvel[dadr] = 0.0
            self.data.qacc[dadr] = 0.0
        mujoco.mj_forward(self.model, self.data)

    # ── verb methods (stack_on calls ref.place_on) ─────────────────────────
    def place_on(self, surface, **kw):
        from robocommons.core.placement_ops import place_on
        return place_on(self, surface, **kw)

    def place_inside(self, container, **kw):
        from robocommons.core.placement_ops import place_inside
        return place_inside(self, container, **kw)

    def stack_on(self, below, **kw):
        from robocommons.core.placement_ops import stack_on
        return stack_on(self, below, **kw)

    def place_beside(self, reference, direction, **kw):
        from robocommons.core.placement_ops import place_beside
        return place_beside(self, reference, direction, **kw)


# ── Gap tokens and a prop's extent along a direction ─────────────────────────


_GAP_TOKENS = ("touching", "gripper_clearance", "one_footprint",
               "two_footprints", "safe")


def _gap_from_touching(token: str, touching: float) -> float:
    """Gap token to metres, given the centre-to-centre touching distance.

    Shared by ``_resolve_gap`` (isotropic) and ``place_beside`` (directional)
    so both read the tokens identically."""
    t = float(touching)
    if token == "touching":
        return t
    elif token == "gripper_clearance":
        return t + 0.02
    elif token == "one_footprint":
        return 2 * t
    elif token == "two_footprints":
        return 4 * t
    elif token == "safe":
        return t + 0.04
    raise ValueError(
        f"Unknown gap token '{token}'; expected {'|'.join(_GAP_TOKENS)}")


def _half_extent_along(prop, direction_xy) -> float:
    """Extent of a prop's world AABB along a unit XY direction: ``hx*|ux| + hy*|uy|``.

    Uses the collidable per-axis half-extents when the prop has them (the same
    rectangle is_beside and the audit read), else ``footprint_radius``, which
    is also returned for a zero direction."""
    he = (getattr(prop, "half_extents_collidable_xy", None)
          or getattr(prop, "half_extents_xy", None))
    fr = float(getattr(prop, "footprint_radius", 0.0) or 0.0)
    if he is None:
        return fr
    u = np.asarray(direction_xy, dtype=float).reshape(-1)[:2]
    n = float(np.hypot(u[0], u[1])) if u.size >= 2 else 0.0
    if n <= 1e-9:
        return fr
    u = u / n
    return float(abs(float(he[0])) * abs(u[0]) + abs(float(he[1])) * abs(u[1]))


# ── Probe scenes, asset facts and settled poses ──────────────────────────────


def build_raw_probe_scene(prop_mjcf, *, prop_name: str = "probe_asset",
                          support_name: str = "table", support_top_z: float = 0.4):
    """A scratch scene for measuring one asset: ground, a support box and the prop.

    The 0.8 m square box named ``support_name`` has its top at
    ``support_top_z`` (m); the prop's MJCF is attached 0.2 m above it via
    ``scene_assembly.assemble_scene``. Returns ``(model, data,
    prop_body_id, support_body_id)``. Descriptors' ``build_probe_env`` use
    this, so a framework only supplies the asset's MJCF."""
    from robocommons.core.scene_assembly import assemble_scene
    half = float(support_top_z) / 2.0
    scaffold = (f'<geom name="ground" type="plane" size="5 5 0.1"/>'
                f'<body name="{support_name}" pos="0 0 {half}">'
                f'<geom type="box" size="0.4 0.4 {half}"/></body>')
    m, d, ids = assemble_scene(
        [(prop_name, prop_mjcf, (0.0, 0.0, float(support_top_z) + 0.2))],
        scaffold=scaffold)
    return m, d, int(ids[prop_name]), int(ids[support_name])


def measure_asset_facts(prop_mjcf, *, settle: bool = True) -> dict:
    """Measure an asset's registration facts from its MJCF in a probe scene.

    Returns ``bounding_box`` (x, y, z extents in m of the world AABB, after
    settling when ``settle``), ``mass`` (subtree mass, kg),
    ``footprint_radius``, ``height`` and ``spawn_quat``, for writing a
    framework's asset registry entry (e.g. MolmoSpaces object metadata)."""
    m, d, pb, _sb = build_raw_probe_scene(prop_mjcf)
    prop = MeasuredProp(m, d, pb)
    if settle:
        prop.settle_until_static()
    mn, mx = prop._aabb()
    return {
        "bounding_box": {"x": float(mx[0] - mn[0]),
                         "y": float(mx[1] - mn[1]),
                         "z": float(mx[2] - mn[2])},
        "mass": float(m.body_subtreemass[pb]),
        "footprint_radius": float(prop.footprint_radius),
        "height": float(mx[2] - mn[2]),
        "spawn_quat": tuple(prop.spawn_quat),
    }


def settled_object_poses(descriptor, env, names) -> dict:
    """World pose ``[x, y, z, qw, qx, qy, qz]`` of each named body, keyed by MJCF body name.

    For writing settled poses into a framework's per-object pose overrides
    (e.g. MolmoSpaces ``scene_modifications.object_poses``, also wxyz).
    Resolves bodies as ``measured_prop_for`` does; names that do not resolve
    are skipped."""
    data = _raw_data(descriptor, env)
    # Key by MJCF body name, not alias: framework consumers (molmo's
    # JsonEvalTaskSampler) reject aliases. Falls back to the given name when
    # the model cannot be read.
    try:
        model = _raw_model(descriptor, env)
    except Exception:
        model = None
    out = {}
    for name in names:
        try:
            bid = _body_id(descriptor, env, name)
            key = name
            if model is not None:
                raw = getattr(model.body(bid), "name", "") or ""
                if raw:
                    key = str(raw)
            out[key] = ([float(v) for v in data.xpos[bid]]
                        + [float(v) for v in data.xquat[bid]])
        except Exception:
            continue  # unresolved body — skip (fail-open)
    return out


import contextlib as _contextlib


@_contextlib.contextmanager
def articulation_probe_state(model, data):
    """Context manager that restores qpos, qvel, act, time and ``dof_frictionloss`` on exit.

    Wrap a counterfactual articulation probe in it so stepping or friction
    changes leave no trace; ``mj_forward`` then re-derives the world state.
    """
    import mujoco
    qpos0 = np.array(data.qpos, copy=True)
    qvel0 = np.array(data.qvel, copy=True)
    fric0 = np.array(model.dof_frictionloss, copy=True)
    act0 = np.array(data.act, copy=True)
    time0 = float(data.time)
    try:
        yield
    finally:
        data.qpos[:] = qpos0
        data.qvel[:] = qvel0
        data.act[:] = act0
        data.time = time0
        model.dof_frictionloss[:] = fric0
        mujoco.mj_forward(model, data)


__all__ = ["MeasuredProp", "measured_prop_for", "build_raw_probe_scene",
           "measure_asset_facts", "settled_object_poses",
           "articulation_probe_state"]
