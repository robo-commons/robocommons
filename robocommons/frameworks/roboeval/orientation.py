"""Helper methods compiled into RoboEval tasks that have orientation goals.

:func:`support_methods` returns the source of two task methods, referenced by
``RoboEvalDescriptor.orientation_codegen``:

- ``_orientation_native_support(prop, surface)``: casts a 3 x 3 grid of
  downward rays over the prop's collision bounds and returns the fraction whose
  first collision hit is ``surface`` with a gap of -0.01 to 0.02 m, the
  defaults of RoboEval's ``support_fraction``. None if either has no colliders.
- ``_orientation_native_height(prop, quat)``: the height of the prop's
  collision bounds if it were rotated to ``quat``.

Visual-only geoms are ignored. Neither method changes simulator state.
"""
from textwrap import dedent


def support_methods() -> list[str]:
    return [dedent('''
        def _orientation_native_support(self, prop, surface):
            physics = prop._mojo.physics
            model, data = physics.model.ptr, physics.data.ptr
            def collision_ids(item):
                ids = {int(np.asarray(physics.bind(geom.mjcf).element_id).item())
                       for geom in item.colliders}
                return {gid for gid in ids if model.geom_contype[gid] or model.geom_conaffinity[gid]}
            own, target = collision_ids(prop), collision_ids(surface)
            if not own or not target:
                return None
            def bounds(gid):
                local_center, half = model.geom_aabb[gid, :3], model.geom_aabb[gid, 3:]
                rotation = data.geom_xmat[gid].reshape(3, 3)
                center = data.geom_xpos[gid] + rotation @ local_center
                extent = np.abs(rotation) @ half
                return center - extent, center + extent
            boxes = [bounds(gid) for gid in own]
            lower = np.min([box[0] for box in boxes], axis=0)
            upper = np.max([box[1] for box in boxes], axis=0)
            if not np.all(np.isfinite([lower, upper])) or np.any(upper <= lower):
                return None
            candidates = [(gid, *bounds(gid)) for gid in range(model.ngeom)
                          if gid not in own and (model.geom_contype[gid] or model.geom_conaffinity[gid])]
            direction, hits = np.array([0., 0., -1.]), 0
            for x in np.linspace(lower[0], upper[0], 3):
                for y in np.linspace(lower[1], upper[1], 3):
                    point = np.array([x, y, upper[2] + .01])
                    nearest, hit = np.inf, -1
                    for gid, low, high in candidates:
                        kind = model.geom_type[gid]
                        if kind != mujoco.mjtGeom.mjGEOM_PLANE and (
                                np.any(point[:2] < low[:2] - 1e-9)
                                or np.any(point[:2] > high[:2] + 1e-9)
                                or low[2] > point[2]):
                            continue
                        if kind == mujoco.mjtGeom.mjGEOM_MESH:
                            distance = float(mujoco.mj_rayMesh(model, data, gid, point, direction))
                        elif kind == mujoco.mjtGeom.mjGEOM_HFIELD:
                            distance = float(mujoco.mj_rayHfield(model, data, gid, point, direction))
                        else:
                            distance = float(mujoco.mju_rayGeom(data.geom_xpos[gid],
                                data.geom_xmat[gid], model.geom_size[gid], point, direction, kind))
                        if 0 <= distance < nearest:
                            nearest, hit = distance, gid
                    # First OTHER physical hit only: no rays through occluders.
                    # Native support_fraction defaults: max_gap=.02,
                    # max_penetration=.01 (metres).
                    gap = nearest - float(point[2] - lower[2])
                    hits += int(hit in target and -.01 <= gap <= .02)
            return hits / 9.0
    ''').strip(), dedent('''
        def _orientation_native_height(self, prop, quat):
            physics = prop._mojo.physics
            model, data = physics.model.ptr, physics.data.ptr
            current, proposed = np.empty(9), np.empty(9)
            mujoco.mju_quat2Mat(current, self._orientation_quaternion(prop.body.get_quaternion()))
            mujoco.mju_quat2Mat(proposed, self._orientation_quaternion(quat))
            delta = proposed.reshape(3, 3) @ current.reshape(3, 3).T
            origin = np.asarray(prop.body.get_position(), dtype=float)
            lower, upper = np.inf, -np.inf
            for geom in prop.colliders:
                gid = int(np.asarray(physics.bind(geom.mjcf).element_id).item())
                if not (model.geom_contype[gid] or model.geom_conaffinity[gid]):
                    continue
                rotation = data.geom_xmat[gid].reshape(3, 3)
                center = delta @ (data.geom_xpos[gid] - origin + rotation @ model.geom_aabb[gid, :3])
                extent = np.abs(delta @ rotation) @ model.geom_aabb[gid, 3:]
                lower, upper = min(lower, center[2] - extent[2]), max(upper, center[2] + extent[2])
            return float(upper - lower) if np.isfinite(upper - lower) else None
    ''').strip()]
