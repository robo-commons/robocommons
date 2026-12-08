"""Raw MuJoCo geometry readouts for scene-tool responses, with what each does not establish."""

def _collision_shape(model, geom_id):
    """The shape MuJoCo collides the geom as: ``convex_hull`` for a mesh, else its geom type."""
    import mujoco
    kind = mujoco.mjtGeom(int(model.geom_type[geom_id])).name.removeprefix("mjGEOM_").lower()
    return {"mesh": "convex_hull", "sdf": "signed_distance_field"}.get(kind, kind)


def _cavity_provenance(model, provenance, *, data=None):
    """Add body names, the body's contact geoms and pose, and a scope note to a cavity's provenance.

    The scope note says the cavity is not verified collision-free."""
    from collections import Counter
    from robocommons.core.control import body_geom_ids

    out = dict(provenance)
    out.update(frame="world", units="m", collision_free_interior_verified=None,
               whole_object_fit_verified=None)
    for key in ("bound_body_id", "selected_body_id"):
        body = out.get(key)
        if model is not None and body is not None and 0 <= int(body) < model.nbody:
            out[key.removesuffix("_id")] = model.body(int(body)).name
    selected = out.get("selected_body_id")
    body = selected if selected is not None else out.get("bound_body_id")
    if model is None or body is None or not 0 <= int(body) < model.nbody:
        out["collision_representation"] = {"status": "unavailable"}
        return out
    body = int(body)
    geoms = body_geom_ids(model, body)
    # Explicit native contact pairs can enable contact despite zero geom masks.
    paired = set(map(int, model.pair_geom1)) | set(map(int, model.pair_geom2))
    colliders = [g for g in geoms if model.geom_contype[g] or model.geom_conaffinity[g] or g in paired]
    kinds = dict(Counter(_collision_shape(model, g) for g in colliders))
    out["collision_representation"] = {
        "status": "measured", "scope": "selected body subtree; masks or explicit contact pairs",
        "body_id": body, "geom_count": len(geoms), "contact_geom_count": len(colliders),
        "shapes": kinds, "single_convex_mesh": len(colliders) == 1 and kinds.get("convex_hull") == 1,
    }
    if data is not None:
        out["selected_body_pose_world"] = {
            "position": data.xpos[body].tolist(), "quaternion_wxyz": data.xquat[body].tolist()}
    out["verification_scope"] = (
        "Reader-proposed cavity, not a collision-free containment certificate. Ordinary mesh "
        "contact uses its convex hull; visual hollowness and ray hits do not verify empty volume. "
        "Test the whole object's fit and isolated native contacts at the intended pose.")
    return out


def _part_geometry_state(prop) -> tuple[list, dict]:
    """Rows for up to 64 named geoms in ``prop``'s body subtree, plus a completeness summary.

    Each row gives the geom's world and root-body-frame centre, size, type,
    contact masks and collision shape. Names are not interpreted as parts."""
    import mujoco
    import numpy as np

    from robocommons.core import control
    from robocommons.core.placement_ops._shared import _raw_handles_of

    summary = {
        "scope": "raw geoms in requested body subtree",
        "total": None, "returned": 0, "omitted": None, "unnamed": None,
        "limit": 64, "complete": False, "order": "compiled geom ID",
    }
    m, d, bid = _raw_handles_of(prop)
    if m is None or d is None or bid < 0:
        summary["error"] = "Raw MuJoCo model/data/body unavailable"
        return [], summary
    root_pos = np.asarray(d.xpos[int(bid)], float)
    root_rot = np.asarray(d.xmat[int(bid)], float).reshape(3, 3)
    rows = []
    unnamed = 0
    geom_ids = sorted(control.body_geom_ids(m, int(bid)))
    for gid in geom_ids:
        name = mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_GEOM, gid)
        if not name:
            unnamed += 1
            continue
        if len(rows) >= summary["limit"]:
            continue
        world = np.asarray(d.geom_xpos[gid], float)
        body_id = int(m.geom_bodyid[gid])
        data_id = int(m.geom_dataid[gid])
        mesh = (mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_MESH, data_id)
                if data_id >= 0 and int(m.geom_type[gid]) in (int(mujoco.mjtGeom.mjGEOM_MESH),
                    int(getattr(mujoco.mjtGeom, "mjGEOM_SDF", -1))) else None)
        rows.append({
            "name": name,
            "body": mujoco.mj_id2name(
                m, mujoco.mjtObj.mjOBJ_BODY, body_id) or str(body_id),
            "type": mujoco.mjtGeom(int(m.geom_type[gid])).name.removeprefix(
                "mjGEOM_").lower(),
            "size": [round(float(v), 6) for v in m.geom_size[gid]],
            "root_local_center": [
                round(float(v), 6) for v in root_rot.T.dot(world - root_pos)],
            "world_center": [round(float(v), 6) for v in world],
            "group": int(m.geom_group[gid]),
            "contype": int(m.geom_contype[gid]),
            "conaffinity": int(m.geom_conaffinity[gid]),
            "collision_shape": _collision_shape(m, gid),
            **({"mesh": mesh} if mesh else {}),
        })
    summary.update(total=len(geom_ids), returned=len(rows),
                   omitted=len(geom_ids) - len(rows), unnamed=unnamed,
                   complete=len(geom_ids) == len(rows))
    if not summary["complete"]:
        summary["guidance"] = (
            "Omitted geometry cannot establish absent parts. Inspect the native "
            "model/source or request an exact child body.")
    return rows, summary
