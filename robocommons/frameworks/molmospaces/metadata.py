"""Native MolmoSpaces object metadata for an exported scene."""
from copy import deepcopy


def export_scene_metadata(env, model):
    """Native scene metadata cut down to the bodies in ``model``, with a status.

    Body names and local frames survive MuJoCo serialization, so records are
    kept for bodies still in the exported model, and ``name_map`` entries for
    missing bodies, joints or sites are pruned. Donors and clones get no
    invented records; free bodies without one are listed in
    ``unmapped_free_bodies``. Returns ``{"scene_metadata",
    "scene_metadata_status"}``; raises ValueError on malformed metadata.
    """
    import mujoco
    from robocommons.core.framework import task_attr

    owner = getattr(env, "_env", env)
    metadata = getattr(owner, "current_scene_metadata", None)
    source = task_attr(owner, "_robocommons_native_scene_path")
    if metadata is None and source:
        from molmo_spaces.utils.scene_metadata_utils import get_scene_metadata
        metadata = get_scene_metadata(source)
    status = {"status": "unavailable", "source": str(source) if source else None}
    if metadata is None:
        status["reason"] = "Native scene metadata is unavailable; asset identities were not inferred."
        return {"scene_metadata": None, "scene_metadata_status": status}
    if not isinstance(metadata, dict) or not isinstance(metadata.get("objects"), dict):
        raise ValueError("Native scene metadata must contain an objects mapping")
    metadata = deepcopy(metadata)
    names = {model.body(i).name for i in range(1, model.nbody)}
    metadata["objects"] = {name: record for name, record in metadata["objects"].items()
                           if name in names}
    # name_map keys are scene names, values native asset names. Prune by key
    # only; grasp loaders need the values.
    kinds = {"bodies": mujoco.mjtObj.mjOBJ_BODY,
             "joints": mujoco.mjtObj.mjOBJ_JOINT,
             "sites": mujoco.mjtObj.mjOBJ_SITE}
    pruned, unverified = {}, {}
    for name, record in metadata["objects"].items():
        if not isinstance(record, dict) or not isinstance(record.get("name_map", {}), dict):
            raise ValueError(f"Invalid native object/name_map metadata for {name!r}")
        for namespace, mapping in record.get("name_map", {}).items():
            if namespace not in kinds:
                unverified.setdefault(name, []).append(namespace)
                continue  # keep unknown namespaces, flagged as unverified
            if not isinstance(mapping, dict):
                raise ValueError(f"Invalid native {namespace} mapping for {name!r}")
            absent = sorted(key for key in mapping
                            if mujoco.mj_name2id(model, kinds[namespace], key) < 0)
            if absent:
                pruned.setdefault(name, {})[namespace] = absent
                record["name_map"][namespace] = {
                    key: value for key, value in mapping.items() if key not in absent}
    free_bodies = {model.body(int(model.jnt_bodyid[j])).name
                   for j in range(model.njnt)
                   if model.jnt_type[j] == mujoco.mjtJoint.mjJNT_FREE}
    missing = sorted(free_bodies - metadata["objects"].keys())
    status.update(status="partial" if missing or pruned or unverified else "available",
                  object_count=len(metadata["objects"]), unmapped_free_bodies=missing,
                  pruned_name_map_entries=pruned, unverified_name_map_namespaces=unverified,
                  scope="Native identity mapping only; grasp safety and whole-asset integrity are not certified.")
    return {"scene_metadata": metadata, "scene_metadata_status": status}
