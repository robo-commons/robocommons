"""Stable resting orientations of a mesh on a horizontal plane, from trimesh.

``compute_stable_orientations`` runs trimesh's ``compute_stable_poses`` on
the mesh's convex hull: the orientations it can rest in, with quasi-static
probabilities. Deliberate placement takes the most probable pose;
randomized placement samples by probability (``sample_stable_orientation``).
These are analytic proposals for a flat support, not a guarantee of how the
prop settles on the actual support.

Results are cached in memory and on disk by mesh content, since the
computation can take seconds. ``roboeval/utils/stable_poses.py`` re-exports
this module, so RoboEval and ``MeasuredProp.stable_orientations`` share it.
"""
from __future__ import annotations

from robocommons.core.env import cache_dir

from contextlib import suppress
import hashlib
import json
import os
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Union

IDENTITY_ORIENTATION = {
    "quat": (1.0, 0.0, 0.0, 0.0),
    "probability": 1.0,  # internal selection weight; not observed certainty
    "source": "fallback_identity",
    "probability_scope": "selection_weight",
}

_CACHE: Dict[str, List[dict]] = {}
_CACHE_VERSION = "convex-hull-v1"

# compute_stable_poses can spin for minutes on a non-watertight mesh (normal
# props take under a second). Past the cap the mesh gets identity refs, which
# costs little: stable orientations are only optional tilt references.
_TIME_CAP_S = 5.0


def _content_key(mesh_source, mesh=None) -> Optional[str]:
    """Cache key from path, size and mtime (files) or vertex/face bytes (meshes).

    None if unhashable."""
    with suppress(Exception):
        if isinstance(mesh_source, (str, Path)):
            st = os.stat(str(mesh_source))
            return hashlib.md5(
                f"{_CACHE_VERSION}:{mesh_source}:{st.st_size}:{st.st_mtime_ns}".encode()
            ).hexdigest()
        m = mesh if mesh is not None else mesh_source
        v = getattr(m, "vertices", None)
        f = getattr(m, "faces", None)
        if v is not None and f is not None:
            import numpy as np
            h = hashlib.md5(_CACHE_VERSION.encode())
            h.update(np.asarray(v, float).tobytes())
            h.update(np.asarray(f).tobytes())
            return h.hexdigest()
    return None


def _disk_cache_path(key: str) -> Optional[Path]:
    return (cache_dir() / "stable_poses"
            / f"{key}.json")


def _bounded_stable_poses(mesh):
    """``trimesh.poses.compute_stable_poses`` capped at ``_TIME_CAP_S`` seconds.

    SIGALRM interrupts trimesh's Python topple loop. Off the main thread (no
    signals) large non-watertight meshes, the slow case, raise TimeoutError
    at once."""
    import signal

    import trimesh

    def _raise(_sig, _frm):
        raise TimeoutError("stable-pose cap")

    try:
        old = signal.signal(signal.SIGALRM, _raise)
    except (ValueError, AttributeError, OSError):  # not the main thread or non-POSIX OS
        faces = getattr(mesh, "faces", None)
        if (faces is not None and len(faces) > 4000
                and not bool(getattr(mesh, "is_watertight", True))):
            raise TimeoutError(
                "stable-pose precheck: large non-watertight mesh")
        return trimesh.poses.compute_stable_poses(mesh)
    signal.setitimer(signal.ITIMER_REAL, _TIME_CAP_S)
    try:
        return trimesh.poses.compute_stable_poses(mesh)
    finally:
        with suppress(ValueError, AttributeError, OSError):
            signal.setitimer(signal.ITIMER_REAL, 0.0)
            signal.signal(signal.SIGALRM, old)


def compute_stable_orientations(
    mesh_source: Union[str, Path, Any],
    *,
    max_poses: int = 4,
    min_probability: float = 0.01,
) -> List[dict]:
    """Resting orientations of a mesh on a horizontal plane.

    Args:
        mesh_source: path to .obj/.stl, or a loaded ``trimesh.Trimesh``.
        max_poses: keep at most this many poses (most probable first).
        min_probability: drop poses rarer than this (noise floor).

    Returns:
        ``[{"quat": (w, x, y, z), "probability": p}, ...]`` sorted by
        probability descending. ``source`` and ``probability_scope`` distinguish
        analytic probabilities from unverified fallback selection weights.
        Falls back to ``[IDENTITY_ORIENTATION]`` when trimesh is
        unavailable, the mesh fails to load, the computation exceeds
        ``_TIME_CAP_S``, or no pose reaches ``min_probability``, so placement
        always has an orientation.
    """
    policy = f"{int(max_poses)}:{float(min_probability):g}"
    content_key = _content_key(mesh_source)
    cache_key = f"{content_key}:{policy}" if content_key is not None else None
    if cache_key is not None and cache_key in _CACHE:
        return _CACHE[cache_key]

    poses: Optional[List[dict]] = None
    disk_key: Optional[str] = None
    persist = False
    try:
        import trimesh
        from trimesh import transformations as tf

        if isinstance(mesh_source, (str, Path)):
            mesh = trimesh.load(str(mesh_source), force="mesh")
        else:
            mesh = mesh_source

        # Disk cache across sandbox processes (pose sets are fixed per mesh
        # content); a failed read or write just means recomputing.
        disk_key = f"{content_key}-{policy}" if content_key else None
        if disk_key:
            dp = _disk_cache_path(disk_key)
            try:
                if dp is not None and dp.is_file():
                    loaded = json.loads(dp.read_text())
                    # Untagged entries keep their weights but claim no analysis.
                    poses = [{**p, "quat": tuple(p["quat"]),
                              "probability": float(p["probability"]),
                              "source": p.get("source", "legacy_cache"),
                              "probability_scope": p.get("probability_scope", "unspecified")}
                             for p in loaded]
                    # Apply this call's min_probability and max_poses to the cached set.
                    poses = [p for p in poses
                             if p["probability"] >= min_probability]
                    poses.sort(key=lambda d: -d["probability"])
                    poses = poses[:max_poses] or [dict(IDENTITY_ORIENTATION)]
                    persist = True
            except Exception:
                poses = None

        if poses is None:
            # Stable faces lie on the convex hull; a non-watertight mesh's raw
            # centre of mass can sit outside it and stall the topple loop.
            transforms, probs = _bounded_stable_poses(mesh.convex_hull)
            poses = []
            for T, p in zip(transforms, probs):
                if p < min_probability:
                    continue
                quat = tf.quaternion_from_matrix(T)  # (w, x, y, z)
                poses.append({
                    "quat": tuple(float(v) for v in quat),
                    "probability": float(p),
                    "source": "trimesh.convex_hull",
                    "probability_scope": "quasistatic_pose_distribution",
                })
            poses.sort(key=lambda d: -d["probability"])
            poses = poses[:max_poses]
            if not poses:
                poses = [dict(IDENTITY_ORIENTATION)]
            else:
                persist = True
    except TimeoutError as e:
        print(f"[stable_poses] capped: {e} — identity refs for this mesh",
              file=sys.stderr)
        poses = [dict(IDENTITY_ORIENTATION)]
    except Exception:
        poses = [dict(IDENTITY_ORIENTATION)]

    if disk_key and persist:
        with suppress(Exception):  # unwritable from this process — next one recomputes
            dp = _disk_cache_path(disk_key)
            if dp is not None and not dp.is_file():
                dp.parent.mkdir(parents=True, exist_ok=True)
                dp.write_text(json.dumps(poses))

    if cache_key is not None:
        _CACHE[cache_key] = poses
    return poses


def orientation_evidence(poses) -> List[dict]:
    """Pose proposals copied for the authoring model, without presenting weights as certainty.

    A ``probability`` that is not a trimesh quasi-static distribution is
    renamed ``selection_weight``; untagged entries get
    ``source="native_reported"`` and ``probability_scope="unspecified"``. The
    input is not modified.
    """
    result = []
    for pose in poses:
        row = dict(pose) if isinstance(pose, dict) else {"quat": pose}
        row.setdefault("source", "native_reported")
        row.setdefault("probability_scope", "unspecified")
        if row["probability_scope"] != "quasistatic_pose_distribution":
            if "probability" in row:
                row["selection_weight"] = row.pop("probability")
        result.append(row)
    return result


def sample_stable_orientation(
    poses: List[dict],
    *,
    rng=None,
    deliberate: bool = False,
) -> tuple:
    """Pick an orientation quat from a stable-pose set.

    ``deliberate=True`` → the first proposal (canonical placement).
    Otherwise → weighted sample; weights may be analytic probabilities or
    canonical/fallback preferences. The resulting pose still needs settling.
    """
    import numpy as np

    if not poses:
        return IDENTITY_ORIENTATION["quat"]
    if deliberate or len(poses) == 1:
        return tuple(poses[0]["quat"])
    weights = np.array([p["probability"] for p in poses], dtype=float)
    weights = weights / weights.sum()
    if rng is not None:
        idx = int(rng.choice(len(poses), p=weights))
    else:
        idx = int(np.random.choice(len(poses), p=weights))
    return tuple(poses[idx]["quat"])


__all__ = [
    "IDENTITY_ORIENTATION",
    "compute_stable_orientations",
    "sample_stable_orientation",
    "orientation_evidence",
]
