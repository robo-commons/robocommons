"""Direction words ("left", "front", ...) resolved from the live MuJoCo scene.

"left" can mean a fixed world axis (``placement_ops._shared._WORLD_DIRECTIONS``:
left = -x), the robot base's own axes, or a camera's view. This module
measures each frame from the live model instead of assuming one:

    frames = direction_frames(env)
    frames["world"]     fixed world-axis convention, for reference only
    frames["robot"]     from the live base quat d.xquat[robot_base_body_id]
    frames["workspace"] from the robot base toward the selected workspace
    frames["viewer"]    from cam_xmat of the rig observation camera

Each frame maps tokens to XY-projected world unit vectors (except the
viewer's ``top``/``bottom``) and carries a ``provenance`` string saying what
was measured. A frame that cannot be
observed is None, never guessed. Pass resolved vectors onward rather than
bare tokens, since each frame maps a token differently.

Relative placement (``place_beside``, ``is_beside``) uses the workspace frame
through ``resolve_relative_direction``. The viewer frame serves image-relative
words (``top``/``bottom``) and readability.
"""
from __future__ import annotations

from contextlib import suppress
from typing import Any, Dict, Optional

import numpy as np


def _xy_unit(v) -> Optional[list]:
    """XY-projected unit vector, or None for a vertical input."""
    v = np.asarray(v, dtype=float).copy()
    v[2] = 0.0
    n = float(np.linalg.norm(v))
    if n < 1e-6:
        return None
    return [round(float(x), 4) for x in v / n]


def _quat_rotate(q, v) -> np.ndarray:
    """Rotate vector ``v`` by unit quaternion ``q`` (MuJoCo wxyz order)."""
    q = np.asarray(q, dtype=float)
    q = q / (float(np.linalg.norm(q)) or 1.0)
    w, qv = q[0], q[1:]
    v = np.asarray(v, dtype=float)
    return v + 2.0 * np.cross(qv, np.cross(qv, v) + w * v)


def robot_frame_from_quat(quat) -> Optional[Dict[str, Any]]:
    """Robot-frame semantic directions from a base quaternion (wxyz).

    Base-frame convention (matches roboeval GeometryMixin token map):
    front = +x, left = +y; right/back are the mirrors. Vectors are
    world-frame, XY-projected."""
    front = _xy_unit(_quat_rotate(quat, [1.0, 0.0, 0.0]))
    left = _xy_unit(_quat_rotate(quat, [0.0, 1.0, 0.0]))
    if front is None or left is None:
        return None  # base pitched vertical — no planar robot frame
    return {
        "left": left,
        "right": [-c for c in left],
        "front": front,
        "back": [-c for c in front],
    }


def workspace_frame_from_points(base_pos, workspace_pos) -> Optional[Dict[str, Any]]:
    """Directions as seen from the robot base looking toward the workspace.

    ``forward``, ``back`` and ``behind`` point from the base toward the
    workspace, ``front`` points back toward the base, and ``left`` is 90°
    counterclockwise from forward. None when the two points coincide in XY or
    are invalid."""
    try:
        base = np.asarray(base_pos, dtype=float).reshape(-1)
        workspace = np.asarray(workspace_pos, dtype=float).reshape(-1)
        if base.size < 2 or workspace.size < 2:
            return None
        forward = _xy_unit([workspace[0] - base[0],
                            workspace[1] - base[1], 0.0])
        if (forward is None or not np.isfinite(base[:2]).all()
                or not np.isfinite(workspace[:2]).all()):
            return None
    except Exception:
        return None
    left = [-forward[1], forward[0], 0.0]
    return {
        "left": left,
        "right": [-c for c in left],
        "front": [-c for c in forward],
        "forward": forward,
        "back": forward,
        "behind": forward,
        "base_pos": [round(float(v), 4) for v in base[:3]],
        "workspace_pos": [round(float(v), 4) for v in workspace[:3]],
    }


def viewer_frame_from_xmat(xmat) -> Optional[Dict[str, Any]]:
    """Viewer-frame directions from a camera's ``cam_xmat``.

    ``cam_xmat`` is 3x3 with columns the camera's right, up and backward axes
    in world. ``left`` is ``-col0``. ``front`` points toward the viewer (an
    object in front of X sits between X and the camera); ``back``, ``behind``
    and ``forward`` point into the scene along the optical axis ``-col2``. For
    a camera looking straight down, into-the-scene comes from image-up instead,
    which gives the same horizontal direction for any downward pitch.

    ``top``/``bottom`` are the image-up axis (col1) in full 3-D, not projected
    to XY: close to world +z on a level camera, but not vertical on a tilted
    or overhead one. None when the camera is rolled so that no planar frame
    exists."""
    R = np.asarray(xmat, dtype=float).reshape(3, 3)
    left = _xy_unit(-R[:, 0])
    if left is None:
        return None  # camera rolled sideways — no planar viewer frame
    far = _xy_unit(-R[:, 2])  # optical axis into the scene
    if far is None:
        far = _xy_unit(R[:, 1])  # straight-down: image-up = scene-far
    if far is None:
        return None
    up = np.asarray(R[:, 1], dtype=float)
    n = float(np.linalg.norm(up))
    up = [round(float(c), 4) for c in (up / n)] if n > 1e-6 else None
    out = {
        "left": left,
        "right": [-c for c in left],
        "front": [-c for c in far],  # toward the viewer
        "back": far,
        # Viewer-relative "behind X" is farther from the camera, so here
        # behind == forward == -front.
        "behind": far,
        "forward": far,
    }
    if up is not None:
        out["top"] = up
        out["bottom"] = [-c for c in up]
    return out


def _find_camera(m, name: str) -> Optional[int]:
    """Camera id by exact name or ``ns/<name>`` suffix, else None."""
    try:
        import mujoco
        for i in range(int(m.ncam)):
            nm = mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_CAMERA, i) or ""
            if nm == name or nm.rsplit("/", 1)[-1] == name:
                return i
    except Exception:
        return None
    return None


def _model_data(fw, env):
    with suppress(Exception):
        phys = fw.physics_handle(env)
        m = getattr(phys.model, "ptr", phys.model)
        d = getattr(phys.data, "ptr", phys.data)
        if m is not None and d is not None:
            return m, d
    try:
        from robocommons.core.measured_prop import _raw_data, _raw_model
        return _raw_model(fw, env), _raw_data(fw, env)
    except Exception:
        return None, None


def _workspace_frame(env, *, model=None, data=None):
    """Return ``(frame, reason)`` from live base + selected workspace facts."""
    try:
        from robocommons.core.framework import active_framework, robocommons_stash
        fw = active_framework()
    except Exception:
        fw = None
        robocommons_stash = lambda *_: None
    m, d = model, data
    if m is None or d is None:
        m, d = _model_data(fw, env) if fw is not None else (None, None)
    if m is None or d is None:
        return None, "raw MuJoCo model/data are unavailable"

    rbid = None
    with suppress(Exception):
        fn = getattr(fw, "robot_base_body_id", None)
        rbid = fn(env) if callable(fn) else None
    if rbid is None:
        with suppress(Exception):
            from robocommons.core.scene_context import actuated_tree_root
            rbid = actuated_tree_root(m)
    base = None
    if rbid is not None:
        with suppress(Exception):
            base = np.asarray(d.xpos[int(rbid)], dtype=float)
            base_source = f"live robot base d.xpos[{int(rbid)}]"
    if base is None:
        pose = robocommons_stash(env, "_robocommons_base_pose")
        if pose is not None and len(pose) >= 3:
            base = np.asarray(pose[:3], dtype=float)
            base_source = "measured _robocommons_base_pose"
    if base is None:
        return None, "no live robot base or measured base pose"

    binding = getattr(env, "_workspace_binding", None) or {}
    body = str(binding.get("body") or "") if isinstance(binding, dict) else ""
    target = None
    target_source = ""
    if body:
        hit = None
        region = binding.get("region")
        if region is not None:
            try:
                bounds = np.asarray(region, dtype=float)
                if (bounds.shape != (2, 2) or not np.isfinite(bounds).all()
                        or np.any(bounds[:, 0] >= bounds[:, 1])):
                    raise ValueError("expected world-XY ((xmin,xmax),(ymin,ymax))")
                target = np.r_[bounds.mean(axis=1), 0.0]
                target_source = f"selected region on workspace body {body!r}"
            except (TypeError, ValueError):
                return None, "selected workspace region is invalid; do not use the fixture center"
        with suppress(Exception):
            from robocommons.core.robot_attach import _workspace_anchor_boxes
            hit = next((b for b in (_workspace_anchor_boxes(env) or [])
                        if str(b[0]) == body), None)
            if hit is not None and target is None:
                target = 0.5 * (np.asarray(hit[1], float)
                                + np.asarray(hit[2], float))
                target_source = f"selected workspace body {body!r} AABB center"
        if hit is None or target is None:
            return None, f"selected workspace body {body!r} is not observable"
    elif isinstance(binding, dict) and binding.get("word"):
        return None, (f"workspace {binding.get('word')!r} is not bound to an "
                      "exact body")
    if target is None:
        return None, "no exact selected workspace binding"

    frame = workspace_frame_from_points(base, target)
    if frame is None:
        return None, "robot base and workspace have coincident/invalid XY"
    frame["binding_body"] = body or None
    frame["provenance"] = f"{base_source} -> {target_source}"
    return frame, ""


def direction_frames(env) -> Dict[str, Any]:
    """The world, robot, workspace and viewer direction frames of the live scene.

    Each carries its provenance; a frame that cannot be observed is None. The
    robot frame falls back to ``env.RESET_ROBOT_QUAT`` when the framework
    reports no base body."""
    from robocommons.core.placement_ops._shared import _WORLD_DIRECTIONS

    world: Dict[str, Any] = {
        t: [float(c) for c in _WORLD_DIRECTIONS[t]]
        for t in ("left", "right", "front", "back")
    }
    world["provenance"] = (
        "fixed axis convention (placement_ops _WORLD_DIRECTIONS) — a REPORT, "
        "not a resolution path: no placement verb or verdict resolves a "
        "relative token through it (use `workspace`)")
    out: Dict[str, Any] = {
        "world": world, "robot": None, "workspace": None, "viewer": None}

    try:
        from robocommons.core.framework import active_framework
        fw = active_framework()
    except Exception:
        return out
    m, d = _model_data(fw, env)

    # robot frame: live base quat first; the reset constant only as fallback
    quat = prov = None
    try:
        fn = getattr(fw, "robot_base_body_id", None)
        rbid = fn(env) if callable(fn) else None
    except Exception:
        rbid = None
    if rbid is not None and d is not None:
        quat = np.asarray(d.xquat[int(rbid)], dtype=float)
        prov = f"live base quat d.xquat[{int(rbid)}]"
    else:
        rq = getattr(env, "RESET_ROBOT_QUAT", None)
        if rq is not None:
            quat = np.asarray(rq, dtype=float)
            prov = "RESET_ROBOT_QUAT constant (no live base body)"
    if (quat is not None and quat.shape == (4,)
            and bool(np.isfinite(quat).all())
            and float(np.linalg.norm(quat)) > 1e-6):
        rf = robot_frame_from_quat(quat)
        if rf is not None:
            rf["provenance"] = prov
            out["robot"] = rf

    out["workspace"], _ = _workspace_frame(env, model=m, data=d)
    out["viewer"] = rig_frame(env, model=m, data=d)
    return out


def rig_frame(env=None, *, model=None, data=None) -> Optional[Dict[str, Any]]:
    """The viewer frame of the rig camera, or None when no camera is observable.

    The camera is the one recorded at composition (``_robocommons_rig_view``),
    else the framework's ``rig_camera_name()``, else one named ``external``.
    Pass ``model``/``data`` when holding only raw handles (a MeasuredProp
    built without a context) and no env."""
    from robocommons.core.framework import robocommons_stash

    m, d = model, data
    if m is None or d is None:
        try:
            from robocommons.core.framework import active_framework
            _m, _d = _model_data(active_framework(), env)
        except Exception:
            _m = _d = None
        m = m if m is not None else _m
        d = d if d is not None else _d
    if m is None or d is None:
        return None
    try:
        stash_name = (robocommons_stash(env, "_robocommons_rig_view") or {}).get("camera")
    except Exception:
        stash_name = None
    # The stash exists only after authoring-time composition, so at rollout the
    # descriptor's rig camera is the source; without it relative tokens fail.
    try:
        from robocommons.core.framework import rig_camera_name
        fw_name = rig_camera_name()
    except Exception:
        fw_name = None
    resolved_cam = None
    with suppress(Exception):
        from robocommons.core.scene_assembly import _resolve_scene_camera
        resolved_cam = _resolve_scene_camera(m)
    for cam_name in [n for n in (stash_name, fw_name, "external", resolved_cam) if n]:
        cid = _find_camera(m, cam_name)
        if cid is not None:
            break
    else:
        return None
    vf = viewer_frame_from_xmat(np.asarray(d.cam_xmat[cid], dtype=float))
    if vf is None:
        return None
    vf["camera"] = cam_name
    _src = ("rig-stash" if cam_name == stash_name else
            "descriptor.rig_camera()" if cam_name == fw_name else "fallback")
    vf["provenance"] = (
        f"cam_xmat of {_src}"
        f" camera {cam_name!r}")
    return vf


def readable_face_direction(env, *, grounded=True, adjacent=False) -> list:
    """World unit vector of the direction the active rig reads faces from.

    Uses the framework camera geometry's ``readable_face_dir`` when it has
    one, else the rig camera's ``front`` (toward the viewer). Raises
    ``RuntimeError`` when neither is observable."""
    direction = None
    try:
        from robocommons.core.framework import active_framework
        geometry = active_framework().camera_geometry()
        measure = getattr(geometry, "readable_face_dir", None)
        if callable(measure):
            result = measure(env, grounded=grounded, adjacent=adjacent)
            direction = result.get("dir") if isinstance(result, dict) else result
    except Exception:
        direction = None
    if direction is None:
        viewer = rig_frame(env)
        direction = viewer.get("front") if viewer else None
    value = np.asarray(direction, dtype=float) if direction is not None else None
    if (value is None or value.shape != (3,) or not np.isfinite(value).all()
            or float(np.linalg.norm(value)) < 1e-6):
        raise RuntimeError("no readable direction is observable from the active rig")
    return [float(v) for v in value / np.linalg.norm(value)]


# Relative tokens resolve in the robot-base -> workspace frame, except
# top/bottom, which use the camera's image-up axis. World-axis tokens
# (+x/-x/+y/-y/+z/-z/up/down) never come here.
RELATIVE_TOKENS = frozenset({
    "left", "right", "front", "back", "behind", "forward", "top", "bottom"})

# Tokens place_beside accepts: top/bottom are a 3-D image-up axis with almost
# no horizontal part on a level rig, so it refuses them.
PLANAR_RELATIVE_TOKENS = RELATIVE_TOKENS - {"top", "bottom"}


def resolve_relative_direction(token, env=None, *, model=None, data=None):
    """Resolve a relative token in the robot's view toward the workspace.

    Returns ``(vector, provenance)``, or ``(None, reason)`` when the token is
    not relative or its frame cannot be observed. ``top``/``bottom`` use the
    camera's image-up axis; planar verbs refuse them. The other tokens never
    fall back to the camera, world axes or base yaw.
    """
    tok = str(token).strip().lower()
    if tok not in RELATIVE_TOKENS:
        return None, f"{tok!r} is not a relative direction token"
    if tok in {"top", "bottom"}:
        viewer = rig_frame(env, model=model, data=data)
        if not viewer:
            return None, "no rig camera observable for image-relative direction"
        vec = viewer.get(tok)
        if vec is None:
            return None, f"viewer frame is degenerate for {tok!r}"
        return [float(c) for c in vec], str(viewer.get("provenance"))

    frame, why = _workspace_frame(env, model=model, data=data)
    if not frame:
        return None, why
    vec = frame.get(tok)
    if vec is None:
        return None, f"workspace frame has no {tok!r} direction"
    return [float(c) for c in vec], str(frame.get("provenance"))


__all__ = [
    "direction_frames", "robot_frame_from_quat", "workspace_frame_from_points",
    "viewer_frame_from_xmat", "readable_face_direction",
    "resolve_relative_direction", "RELATIVE_TOKENS", "PLANAR_RELATIVE_TOKENS",
]
