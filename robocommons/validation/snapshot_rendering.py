"""Render a task's initial and goal states to PNG bytes; capture and restore states.

Used for the author loop's snapshots and for review evidence (``feedback.py``).

Renders in-process under the parent's MuJoCo GL context, retrying in the
framework's runtime when a module is missing. Render functions never raise;
they return ``(None, error)`` and the caller decides whether to skip or fail.
"""
from __future__ import annotations

from contextlib import suppress
import io
import os
import sys
import tempfile
from pathlib import Path
from typing import Optional, Tuple

SNAPSHOT_VIEWS = ("initial", "goal", "initial_overview", "goal_overview")
SNAPSHOT_VIEW_CONTRACT = (
    "initial/goal: selected framework rig (any fallback is noted). "
    "initial_overview/goal_overview: wider robot-base-relative diagnostic camera, "
    "fixed across both captured states; NOT a policy observation. Cross-check "
    "all views with privileged state; occlusion is not absence.")


# MjData integration state omits model-owned poses/materials and sampled joint
# detents. Restore these too; changed meshes/topology remain incompatible.
_RENDER_MODEL_FIELDS = (
    "body_pos", "body_quat", "geom_pos", "geom_quat", "geom_rgba",
    "mat_rgba", "site_rgba", "cam_pos", "cam_quat", "cam_fovy", "light_pos", "light_dir",
    "dof_frictionloss",
    # Articulated set_state moves a joint's spring rest (qpos_spring) with it,
    # so a goal capture differs from a fresh boot in this per-episode field.
    "qpos_spring",
)


def review_evidence_error(entry: dict, *, states: Optional[dict] = None) -> str:
    """Why ``entry``'s review evidence cannot be trusted, or '' if it checks out.

    Checks the evidence is bound to the entry's code and schema, both
    snapshots exist, every evidence file matches its recorded hash, and (when
    given) ``states`` equal the captured states. Shared by review and reuse."""
    import hashlib
    import json
    from robocommons.core.task_runtime import digest as candidate_digest

    try:
        evidence = entry.get("review_evidence") or {}
        if str(evidence.get("view") or "").startswith("Left panel:"):
            return "Legacy composite snapshot contract; revalidate for single-view evidence."
        schema = entry.get("schema") or {}
        # Accept execution's digest and the older spaced-JSON hash.
        schema_hashes = {candidate_digest(schema), hashlib.sha256(
            json.dumps(schema, sort_keys=True).encode()).hexdigest()}
        if (evidence.get("code_sha256") != candidate_digest(str(entry.get("code") or ""))
                or evidence.get("schema_sha256") not in schema_hashes):
            return "Review evidence is not bound to this code/schema; revalidate."
        snapshots = evidence.get("snapshots") or {}
        if not evidence.get("complete") or not all(
                snapshots.get(s) for s in ("initial", "goal")):
            return "Draft has no complete snapshot evidence; revalidate."
        required = [evidence["privileged_state"], *snapshots.values()]
        if evidence.get("capture_states"):
            required.append(evidence["capture_states"])
        # One file may appear under different aliases (macOS /var vs /private/var):
        # compare canonical paths, failing closed if aliases disagree.
        declared_hashes = evidence.get("files_sha256") or {}
        if not isinstance(declared_hashes, dict):
            return "Review evidence has an invalid provenance manifest."
        hashes = {}
        for name, digest in declared_hashes.items():
            canonical = str(Path(name).resolve())
            if canonical in hashes and hashes[canonical] != digest:
                return f"Conflicting review evidence provenance: {canonical}"
            hashes[canonical] = digest
        for name in required:
            path = Path(name).resolve()
            if hashes.get(str(path)) != hashlib.sha256(path.read_bytes()).hexdigest():
                return f"Review evidence changed or lacks provenance: {path}"
        if states is not None and (
                not evidence.get("capture_states") or json.loads(
                    Path(evidence["capture_states"]).read_text()) != states):
            return "Saved images describe different validated states; render current captures."
        return ""
    except (OSError, KeyError, TypeError, ValueError):
        return "Review evidence unavailable; verification is incomplete."


def _render_model_digest(model, state_fields=_RENDER_MODEL_FIELDS) -> str:
    import hashlib
    import numpy as np

    digest = hashlib.sha256(bytes(model.names))
    for name in sorted(dir(model)):
        if name.startswith("_") or name in state_fields:
            continue
        value = getattr(model, name)
        if isinstance(value, np.ndarray):
            digest.update(name.encode())
            digest.update(str((value.shape, value.dtype)).encode())
            digest.update(value.tobytes())
    return digest.hexdigest()


def capture_render_state(env) -> dict:
    """Capture ``env``'s MuJoCo state for :func:`restore_render_state`.

    Holds the integration state, per-episode model fields, physics options,
    the robot base pose and a model digest, all as JSON-ready lists.
    """
    import mujoco
    import numpy as np
    from robocommons.core.framework import active_framework, robocommons_stash
    from robocommons.core.measured_prop import _raw_model, _raw_data

    fw = active_framework()
    model, data = _raw_model(fw, env), _raw_data(fw, env)
    spec = mujoco.mjtState.mjSTATE_INTEGRATION
    state = np.empty(mujoco.mj_stateSize(model, spec))
    mujoco.mj_getState(model, data, state, spec)
    base_fn = getattr(fw, "robot_base_body_id", None)
    base = base_fn(env) if callable(base_fn) else None
    return {"model_sha256": _render_model_digest(model),
            "interaction_targets": list(robocommons_stash(env, "_robocommons_interaction_targets") or ()),
            "robot_base_pose": (list(data.xpos[base]) + list(data.xquat[base])
                                if base is not None else None),
            "model_state": {name: getattr(model, name).tolist()
                            for name in _RENDER_MODEL_FIELDS},
            "physics_options": {
                name: value.tolist() if isinstance(value, np.ndarray) else value
                for name in dir(model.opt)
                if isinstance(value := getattr(model.opt, name), (int, float, np.ndarray))},
            "integration_state": state.tolist()}


def restore_render_state(env, capture: dict) -> None:
    """Restore a ``capture_render_state`` capture onto ``env``.

    Raises ValueError if the model or state shape differs; never stages or
    settles a substitute."""
    import mujoco
    import numpy as np
    from robocommons.core.framework import active_framework
    from robocommons.core.measured_prop import _raw_model, _raw_data

    fw = active_framework()
    model, data = _raw_model(fw, env), _raw_data(fw, env)
    # Captures without site_rgba (or qpos_spring) hashed it into the model
    # digest instead.
    fields = tuple(name for name in _RENDER_MODEL_FIELDS
                   if name not in ("site_rgba", "qpos_spring")
                   or name in capture["model_state"])
    if _render_model_digest(model, fields) != capture["model_sha256"]:
        raise ValueError("render model differs from validated model/assets")
    spec = mujoco.mjtState.mjSTATE_INTEGRATION
    state = np.asarray(capture["integration_state"], dtype=float)
    if state.shape != (mujoco.mj_stateSize(model, spec),):
        raise ValueError("render integration state has incompatible shape")
    for name in fields:
        target = getattr(model, name)
        value = np.asarray(capture["model_state"][name], dtype=float).reshape(target.shape)
        target[:] = value
    # Restore gravity/timestep/solver options when the capture has them.
    for name, value in capture.get("physics_options", {}).items():
        target = getattr(model.opt, name)
        if isinstance(target, np.ndarray):
            target[:] = np.asarray(value, dtype=target.dtype).reshape(target.shape)
        else:
            setattr(model.opt, name, value)
    mujoco.mj_setState(model, data, state, spec)
    warmstart = data.qacc_warmstart.copy()
    try:
        mujoco.mj_forward(model, data)
    finally:
        data.qacc_warmstart[:] = warmstart


def render_state_to_png_bytes(
    code: str,
    task_name: str,
    *,
    phase: str = "initial",
    call_goal_hook: bool = False,
    resolution: Tuple[int, int] = (1200, 1200),
    workspace: Optional[object] = None,
    keyframe: Optional[object] = None,
    seed: int = 0,
) -> Tuple[Optional[bytes], Optional[str]]:
    """Render a task state to PNG bytes; see ``_render_state_in_process`` for the args.

    On ModuleNotFoundError (deps that exist only in the framework's env) it
    retries in the framework's runtime python. That retry drops ``keyframe``
    and non-tuple ``workspace``, which don't cross the JSON boundary.
    Returns ``(png, None)`` or ``(None, error)``.
    """
    png, err = _render_state_in_process(
        code, task_name, phase=phase, call_goal_hook=call_goal_hook,
        resolution=resolution, workspace=workspace, keyframe=keyframe,
        seed=seed,
    )
    if png is not None or not err or "ModuleNotFoundError" not in err:
        return png, err
    try:
        import base64
        from robocommons.core.sandbox import run_in_framework_runtime
        out = run_in_framework_runtime(
            "import base64, json, sys\n"
            "from robocommons.validation.snapshot_rendering import (\n"
            "    _render_state_in_process)\n"
            "_kw = json.load(sys.stdin)\n"
            "_png, _err = _render_state_in_process(\n"
            "    _kw['code'], _kw['task_name'], phase=_kw['phase'],\n"
            "    call_goal_hook=_kw['call_goal_hook'],\n"
            "    resolution=tuple(_kw['resolution']),\n"
            "    workspace=(tuple(map(tuple, _kw['workspace']))\n"
            "               if _kw.get('workspace') else None),\n"
            "    seed=_kw['seed'])\n"
            "print(json.dumps({'png_b64': (base64.b64encode(_png)\n"
            "                              .decode('ascii') if _png\n"
            "                              else None), 'err': _err}))\n",
            {
                "code": code, "task_name": task_name, "phase": phase,
                "call_goal_hook": bool(call_goal_hook),
                "resolution": list(resolution),
                "workspace": ([list(r) for r in workspace]
                              if isinstance(workspace, (tuple, list))
                              else None),
                "seed": int(seed),
            },
            timeout_s=600,
        )
        if out.get("png_b64"):
            return base64.b64decode(out["png_b64"]), None
        return None, (out.get("err")
                      or f"framework-runtime render failed after: {err}")
    except Exception as exc:
        return None, (f"{err}; framework-runtime fallback failed: "
                      f"{type(exc).__name__}: {exc}")


def _render_state_in_process(
    code: str,
    task_name: str,
    *,
    phase: str = "initial",
    call_goal_hook: bool = False,
    resolution: Tuple[int, int] = (1200, 1200),
    workspace: Optional[object] = None,
    keyframe: Optional[object] = None,
    seed: int = 0,
) -> Tuple[Optional[bytes], Optional[str]]:
    """Render an authored task's state to PNG bytes.

    Args:
        code: Python source of the task class.
        task_name: class name to instantiate.
        phase: ``"initial"`` (post-reset) or ``"goal"``.
        call_goal_hook: with ``phase="goal"``, run the goal hook before rendering.
        resolution: (W, H) camera resolution.
        workspace: manifest workspace (``WorkspaceSpec`` or
            ``((xlo,xhi),(ylo,yhi))``) passed to ``instantiate_env``; None = unbounded.
        keyframe: integration-state vector of the live settled scene. When the
            framework restores it, the goal hook and settle are skipped; if the
            restore fails, the cold path runs instead.
        seed: reset seed for the cold path.

    Returns:
        ``(png_bytes, None)`` or ``(None, error)``; never raises.
    """
    try:
        # Rendering needs a GL backend; undo an inherited MUJOCO_GL=disable/disabled.
        if os.environ.get("MUJOCO_GL", "").strip().lower() in ("disable", "disabled"):
            os.environ.pop("MUJOCO_GL", None)

        # Make the repository root importable.
        from robocommons.core.env import genv
        roboeval_root = genv("REPO_ROOT")
        if roboeval_root and roboeval_root not in sys.path:
            sys.path.insert(0, roboeval_root)

        # Imported lazily; the framework stack is heavy.
        import importlib.util
        import imageio.v2 as imageio
        from robocommons.core.framework import instantiate_env_seeded

        # Load the task code from a temp file as its own module.
        with tempfile.TemporaryDirectory(prefix="snap_render_") as tmp:
            tmp_path = Path(tmp) / f"{task_name}_render.py"
            from robocommons.core.task_runtime import write_task_source
            write_task_source(tmp_path, code)
            spec = importlib.util.spec_from_file_location(
                f"_snap_render_{task_name}", tmp_path,
            )
            module = importlib.util.module_from_spec(spec)
            sys.modules[spec.name] = module
            try:
                spec.loader.exec_module(module)
            except Exception as exc:
                # Re-importing re-registers a config companion (molmo
                # @register_config) defined after the task class, which the
                # registry rejects; the render only needs the class.
                if getattr(module, task_name, None) is None:
                    return None, f"import failed: {type(exc).__name__}: {exc}"

            cls = getattr(module, task_name, None)
            if cls is None:
                return None, f"class {task_name!r} not found in module"

            # Build through the descriptor so workspace bounds and seed match validation.
            try:
                env = instantiate_env_seeded(
                    cls, resolution=resolution, workspace=workspace, seed=seed,
                )
            except Exception as exc:
                return None, f"instantiate/reset failed: {type(exc).__name__}: {exc}"

            # Derive the robot base before any goal hook moves props, so both
            # snapshots share one robot pose. A keyframe, when restorable,
            # replaces the cold goal hook and settle, which can drift.
            _base_pose = None
            try:
                from robocommons.core.scene_assembly import (
                    robot_base_pose_from_props,
                )
                _base_pose = robot_base_pose_from_props(env)
            except Exception:
                _base_pose = None

            _restored = False
            if keyframe is not None:
                try:
                    # Framework-routed restore (optional member).
                    from robocommons.core.framework import active_framework
                    _res = getattr(active_framework(), "restore_integration_state", None)
                    if callable(_res):
                        _res(env, keyframe)
                        _restored = True
                except Exception:
                    _restored = False  # incompatible / no physics → cold fallback

            if not _restored:
                # No keyframe, or it did not restore: run the goal hook (goal
                # phase only) and settle.
                if phase == "goal" and call_goal_hook:
                    _stage_goal_hooks(env)
                _settle_with_articulation(env)

            return _capture_frame(env, resolution, _base_pose)

    except Exception as exc:
        return None, f"render path crashed: {type(exc).__name__}: {exc}"


def _stage_goal_hooks(env) -> bool:
    """Run the goal hook with each prop's episode-start pose preserved.

    The validation probe and rendering both stage the goal through this.
    """
    from robocommons.core.scene_context import prop_candidates
    from robocommons.core.placement_ops._shared import preserve_episode_t0

    with preserve_episode_t0(prop for _, prop in prop_candidates(env)):
        return _call_goal_hook(env)


def _call_goal_hook(env) -> bool:
    """Run the goal hook: reset(stage='goal'), ``_set_goal_state`` or ``_place_goal_layout``.

    Returns False when there is none. Hook errors propagate, so no goal image
    is captured from the unchanged initial state.
    """
    import inspect
    _attempted = False
    # The descriptor may rename the reset entrypoint.
    try:
        from robocommons.core.framework import lifecycle_entrypoints
        _rname = lifecycle_entrypoints().get("reset_entrypoint") or "_on_reset"
    except Exception:
        _rname = "_on_reset"
    reset = getattr(env, _rname, None)
    if callable(reset):
        try:
            sig = inspect.signature(reset)
        except Exception:
            sig = None
        if sig is not None and "stage" in sig.parameters:
            _attempted = True
            reset(stage="goal")
            return True
    if not _attempted:
        legacy = getattr(env, "_set_goal_state", None)
        if callable(legacy):
            legacy()
            return True
        layout = getattr(env, "_place_goal_layout", None)
        if callable(layout):
            layout()
            return True
    return False


def _settle_with_articulation(env) -> None:
    """Settle briefly, then re-apply commanded joint states.

    A sprung lid or door then renders as commanded. Never raises."""
    _artic_state = {}
    try:
        from robocommons.core.framework import active_framework
        _artic_state = active_framework().camera_geometry() \
            .capture_actuated_joint_state(env)
    except Exception:
        _artic_state = {}
    try:
        from robocommons.core.framework import active_framework
        active_framework().settle(env, max_steps=60, strict=False)
    except Exception:
        with suppress(Exception):
            env.settle_environment(max_steps=60)
    if _artic_state:
        with suppress(Exception):
            from robocommons.core.framework import active_framework
            active_framework().camera_geometry() \
                .restore_actuated_joint_state(env, _artic_state)


def _capture_frame(env, resolution, _base_pose):
    """``(png_bytes, note)`` of the live env, or ``(None, error)``.

    Tries the framework rig, then the observation, ``env.render()``, then the
    raw auto-frame. ``note`` reports a rig fallback or an off-axis rig camera."""
    import numpy as np
    import imageio.v2 as imageio

    # The descriptor owns the policy-facing camera contract, so use its
    # selected rig before generic observation/free-camera fallbacks.
    rgb = None
    _rig_reason = None
    try:
        from robocommons.core.framework import active_framework
        _fw = active_framework()
        _rig = getattr(_fw, "render_rig_rgb", None)
        if callable(_rig):
            with suppress(Exception):
                _fw._rig_fallback_reason = None
            try:
                rgb = _rig(env, size=resolution, base_pose=_base_pose)
            except TypeError:
                rgb = _rig(env, size=resolution)
            if rgb is None:
                _rig_reason = (getattr(_fw, "_rig_fallback_reason", None)
                               or "rig returned None")
    except Exception:
        rgb = None
    if rgb is None:
        get_obs = getattr(env, "get_observation", None)
        if callable(get_obs):
            try:
                obs = get_obs()
                if isinstance(obs, dict):
                    rgb = obs.get("rgb_external")
            except Exception:
                rgb = None
    if rgb is None:
        try:
            rgb = env.render()
        except Exception:
            rgb = None
    if rgb is None:
        # Composed-scene tasks have neither get_observation nor render.
        try:
            from robocommons.core.scene_assembly import render_raw_env_rgb
            rgb = render_raw_env_rgb(env, size=resolution)
        except Exception:
            rgb = None
    if rgb is None:
        return None, "env produced no RGB frame"

    # Normalize to (H, W, 3).
    arr = np.asarray(rgb)
    if arr.ndim == 3 and arr.shape[0] == 3:
        arr = arr.transpose(1, 2, 0)
    if arr.dtype != np.uint8:
        if arr.max() <= 1.0:
            arr = (arr * 255).clip(0, 255).astype(np.uint8)
        else:
            arr = arr.clip(0, 255).astype(np.uint8)

    buf = io.BytesIO()
    imageio.imwrite(buf, arr, format="PNG")
    # A successful render may still carry a note for the run artifacts.
    _note = (f"rig camera fell back to auto-frame: {_rig_reason}"
             if _rig_reason else None)
    if _note is None:
        from robocommons.core.framework import robocommons_stash
        _rv = robocommons_stash(env, "_robocommons_rig_view")
        if isinstance(_rv, dict) and _rv.get(
                "workspace_in_view") is False:
            _note = (f"rig camera {_rv.get('camera')!r}: workspace target is "
                     f"{_rv.get('off_axis_deg')}° off-axis. Check target binding, "
                     "stance and permitted observations against privileged state; "
                     "this alone does not establish an invalid stance. "
                     "Preserve the calibrated camera transform.")
    return buf.getvalue(), _note


def render_initial_and_goal_png_bytes(
    code: str,
    task_name: str,
    *,
    resolution: Tuple[int, int] = (1200, 1200),
    workspace: Optional[object] = None,
    seed: int = 0,
    states: Optional[dict] = None,
) -> dict:
    """Render initial and goal snapshots from one env build.

    Captures initial, runs the goal hooks and settles, then captures goal, so
    the robot base is the same in both. With ``states`` (from
    ``capture_render_state``) each captured state is restored instead.
    Returns ``{"initial", "goal", "initial_overview", "goal_overview"}``, each
    ``(png|None, note|error)``; the overviews share one fixed diagnostic
    camera. Never raises; retries in the framework runtime like
    ``render_state_to_png_bytes``.
    """
    out = _render_both_in_process(
        code, task_name, resolution=resolution, workspace=workspace, seed=seed,
        states=states,
    )
    _err = (out.get("initial") or (None, ""))[1] or ""
    if (out.get("initial") or (None, None))[0] is not None \
            or "ModuleNotFoundError" not in _err:
        return out
    try:
        from robocommons.core.sandbox import run_in_framework_runtime
        res = run_in_framework_runtime(
            "import base64, json, sys\n"
            "from robocommons.validation.snapshot_rendering import (\n"
            "    _render_both_in_process)\n"
            "_kw = json.load(sys.stdin)\n"
            "_out = _render_both_in_process(\n"
            "    _kw['code'], _kw['task_name'],\n"
            "    resolution=tuple(_kw['resolution']),\n"
            "    workspace=(tuple(map(tuple, _kw['workspace']))\n"
            "               if _kw.get('workspace') else None),\n"
            "    seed=_kw['seed'], states=_kw.get('states'))\n"
            "print(json.dumps({k: [\n"
            "    (base64.b64encode(v[0]).decode('ascii') if v[0] else None),\n"
            "    v[1]] for k, v in _out.items()}))\n",
            {
                "code": code, "task_name": task_name,
                "resolution": list(resolution),
                "workspace": ([list(r) for r in workspace]
                              if isinstance(workspace, (tuple, list))
                              else None),
                "seed": int(seed),
                "states": states,
            },
            timeout_s=600,
        )
        import base64
        return {
            k: ((base64.b64decode(v[0]) if v and v[0] else None),
                (v[1] if v else "framework-runtime render returned nothing"))
            for k, v in res.items()
        } or out
    except Exception as exc:
        return {k: (v[0], v[1] or f"framework-runtime fallback failed: "
                                  f"{type(exc).__name__}: {exc}")
                for k, v in out.items()}


def _overview_camera(env, base_pose):
    """Free-camera kwargs framing the task bounds and robot base, not the whole house.

    Prefers a wide base-relative view, then a closer task view if walls block
    it; raises ValueError when no sight line is clear. Changes no rig or geometry.
    """
    import numpy as np
    from robocommons.core.scene_assembly import scene_prop_aabb

    if base_pose is None:
        raise ValueError("No measured robot base for diagnostic overview")
    base = np.asarray(base_pose[:3], dtype=float)
    bounds = scene_prop_aabb(env, movable_only=True)
    if bounds is None:  # Fixture-only tasks still need a diagnostic view.
        bounds = scene_prop_aabb(env)
    if bounds is None:
        raise ValueError("No measured task bounds for diagnostic overview")
    lo, hi = (np.asarray(v, dtype=float) for v in bounds)
    target = (lo + hi) / 2
    direction = target[:2] - base[:2]
    if np.linalg.norm(direction) < 1e-6:
        raise ValueError("Robot base and task center have no horizontal direction")
    lo, hi = np.minimum(lo, base), np.maximum(hi, base)
    # A camera's link0 can be on a tall mount. Include the actual kinematic
    # root below it, not an assumed world-z=0 floor or a freshly sampled pose.
    from robocommons.core.framework import active_framework
    from robocommons.core.measured_prop import _raw_model, _raw_data
    from robocommons.core.scene_context import planar_base
    fw = active_framework()
    base_fn = getattr(fw, "robot_base_body_id", None)
    root = base_fn(env) if callable(base_fn) else None
    if root is not None:
        model, data = _raw_model(fw, env), _raw_data(fw, env)
        while model.body_parentid[root] > 0:
            root = int(model.body_parentid[root])
        # A mobile robot's static root is parked off-scene; use the body that moves.
        root = planar_base(model, root)
        lo, hi = np.minimum(lo, data.xpos[root]), np.maximum(hi, data.xpos[root])
    camera = dict(lookat=((lo + hi) / 2).tolist(),
                  distance=max(1.0, 1.5 * float(np.linalg.norm(hi - lo))),
                  azimuth=float(np.degrees(np.arctan2(*direction[::-1]))) + 25,
                  elevation=-15.0)
    if root is None:
        return camera
    from robocommons.core.scene_assembly import free_camera_line_of_sight
    # Reuse the raw renderer's ray ruler, restricted to the base-facing sector.
    # A clear center ray is not a guarantee that every part is visible.
    for scale in (1.0, .85, .7, .55):
        for offset in (0, -25, 25, -50):
            candidate = dict(camera, distance=camera["distance"] * scale,
                             azimuth=camera["azimuth"] + offset)
            if free_camera_line_of_sight(model, data, **candidate):
                return candidate
    # A room wall may prevent a wide robot-plus-task view. Try a closer
    # diagnostic centered on the same task bounds; never alter the policy rig.
    extent = float(np.linalg.norm(np.asarray(bounds[1]) - np.asarray(bounds[0])))
    for elevation in (-35., -60.):
        for offset in (0, -45, 45, -90, 90, 180):
            candidate = dict(lookat=target.tolist(), distance=max(.35, 1.8 * extent),
                             azimuth=camera["azimuth"] + offset, elevation=elevation)
            if free_camera_line_of_sight(model, data, **candidate):
                return candidate
    raise ValueError("No clear diagnostic sight line; use privileged state")


def _capture_overview(env, resolution, camera):
    import json
    import imageio.v2 as imageio
    from robocommons.core.framework import active_framework
    from robocommons.core.measured_prop import _raw_model, _raw_data
    from robocommons.core.scene_assembly import _render_raw_rgb

    try:
        if not isinstance(camera, dict):
            raise ValueError(camera)
        fw = active_framework()
        model, data = _raw_model(fw, env), _raw_data(fw, env)
        # Preserve 4:3 even when the framebuffer is smaller than the request.
        width = min(resolution[0], model.vis.global_.offwidth,
                    int(model.vis.global_.offheight * 4 / 3))
        rgb = _render_raw_rgb(model, data, size=(int(width), int(width * 3 / 4)),
                              **camera)
        buf = io.BytesIO()
        imageio.imwrite(buf, rgb, format="PNG")
        return buf.getvalue(), "Diagnostic only; fixed diagnostic camera: " + json.dumps(camera)
    except Exception as exc:
        return None, f"Diagnostic overview unavailable: {type(exc).__name__}: {exc}"


def _render_both_in_process(
    code: str,
    task_name: str,
    *,
    resolution: Tuple[int, int] = (1200, 1200),
    workspace: Optional[object] = None,
    seed: int = 0,
    states: Optional[dict] = None,
) -> dict:
    """One import + one instantiate for both frames. Never raises."""
    try:
        if os.environ.get("MUJOCO_GL", "").strip().lower() in ("disable", "disabled"):
            os.environ.pop("MUJOCO_GL", None)
        from robocommons.core.env import genv
        roboeval_root = genv("REPO_ROOT")
        if roboeval_root and roboeval_root not in sys.path:
            sys.path.insert(0, roboeval_root)
        import importlib.util
        from robocommons.core.framework import instantiate_env_seeded

        with tempfile.TemporaryDirectory(prefix="snap_render_") as tmp:
            tmp_path = Path(tmp) / f"{task_name}_render.py"
            from robocommons.core.task_runtime import write_task_source
            write_task_source(tmp_path, code)
            spec = importlib.util.spec_from_file_location(
                f"_snap_render_{task_name}", tmp_path,
            )
            module = importlib.util.module_from_spec(spec)
            sys.modules[spec.name] = module
            try:
                spec.loader.exec_module(module)
            except Exception as exc:
                # Config-registry companion re-registration is boot glue the
                # render doesn't need (see _render_state_in_process).
                if getattr(module, task_name, None) is None:
                    err = f"import failed: {type(exc).__name__}: {exc}"
                    return {"initial": (None, err), "goal": (None, err)}
            cls = getattr(module, task_name, None)
            if cls is None:
                err = f"class {task_name!r} not found in module"
                return {"initial": (None, err), "goal": (None, err)}
            if states is not None and "interaction_targets" in states["initial"]:
                targets = states["initial"]["interaction_targets"]
                if targets != states["goal"].get("interaction_targets"):
                    raise ValueError("initial/goal construction targets differ")
                # Validation supplies these before native construction. Omitting
                # them can change stance, welds and derived model constants.
                cls._ROBOCOMMONS_INTERACTION_TARGETS = tuple(targets)
            try:
                env = instantiate_env_seeded(
                    cls, resolution=resolution, workspace=workspace, seed=seed,
                )
            except Exception as exc:
                err = f"instantiate/reset failed: {type(exc).__name__}: {exc}"
                return {"initial": (None, err), "goal": (None, err)}
            # One robot pose for both frames, from the initial state.
            _base_pose = None
            try:
                from robocommons.core.scene_assembly import (
                    robot_base_pose_from_props,
                )
                _base_pose = robot_base_pose_from_props(env)
            except Exception:
                _base_pose = None
            out = {}
            if states is not None:
                restore_render_state(env, states["initial"])
                _base_pose = states["initial"].get("robot_base_pose") or _base_pose
            else:
                _settle_with_articulation(env)
            try:
                overview = _overview_camera(env, _base_pose)
            except Exception as exc:
                overview = str(exc)
            if states is not None:
                for phase in ("initial", "goal"):
                    if phase == "goal":
                        restore_render_state(env, states[phase])
                    out[phase] = _capture_frame(env, resolution, _base_pose)
                    out[phase + "_overview"] = _capture_overview(env, resolution, overview)
                return out
            out["initial"] = _capture_frame(env, resolution, _base_pose)
            out["initial_overview"] = _capture_overview(env, resolution, overview)
            _stage_goal_hooks(env)
            _settle_with_articulation(env)
            out["goal"] = _capture_frame(env, resolution, _base_pose)
            out["goal_overview"] = _capture_overview(env, resolution, overview)
            return out
    except Exception as exc:
        err = f"render path crashed: {type(exc).__name__}: {exc}"
        return {"initial": (None, err), "goal": (None, err)}


__all__ = ["render_state_to_png_bytes", "render_initial_and_goal_png_bytes"]
