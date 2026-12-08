"""Robot placement: add the framework's robot to a live scene and choose its base pose.

The robot half of scene assembly. :func:`attach_robot_into_env` compiles the
framework's own robot into the scene at candidate stand spots around the
workspace fixture, rejects spots where the robot would collide with the scene
or its line of action to the workspace is blocked, and ranks the rest by reach
shortfall and whether the rig camera sees the workspace. When the workspace
word matches several fixtures it walks each and keeps the fixture whose best
base has the smallest shortfall.

scene_assembly re-exports many names here at its end, so every import of
scene_assembly in this module is inside a function. At top level this module
imports only ``robocommons.core.env``, which does not import scene_assembly.

Sections, in order:

- Attaching the robot: ``attach_robot_into_env``; ``_finalize_robot``, which
  installs the robot-bearing model and data on the env; the init-qpos hold;
  and ``robot_export_state``, which reports the committed base for export.
- Candidate stand spots: ``robot_base_pose_from_props`` gives the default
  stand spot; the others measure the workspace fixtures and list stand spots
  around them.
- Scoring a stance: reach to props, parts, goal fixtures and open-pose
  handles; overlap with articulated travel volumes; the line of action to
  the workspace; robot-scene penetration; and the seeded pick of an
  alternate ranked stance.
- Rebuilding the model with the robot in it: the parsed-spec cache, mesh
  directories, carrying joint state over, and moving a body.
- The robot's native base frame: finding the mounted base body and its world
  pose.
- The rig camera: ``render_robot_rig_rgb``, ``rig_visibility``, and the audit
  stored on ``env._robocommons_rig_view``.
"""
from __future__ import annotations

from robocommons.core.env import genv

from contextlib import suppress
import os as _os
import sys
from typing import Tuple


# ── Attaching the robot ──────────────────────────────────────────────────────


def attach_robot_into_env(env, descriptor, *, base_pose=None) -> bool:
    """Add the framework's robot to the live scene at a measured base pose.

    Probes, geometric audits, the MCP robot tools and renders then all see the
    robot. Descriptor hooks: ``attach_robot(spec, base_pos, base_quat)`` adds
    the robot and its rig camera to an ``MjSpec`` and returns the base size
    (``mount_top`` and ``robot_config`` are passed when it accepts them);
    ``robot_base_body_id(env)`` finds a robot already in the scene; optional
    ``robot_init_qpos()`` gives arm and gripper joint targets, written to qpos
    and ctrl so position actuators hold them through settles. The env's model,
    data and object_manager are replaced in place; joint state carries over by
    name.

    Without ``base_pose`` it walks candidate stand spots and keeps the best,
    and when the workspace word matches several fixtures it may rebind
    ``env._workspace_binding["body"]`` to the one the robot reaches best. With
    ``base_pose`` it tries only that pose. Returns True when the robot is
    in the scene (attached now or already), False otherwise; the reason is
    printed to stderr and stored in ``env._robocommons_stance_evidence``."""
    from robocommons.core.scene_assembly import extract_scene_xml
    import sys as _sys

    def reject(reason):
        env._robocommons_stance_evidence = {
            "base_pose": list(candidate_pose) if candidate_pose is not None else None,
            "status": "rejected", "reason": reason, "configuration": dict(configuration)}

    candidate_pose = base_pose
    native_config = getattr(env, "_robocommons_robot_config", None)
    configuration = {"requested": native_config, "frame": "robot_base", "units": "m",
                     "source": "explicit_native_config" if native_config is not None else "workspace_derived",
                     "adapter_supported_limits": getattr(descriptor, "robot_config_limits", None)}
    attach = getattr(descriptor, "attach_robot", None)
    _planar_existing = False
    try:
        rid_fn = getattr(descriptor, "robot_base_body_id", None)
        existing = rid_fn(env) if callable(rid_fn) else None
        if existing is not None:
            _planar_existing = _is_planar_mobile_base(env.mj_model, int(existing))
        if existing is None and not callable(attach):
            reject("Framework descriptor does not provide attach_robot")
            return False
        if native_config is not None:
            validate = getattr(descriptor, "validate_robot_config", None)
            if not callable(validate):
                raise ValueError("Framework does not support native robot_config")
            native_config = validate(native_config)
            if existing is not None:
                import numpy as np
                _, _, size = _native_robot_mount(env.mj_model, env.current_data, int(existing))
                if (base_pose is not None or size is _UNKNOWN_MOUNT or size is None
                        or not np.allclose(size, native_config["base_size"], atol=1e-6, rtol=0)):
                    raise ValueError("Explicit robot_config cannot replace a different already attached native robot")
        if existing is not None and not _planar_existing:
            if base_pose is not None and not callable(attach):
                reject("Framework descriptor does not provide attach_robot")
                return False
            if base_pose is None:
                model, data = env.mj_model, env.current_data
                new_model = getattr(env, "_robocommons_finalized_robot_model", None) is not model
                if new_model or getattr(env, "_robocommons_finalized_robot_data", None) is not data:
                    import mujoco
                    mujoco.mj_forward(model, data)
                    _, pose, size = _native_robot_mount(model, data, int(existing))
                    if new_model and getattr(env, "_robocommons_raw_scene", False):
                        _hold_robot_init_qpos(descriptor, None, model, data, robot_body_id=int(existing))
                    _finalize_robot(env, descriptor, None, model, data, pose, size)
                return True  # already in-scene: never attach twice.
                # A base_pose means a retry at another stance, which must not hit this guard.
        elif _planar_existing and base_pose is None:
            model, data = env.mj_model, env.current_data
            if (getattr(env, "_robocommons_finalized_robot_model", None) is model
                    and getattr(env, "_robocommons_finalized_robot_data", None) is data):
                return True
            if (not getattr(env, "_workspace_binding", None)
                    and not _required_interaction_points(env, model, data)):
                import mujoco
                mujoco.mj_forward(model, data)
                _, pose, size = _native_robot_mount(model, data, int(existing))
                if getattr(env, "_robocommons_raw_scene", False):
                    _hold_robot_init_qpos(descriptor, None, model, data, robot_body_id=int(existing))
                _finalize_robot(env, descriptor, None, model, data, pose, size)
                return True
    except Exception as exc:
        reject(f"Existing robot finalization failed: {type(exc).__name__}: {exc}")
        print(f"[attach_robot] existing robot finalization failed: {exc}", file=_sys.stderr)
        return False  # Never attach a second robot after a failed native read.
    if not callable(attach) and not _planar_existing:
        reject("Framework descriptor does not provide attach_robot")
        return False
    import mujoco
    from mujoco import MjSpec

    mm = getattr(env, "mj_model")  # original model, swapped only after the walk,
    md = getattr(env, "current_data")  # so every pass reads the same base scene

    # Walk cost counters, printed once to stderr at walk end.
    # A greppable stderr line, not cross-process telemetry.
    _walk_stats = {"cands": 0, "compiles": 0, "point_ik": 0}

    def _walk_for_surface():
        nonlocal candidate_pose
        # Candidates are judged by the attached robot's volume, which a floor
        # ray cannot see. ≤9 spec compiles at ~1 s each, once per boot.
        _wv_pts = []  # anchor free-rect points the stance should reach and see
        _required_points = _required_interaction_points(env, mm, md)
        if base_pose is not None:
            cands = [list(base_pose)]
        else:
            cands = []
            if _planar_existing:
                with suppress(Exception):
                    _, _boot_pose, _ = _native_robot_mount(mm, md, int(existing))
                    cands.append(list(_boot_pose))
            for _part_body, _part_xyz, _part_scope in _required_points:
                import numpy
                _pmin = numpy.asarray(_part_xyz, float) - 0.05
                _pmax = numpy.asarray(_part_xyz, float) + 0.05
                for _s in _stand_spot_candidates(
                        env, _pmin, _pmax, 0.55, measured=True):
                    cands.append(_pose_facing(
                        float(_part_xyz[0]), float(_part_xyz[1]), _s))
            _default = robot_base_pose_from_props(env)
            if not any(abs(_default[0] - c[0]) < 0.05
                       and abs(_default[1] - c[1]) < 0.05 for c in cands):
                cands.append(_default)
            with suppress(Exception):
                _boxes = _workspace_anchor_boxes(env)
                if _boxes:
                    _anch = min(
                        _boxes, key=lambda b: float(
                            (b[2][0] - b[1][0]) * (b[2][1] - b[1][1])))
                    _, _amn, _amx = _anch
                    import numpy
                    _amn = numpy.array(_amn, dtype=float)
                    _amn[2] = float(_amx[2])
                    _cx = float((_amn[0] + _amx[0]) / 2)
                    _cy = float((_amn[1] + _amx[1]) / 2)
                    # _stand_spot_candidates owns the candidate order.
                    for _s in _stand_spot_candidates(env, _amn, _amx,
                                                     0.55, measured=True):
                        _p = _pose_facing(_cx, _cy, _s)
                        if not any(abs(_p[0] - c[0]) < 0.05
                                   and abs(_p[1] - c[1]) < 0.05
                                   for c in cands):
                            cands.append(_p)
                    # Also ring each task prop: ranking only picks among proposals,
                    # and a corner prop can be far from every anchor spot.
                    with suppress(Exception):
                        import mujoco as mj
                        _als4 = dict(getattr(
                            getattr(env, "object_manager", None),
                            "_aliases", None) or {})
                        _fixn4 = {n4 for n4, _, _ in _boxes}
                        _m = getattr(env, "mj_model")
                        _d = getattr(env, "current_data")
                        for _bn4 in sorted(set(_als4.values()) - _fixn4):
                            _bi4 = mj.mj_name2id(
                                _m, mj.mjtObj.mjOBJ_BODY, str(_bn4))
                            if _bi4 < 0:
                                continue
                            _px, _py, _pz = (float(v)
                                             for v in _d.xpos[_bi4])
                            _pmn = numpy.array([_px - 0.05, _py - 0.05, _pz])
                            _pmx = numpy.array([_px + 0.05, _py + 0.05, _pz])
                            for _s in _stand_spot_candidates(
                                    env, _pmn, _pmx, 0.55):
                                _p = _pose_facing(_px, _py, _s)
                                if not any(abs(_p[0] - c[0]) < 0.05
                                           and abs(_p[1] - c[1]) < 0.05
                                           for c in cands):
                                    cands.append(_p)
                    # Also ring the anchor's free rects (where props get seated)
                    # and keep a grid of their points for the reach-and-see score.
                    # 2 largest rects, 7 cm grid; each candidate costs a trial compile.
                    with suppress(Exception):
                        import mujoco as mj

                        from robocommons.core.measured_prop import \
                            MeasuredProp
                        from robocommons.core.scene_context import \
                            SceneContext
                        _m5 = getattr(env, "mj_model")
                        _d5 = getattr(env, "current_data")
                        # Clamp rects to the manifest workspace box (None = no
                        # box), the region the layout seats donors in.
                        ctx = SceneContext(_m5, _d5,
                                     workspace=getattr(env, "_robocommons_workspace",
                                                       None))
                        ab = mj.mj_name2id(
                            _m5, mj.mjtObj.mjOBJ_BODY, str(_anch[0]))
                        if ab >= 0:
                            sp = MeasuredProp(_m5, _d5, ab, env=ctx)
                            _z = float(_amx[2])
                            rects = [
                                r5 for r5 in
                                ctx._resolve_placement_regions(sp)
                                if (r5[0][1] - r5[0][0]) >= 0.15
                                and (r5[1][1] - r5[1][0]) >= 0.15][:2]
                            for (rx, _rx), (ry, _ry) in rects:
                                for _wx in numpy.arange(
                                        rx + 0.05, _rx - 0.05 + 1e-9,
                                        0.07):
                                    for _wy in numpy.arange(
                                            ry + 0.05,
                                            _ry - 0.05 + 1e-9, 0.07):
                                        _wv_pts.append(
                                            (float(_wx), float(_wy), _z))
                                rmn = numpy.array([rx, ry, _z])
                                rmx = numpy.array([_rx, _ry, _z])
                                _rcx = (rx + _rx) / 2.0
                                _rcy = (ry + _ry) / 2.0
                                for _s in _stand_spot_candidates(
                                        env, rmn, rmx, 0.55):
                                    _p = _pose_facing(_rcx, _rcy, _s)
                                    if not any(
                                            abs(_p[0] - c[0]) < 0.05
                                            and abs(_p[1] - c[1]) < 0.05
                                            for c in cands):
                                        cands.append(_p)
        scene_doc = extract_scene_xml(env)
        _anchor_plane = None
        try:
            _boxes = _workspace_anchor_boxes(env)
            if _boxes:
                _, _amn, _amx = min(
                    _boxes, key=lambda b: float(
                        (b[2][0] - b[1][0]) * (b[2][1] - b[1][1])))
                _anchor_plane = float(_amx[2])
        except Exception:
            _anchor_plane = None
        m = d = _bsz = bp = spec = None
        _win_ovf = float("inf")  # winner's reach overflow (co-selection key)
        _clear = None  # best clear stance, the fallback if none also sees the workspace
        _nretreat = 0  # bound on measured-retreat re-proposals (compiles)
        _ranked = []   # (score, pose) of clear candidates, retried if a layout fails
        _clear_failures = float("inf")
        _measured = {}
        try:
            from robocommons.core.env import genv
            _artic_on = str(genv("STANCE_OPEN_EXTREME", "1")).lower() not in ("0", "false", "")
        except Exception:
            _artic_on = True
        # Opened-fixture geometry, probed once on the pre-attach model.
        _artic = _artic_open_entries(env, mm, md) if _artic_on else []
        _artic_rr = []  # per-compile robot in-band radii, aligned to _artic
        _rb = z = None  # movable robot root body in the compiled model
        _movable = False
        _hr_cached = None
        if _planar_existing and existing is not None:
            with suppress(Exception):
                from robocommons.core import control as _ctl_hr
                _hr_cached = float(_ctl_hr.measured_horizontal_reach(
                    mm, md, int(existing), work_z=_anchor_plane))
        for _idx, _bp in enumerate(cands):
            _walk_stats["cands"] += 1
            if _required_points and base_pose is None:
                import numpy as np
                center = np.mean([p[1][:2] for p in _required_points], axis=0)
                _bp = _pose_facing(*center, _bp[:3])
            candidate_pose = _bp
            # Position and yaw are measured together; never rotate the winner later.
            # Mount the arm root at the anchor's work plane (DROID: arm base at bench height).
            mount_top = (None if _anchor_plane is None
                         else _anchor_plane - float(_bp[2]))
            # Candidates differ only by a rigid base transform, so compile once and
            # move the robot root. Rebuild when stand-spot z moves past the tolerance
            # (the platform height depends on it) or the robot is not one movable subtree.
            # The reused platform and the stashed _bsz can be up to the
            # tolerance (2 mm) stale; re-derive _bsz from the winning _bp if mm matters.
            _needs_build = (m is None or not _movable
                            or (not _planar_existing
                                and abs(float(_bp[2]) - float(z))
                                > _z_rebuild_tol_m()))
            if _needs_build:
                if _planar_existing:
                    m = mm
                    d = mujoco.MjData(mm)
                    d.qpos[:] = md.qpos
                    d.ctrl[:] = md.ctrl
                    if getattr(env, "_robocommons_raw_scene", False):
                        _hold_robot_init_qpos(descriptor, None, m, d, robot_body_id=int(existing))
                    _rb = int(existing)
                    _movable = True
                    _bsz = None
                    z = float(_bp[2])
                    _move_body_pose(m, d, _rb, _bp)
                else:
                    # Copying a parsed spec is ~100x cheaper than re-parsing; attach() mutates the copy.
                    _pristine = _SPEC_PARSE_CACHE.get(scene_doc)
                    if _pristine is None:
                        _pristine = MjSpec.from_string(scene_doc)
                        _SPEC_PARSE_CACHE.clear()  # one scene per process walk
                        _SPEC_PARSE_CACHE[scene_doc] = _pristine
                    spec = _pristine.copy()
                    _restore_spec_meshdir(spec, env)
                    import inspect
                    params = inspect.signature(attach).parameters
                    accepts_kwargs = any(p.kind is inspect.Parameter.VAR_KEYWORD for p in params.values())
                    kwargs = {"mount_top": mount_top} if "mount_top" in params or accepts_kwargs else {}
                    if native_config is not None:
                        if "robot_config" not in params:
                            raise ValueError("Framework attachment cannot realize native robot_config")
                        kwargs["robot_config"] = native_config
                    _bsz = attach(spec, _bp[:3], _bp[3:], **kwargs)
                    m = spec.compile()
                    _walk_stats["compiles"] += 1
                    _hr_cached = None
                    d = mujoco.MjData(m)
                    _carry_named_qpos(mm, md, m, d)
                    _hold_robot_init_qpos(descriptor, mm, m, d)
                    z = float(_bp[2])
                    import numpy
                    _news = [
                        b for b in range(int(m.nbody))
                        if int(m.body_parentid[b]) == 0
                        and (_n := mujoco.mj_id2name(
                            m, mujoco.mjtObj.mjOBJ_BODY, b))
                        and mujoco.mj_name2id(
                            mm, mujoco.mjtObj.mjOBJ_BODY, _n) < 0]
                    _rb = _news[0] if len(_news) == 1 else None
                    _q = numpy.asarray([float(v) for v in _bp[3:]], float)
                    _movable = bool(
                        _rb is not None
                        and numpy.allclose(m.body_pos[_rb],
                                          [float(v) for v in _bp[:3]],
                                          atol=1e-6)
                        and (numpy.allclose(m.body_quat[_rb], _q, atol=1e-6)
                             or numpy.allclose(m.body_quat[_rb], -_q,
                                              atol=1e-6)))
                # In-band radii are yaw-invariant, so once per compile covers every candidate.
                if _artic and _rb is not None:
                    mujoco.mj_forward(m, d)
                    try:
                        _artic_rr = _artic_band_radii(m, d, _rb, _artic)
                    except Exception:
                        _artic_rr = []
                else:
                    _artic_rr = []
            else:
                _move_body_pose(m, d, _rb, _bp)
            mujoco.mj_forward(m, d)
            configuration.update(realized={"base_size": _bsz, "base_pose_world": list(_bp)},
                                 workspace_anchor_z_m=_anchor_plane,
                                 workspace_derived_height_m=mount_top)
            pen, pen_reason = _robot_penetration(
                mm, m, d, robot_root=_rb if _planar_existing else None)
            if pen <= -0.005:
                reject(pen_reason)
                print(f"[attach_robot][stance] candidate {_idx} "
                      f"({_bp[0]:.2f},{_bp[1]:.2f}) rejected: robot volume "
                      f"penetrates scene {pen * 1000:.0f} mm — trying next "
                      f"open-floor spot", file=_sys.stderr, flush=True)
                # Retry this spot backed away from the anchor by the overlap + 2 cm;
                # the next ring out may be beyond the arm's reach.
                with suppress(Exception):
                    from robocommons.core.env import genv as _genv8
                    if base_pose is None and _nretreat < int(
                            _genv8("STANCE_RETREAT_CAP", "4") or "4"):
                        bx = _workspace_anchor_boxes(env) or []
                        if bx:
                            _a = min(bx, key=lambda b: float(
                                (b[2][0] - b[1][0]) * (b[2][1] - b[1][1])))
                            _ax = float((_a[1][0] + _a[2][0]) / 2)
                            _ay = float((_a[1][1] + _a[2][1]) / 2)
                            import numpy
                            _dv = numpy.array([float(_bp[0]) - _ax,
                                              float(_bp[1]) - _ay])
                            n = float(numpy.linalg.norm(_dv))
                            if n > 1e-6:
                                _dv = _dv / n
                                _stp = -float(pen) + 0.02
                                s = (float(_bp[0]) + _dv[0] * _stp,
                                       float(_bp[1]) + _dv[1] * _stp,
                                       float(_bp[2]))
                                _p2 = _pose_facing(_ax, _ay, s)
                                if not any(abs(_p2[0] - c[0]) < 1e-6
                                           and abs(_p2[1] - c[1]) < 1e-6
                                           for c in cands):
                                    cands.insert(_idx + 1, _p2)
                                    _nretreat += 1
                continue
            # The closed-pose check cannot see a drawer or door's swept volume.
            # Penetrating it is a penalty, not a rejection: in some scenes every
            # reachable stance does, and a clear stance still ranks first.
            _artic_pen = 0.0
            if _artic and _artic_rr:
                _ab = _artic_stance_block(_artic, _artic_rr,
                                          float(_bp[0]), float(_bp[1]))
                if _ab is not None:
                    _artic_pen = float(_ab[2])
                    print(f"[attach_robot][stance] candidate {_idx} "
                          f"({_bp[0]:.2f},{_bp[1]:.2f}) demoted: robot "
                          f"volume penetrates {_ab[0]!r} joint {_ab[1]!r} "
                          f"OPEN-extreme travel volume {_ab[2] * 1000:.0f} mm "
                          f"— penalty rides _ovf",
                          file=_sys.stderr, flush=True)
            # Visual-only fixture meshes are invisible to floor rays and collision
            # checks, so reject a base column more than 50% inside fixture volume
            # (flush stances measure ≤ 0.20). Needs the robot root to skip its own geoms.
            from robocommons.core.env import genv as _genvB
            if (_rb is not None
                    and str(_genvB("BASE_OCCUPANCY_GATE", "1") or "1").strip()
                    .lower() not in ("0", "false", "no")):
                with suppress(Exception):  # advisory — never let occupancy break the walk
                    from robocommons.core import occupancy as _occ
                    _rexcl = _occ.robot_subtree_bodies(m, int(_rb))
                    _bx, _by = float(_bp[0]), float(_bp[1])
                    _fz = _occ.floor_surface_z(
                        m, d, (_bx - 0.8, _bx + 0.8, _by - 0.8, _by + 0.8),
                        grid=3)
                    if _fz is not None:
                        _clr, _frac = _occ.base_footprint_clear(
                            m, d, _bx, _by, _fz, exclude=_rexcl, grid=4,
                            tol=0.5)
                        if not _clr:
                            reject(f"Base column {_frac * 100:.0f}% inside fixture volume (occupancy)")
                            print(f"[attach_robot][stance] candidate {_idx} "
                                  f"({_bx:.2f},{_by:.2f}) rejected: base column "
                                  f"{_frac * 100:.0f}% inside fixture volume "
                                  f"(occupancy, visual meshes incl.) — trying "
                                  f"next open-floor spot",
                                  file=_sys.stderr, flush=True)
                            continue
            ray = {}
            _blk = _stance_line_blocker(env, mm, m, d, _bp,
                                       _bsz[2] if native_config is not None else mount_top,
                                       ray, robot_root=_rb if _planar_existing else None)
            configuration["workspace_ray"] = ray
            if _blk is not None:
                reject(f"Line of action to the workspace blocked by {_blk!r}")
                # The arm cannot act through geometry, even a window it can see through.
                print(f"[attach_robot][stance] candidate {_idx} "
                      f"({_bp[0]:.2f},{_bp[1]:.2f}) rejected: line of "
                      f"action to the workspace blocked by {_blk!r} — "
                      f"trying next open-floor spot",
                      file=_sys.stderr, flush=True)
                continue
            # Rank clear stances by reach overflow (distance beyond horizontal
            # reach; 0 = full coverage), then by whether the rig camera sees the workspace.
            _ovf = 0.0
            _declared_rig_fn = getattr(descriptor, "rig_camera", None)
            _declared_cam = (_declared_rig_fn() if callable(_declared_rig_fn) else None)
            _rv = _best_rig_cam(env, None if _planar_existing else mm, m, d,
                                camera_name=_declared_cam)
            try:
                from robocommons.core import control
                root = (_rb if _planar_existing else next(
                    (b for b in range(int(m.nbody))
                     if int(m.body_parentid[b]) == 0
                     and (nm := mujoco.mj_id2name(
                         m, mujoco.mjtObj.mjOBJ_BODY, b))
                     and mujoco.mj_name2id(
                         mm, mujoco.mjtObj.mjOBJ_BODY, nm) < 0), None))
                _bx3 = _workspace_anchor_boxes(env) or []
                if root is not None and _bx3:
                    if _hr_cached is None:
                        _hr_cached = float(control.measured_horizontal_reach(
                            m, d, int(root), work_z=_anchor_plane))
                    _hr = _hr_cached
                    _a3 = min(_bx3, key=lambda b: float(
                        (b[2][0] - b[1][0]) * (b[2][1] - b[1][1])))
                    if _hr > 0.0:
                        _hdx = (float(_a3[2][0]) - float(_a3[1][0])) / 2.0
                        _hdy = (float(_a3[2][1]) - float(_a3[1][1])) / 2.0
                        if str(_a3[0]) in {
                                p[0] for p in _required_points}:
                            _ovf = 0.0  # exact part below replaces fixture box
                        elif (_hdx * _hdx + _hdy * _hdy) ** 0.5 <= _hr:
                            # Anchor fits the reach disk: every corner must be reachable.
                            _far = max(
                                ((cx3 - float(_bp[0])) ** 2
                                 + (cy3 - float(_bp[1])) ** 2) ** 0.5
                                for cx3 in (float(_a3[1][0]),
                                            float(_a3[2][0]))
                                for cy3 in (float(_a3[1][1]),
                                            float(_a3[2][1])))
                            _ovf = max(0.0, _far - _hr)
                        else:
                            # Anchor wider than reach: the part inside the reach
                            # square must hold the task props' summed footprint.
                            # 3x packing slack; recalibrate if stances
                            # are rejected for room or accept too little.
                            _r = 0.9 * _hr
                            _ix = (min(float(_a3[2][0]),
                                       float(_bp[0]) + _r)
                                   - max(float(_a3[1][0]),
                                         float(_bp[0]) - _r))
                            _iy = (min(float(_a3[2][1]),
                                       float(_bp[1]) + _r)
                                   - max(float(_a3[1][1]),
                                         float(_bp[1]) - _r))
                            _cov = max(0.0, _ix) * max(0.0, _iy)
                            _dem = 0.0
                            try:
                                import math
                                from robocommons.core.measured_prop import \
                                    MeasuredProp
                                _als = dict(getattr(
                                    getattr(env, "object_manager", None),
                                    "_aliases", None) or {})
                                _fixn = {nm3 for nm3, _, _ in _bx3}
                                for _bn in set(_als.values()) - _fixn:
                                    _bi = mujoco.mj_name2id(
                                        m, mujoco.mjtObj.mjOBJ_BODY,
                                        str(_bn))
                                    if _bi < 0:
                                        continue
                                    _fr = float(MeasuredProp(
                                        m, d, _bi).footprint_radius)
                                    _dem += math.pi * _fr * _fr
                            except Exception:
                                _dem = 0.0
                            _ovf = max(0.0, 3.0 * _dem - _cov)
                        # A large anchor's capacity score ignores where the props
                        # are, so add each task prop's reach shortfall at its boot spot.
                        with suppress(Exception):
                            als = dict(getattr(
                                getattr(env, "object_manager", None),
                                "_aliases", None) or {})
                            fixn = {nm3 for nm3, _, _ in _bx3}
                            # Only props near the anchor count (re-seatable ones
                            # re-seat near their boot spot). A prop elsewhere will be
                            # moved onto the anchor, so it must not pull the base.
                            oa = _anchor_xy_bounds(_bx3, margin=0.55)
                            for bn in [str(v) for v in als.values()
                                         if str(v) not in fixn]:
                                bi = mujoco.mj_name2id(
                                    m, mujoco.mjtObj.mjOBJ_BODY, str(bn))
                                if bi < 0:
                                    continue
                                px = float(d.xpos[bi][0])
                                py = float(d.xpos[bi][1])
                                if oa is not None and not (
                                        oa[0] <= px <= oa[1]
                                        and oa[2] <= py <= oa[3]):
                                    continue  # relocating prop — not a reach anchor
                                _pd = ((px - float(_bp[0])) ** 2
                                       + (py - float(_bp[1])) ** 2) ** 0.5
                                _ovf += max(0.0, _pd - _hr)
                        # The AABBs above are closed-pose; also reach each open handle.
                        if _artic:
                            _ovf += _artic_reach_shortfall(
                                [a for a in _artic if a["fixture"] not in {
                                    p[0] for p in _required_points}],
                                float(_bp[0]), float(_bp[1]), _hr)
                            _ovf += _artic_pen  # travel-volume demotion
                        for _pn, _pxyz, _pscope in _required_points:
                            _pd = ((_pxyz[0] - float(_bp[0])) ** 2
                                   + (_pxyz[1] - float(_bp[1])) ** 2) ** 0.5
                            _ovf += max(0.0, _pd - _hr)
                        # Goal-side fixtures count too, while they can still change the winner.
                        _ovf += _goal_fixture_shortfall(
                            _bx3, str(_a3[0]), float(_bp[0]),
                            float(_bp[1]), _hr)
                        # At least one free-rect point must be inside both the reach
                        # disk and the camera frustum, or no seated prop is visible.
                        # Binary +0.5; a graded term chases impossible framings.
                        with suppress(Exception):
                            if _wv_pts and _rv is not None:
                                cb = control.camera_basis(m, d, _rv[0])
                                _r95 = (0.9 * _hr) ** 2
                                if cb is not None and not any(
                                        ((_wx - float(_bp[0])) ** 2
                                         + (_wy - float(_bp[1])) ** 2)
                                        <= _r95
                                        and control.point_in_frustum(
                                            cb, (_wx, _wy, _wz))
                                        for _wx, _wy, _wz in _wv_pts):
                                    _ovf += 0.5
            except Exception:
                _ovf = _artic_pen  # keep the travel-volume demotion
            _sees = not (_rv is not None and _rv[1] > _rv[2])
            _rows = _stance_reach_report(env, m, d, mm, descriptor, _required_points)
            _walk_stats["point_ik"] += len(_rows)
            _nbad = sum(row.get("ik_feasible") is not True for row in _rows)
            _measured[tuple(_bp)] = _rows
            if _nbad:
                print(f"[attach_robot][stance] candidate {_idx} native point IK: "
                      f"{[(r['name'], r.get('ik_feasible')) for r in _rows]} "
                      "— provisional only; no complete initial/goal witness",
                      file=_sys.stderr, flush=True)
            if _nbad == 0 and _ovf <= 0.0 and _sees:
                bp = _bp
                _win_ovf = float(_ovf)
                break
            _manip = 0.0  # No generic grasp/FK objective in mechanical selection.
            _sc = _stance_rank(_artic_pen, _ovf, _sees, _manip)
            _ranked.append(((_ovf, 0 if _sees else 1, -_manip, _artic_pen),
                            list(_bp)))
            if (_clear is None or _nbad < _clear_failures
                    or (_nbad == _clear_failures and _sc > _clear[0])):
                _clear_failures = _nbad
                _clear = (_sc, _bp, m, d, _bsz, _artic_pen, spec)
            print(f"[attach_robot][stance] candidate {_idx} "
                  f"({_bp[0]:.2f},{_bp[1]:.2f}) clear — reach shortfall "
                  f"{_ovf:.3f} (0=anchor workable), rig_sees={_sees}, "
                  f"manip={_manip:.3f}"
                  + (f" ({_rv[0]!r} {_rv[1]:.1f}° off-axis)"
                     if _rv is not None else "")
                  + " — ranked, trying next spot",
                  file=_sys.stderr, flush=True)
        if bp is None and _clear is not None:
            _sc, _bp, m, d, _bsz, _pen, spec = _clear
            bp = _bp
            _win_ovf = float(-_sc[1])      # _sc[1] == -_ovf
            # If any stance is travel-clear, penetrating alternates are dropped too.
            if _sc[0]:
                _ranked = [r for r in _ranked if r[0][3] <= 0.0]
            print(f"[attach_robot][stance] no stance fully covers the anchor "
                  f"AND sees it — taking the best clear one (shortfall "
                  f"{-_sc[1]:.3f}, rig_sees={_sc[2]}, open-extreme travel "
                  f"volume "
                  + ("clear" if _sc[0] else
                     f"penetrated {_pen * 1000:.0f} mm — EVERY stance does")
                  + "); the reach "
                  "audit / rig_view stash flag any gap",
                  file=_sys.stderr, flush=True)
        elif bp is None and base_pose is not None:
            # A failed explicit retry pose: let the boot loop try its next proposal.
            return (None, float("inf"), m, d, _bsz, _ranked,
                    _anchor_plane, cands, spec)
        elif bp is None:
            bp = _bp  # all spots penetrate: keep the last (m/d are its compile);
            # the clearance audit flags it downstream
            print("[attach_robot][stance] NO clear stance found around the "
                  "anchor fixture — keeping the last candidate (clearance "
                  "audit will flag it)", file=_sys.stderr, flush=True)
        # Diversity may select only candidates that passed the same point
        # measurements. Unmeasured or failed candidates remain scratch proposals.
        _verified = [(key, pose) for key, pose in _ranked
                     if tuple(pose) in _measured
                     and all(r.get("ik_feasible") is True for r in _measured[tuple(pose)])]
        if base_pose is None and bp is not None and all(
                r.get("ik_feasible") is True for r in _measured.get(tuple(bp), [{"ik_feasible": None}])):
            bp, _win_ovf = _diversity_alternate(env, bp, _win_ovf, _verified, _bsz)
        if _movable and _rb is not None and bp is not None:
            _move_body_pose(m, d, _rb, bp)
            mujoco.mj_forward(m, d)
        # Re-measure the actual returned state (also catches stale model/yaw).
        _final_rows = _stance_reach_report(env, m, d, mm, descriptor, _required_points)
        if any(r.get("ik_feasible") is not True for r in _final_rows):
            _win_ovf = float("inf")  # A failed point cannot beat a measured surface.
        return (bp, _win_ovf, m, d, _bsz, _ranked, _anchor_plane, cands, spec)

    # (base, surface) co-selection: when the workspace word matches several
    # fixtures, walk each and keep the surface whose best base has the lowest
    # reach overflow. The binding was chosen before the robot existed.
    import time
    _t_walk0 = time.monotonic()
    try:
        _wb = getattr(env, "_workspace_binding", None)
        _word = str(_wb.get("word", "")) if isinstance(_wb, dict) else ""
        _pool = list((getattr(env, "_workspace_candidates", None) or {}).get(
            _word, []) or [])
        # Fixtures whose name matches the word ("counter") act as an implicit anchor
        # unless another task fixture (e.g. an island sink) already anchored the
        # pool to an adjacent surface at _pool[0].
        named = set((getattr(env, "_workspace_candidates_named", None)
                       or {}).get(_word, []) or [])
        if named and (not _pool or _pool[0] in named):
            # The word selects a fixture class; never turn "counter" into "island".
            _pool = [p for p in _pool if p in named] or _pool
        if base_pose is not None or len(_pool) <= 1 or not isinstance(_wb, dict):
            _pool = [None]  # single pass on the current binding (unchanged)
        _best = None
        for _si, _surf in enumerate(_pool):
            if _surf is not None:
                _wb["body"] = str(_surf)
                with suppress(Exception):
                    env.object_manager.rebind(_word, str(_surf))
                if _si > 0:
                    env._robocommons_base_pose = None  # robot_base_pose_from_props is
                    # cache-first; without this every surface reuses surface 0's base
            _res = _walk_for_surface()
            # Log every surface's overflow, not just the winner's.
            _lbl = _surf or (_wb.get("body") if isinstance(_wb, dict)
                             else None)
            print(f"[attach_robot][coselect] cand[{_si}] {_lbl!r} "
                  f"overflow={_res[1]:.3f}", file=_sys.stderr, flush=True)
            # The pool is in preference order. Unanchored: lowest overflow wins,
            # ties keep pool order. Anchored (the user named the surface, or the
            # best so far matches the word): the earlier surface keeps the bind
            # while its overflow is within tolerance, because overflow measures
            # whole-surface coverage and a long counter always loses to an island.
            _tol = 0.0
            bsn = _best[1] if _best is not None else None
            if isinstance(_wb, dict) and (
                    _wb.get("anchor")
                    or (bsn is not None and str(bsn) in named)):
                try:
                    _tol = float(genv('ANCHOR_OVERFLOW_TOL', "0.15", environ=_os.environ))
                except (TypeError, ValueError):
                    _tol = 0.15
            if _best is None or (_res[1] < _best[0][1]
                                 and _best[0][1] > _tol):
                _best = (_res, _surf)
        (bp, _win_ovf, m, d, _bsz, _ranked, _anchor_plane,
         _stance_proposals, spec), _bsurf = _best
        if bp is None:
            return False
        print(f"[attach_robot][stance] walk done: {len(_pool)} surface(s), "
              f"{_walk_stats['cands']} candidates, {_walk_stats['compiles']} "
f"compiles, {_walk_stats['point_ik']} point-IK evals, "
              f"{time.monotonic() - _t_walk0:.1f}s",
              file=_sys.stderr, flush=True)
        if _bsurf is not None:
            _wb["body"] = str(_bsurf)
            with suppress(Exception):  # goal is_on targets this
                env.object_manager.rebind(_word, str(_bsurf))
            if len(_pool) > 1:
                print(f"[attach_robot][coselect] {_word!r} -> {_bsurf!r} "
                      f"(reach overflow {_win_ovf:.3f}) among {_pool}",
                      file=_sys.stderr, flush=True)
            # A winner that does not match the word is allowed but flagged on the
            # binding, so later checks can see the override.
            if (_word and str(_bsurf) not in named
                    and _word.lower() not in str(_bsurf).lower()):
                _wb["word_mismatch"] = True
                print(f"[attach_robot][coselect] WORD-MISMATCH: binding "
                      f"word {_word!r} resolved to {_bsurf!r} (name-matched "
                      f"holders {sorted(named)} all beyond overflow "
                      f"tolerance) — override kept, surfaced on the binding",
                      file=_sys.stderr, flush=True)
        # Keep the ranked alternates (best first, winner dropped) for base retries;
        # a base_pose retry walks one candidate and must not overwrite the list.
        if base_pose is None:
            try:
                _ordered = [p for _, p in sorted(_ranked, key=lambda t: t[0])]
                _ordered.extend(_stance_proposals)
                env._robocommons_base_candidates = []
                for p in _ordered:
                    if (abs(float(p[0]) - float(bp[0])) < 1e-6
                            and abs(float(p[1]) - float(bp[1])) < 1e-6):
                        continue
                    if not any(abs(float(p[0]) - float(q[0])) < 0.05
                               and abs(float(p[1]) - float(q[1])) < 0.05
                               for q in env._robocommons_base_candidates):
                        env._robocommons_base_candidates.append(list(p))
            except Exception:
                env._robocommons_base_candidates = []
        # A descriptor returning no mount metadata is not declaring no pedestal.
        # Measure the committed native geometry through the same preattached path.
        native_id = getattr(descriptor, "robot_base_body_id", None)
        from robocommons.core.scene_assembly import apply_scene_physics
        env.mj_model, env.current_data = apply_scene_physics(m), d
        mount = native_id(env) if callable(native_id) else None
        measured_size = _UNKNOWN_MOUNT
        if mount is not None:
            _, measured_pose, measured_size = _native_robot_mount(m, d, mount)
            if measured_size is not _UNKNOWN_MOUNT:
                bp = measured_pose
        if isinstance(_bsz, (list, tuple)) and len(_bsz) == 3:
            # The descriptor's base size wins; if measured geometry disagrees, export must stop.
            import numpy as np
            if measured_size is not _UNKNOWN_MOUNT and (
                    measured_size is None or not np.allclose(_bsz, measured_size, atol=0.002)):
                measured_size = _UNKNOWN_MOUNT
            else:
                measured_size = [float(v) for v in _bsz]
        # Keep the winning spec (mj_saveLastXML has no state after MjSpec.compile),
        # synced to the model since the walk moves world-child bodies in place.
        if spec is not None:
            for bid in range(1, m.nbody):
                if int(m.body_parentid[bid]) == 0:
                    body = spec.body(m.body(bid).name)
                    if body is not None:
                        # Compiled poses include enclosing frame transforms.
                        if body.frame is not None:
                            body.set_frame(spec.worldbody.add_frame())
                        body.pos = m.body_pos[bid].tolist()
                        body.quat = m.body_quat[bid].tolist()
            env._scene_spec, env._scene_spec_model = spec, m
        elif _planar_existing and mount is not None:
            _sync_planar_mobile_base_env(env, m, d, int(mount))
        _finalize_robot(env, descriptor, None if _planar_existing else mm, m, d, bp, measured_size, _anchor_plane)
        rows = _stance_reach_report(env, m, d, mm, descriptor,
                                    _required_interaction_points(env, m, d))
        # Describe the committed candidate, not the last rejected proposal.
        final_height = None if _anchor_plane is None else _anchor_plane - float(bp[2])
        ray = {}
        _stance_line_blocker(env, mm, m, d, bp,
                             _bsz[2] if native_config is not None else final_height, ray,
                             robot_root=int(mount) if (_planar_existing and mount is not None) else None)
        configuration.update(workspace_ray=ray, workspace_derived_height_m=final_height)
        env._robocommons_stance_evidence = {
            "base_pose": list(bp), "points": rows,
            "configuration": {**configuration,
                              "realized": {"base_size": getattr(env, "_robocommons_base_size", None),
                                           "base_size_verified": measured_size is not _UNKNOWN_MOUNT,
                                           "base_pose_world": list(bp)},
                              "workspace_anchor_z_m": _anchor_plane},
            "status": ("partial_initial_pass" if rows and all(
                r.get("ik_feasible") is True for r in rows) else "unverified"),
            "scope": "Construction proposal only. Sampled initial AND goal states "
                     "must pass mechanical validation from the same base; no grasp/path proof."}
        return True
    except Exception as exc:
        reject(f"{type(exc).__name__}: {exc}")
        print(f"[attach_robot] framework robot attach failed — probes stay "
              f"robot-free: {type(exc).__name__}: {exc}",
              file=_sys.stderr, flush=True)
        return False


def _finalize_robot(env, descriptor, previous_model, model, data, pose, size,
                    anchor_plane=None):
    """Install the robot-bearing ``(model, data)`` on ``env`` and record its base.

    Used both for a robot already in the scene and after the stance walk.
    Sets the base pose and size (or an export error), the export body, the rig
    camera view, the finalized model and data, and ``env._robocommons_reach``."""
    import mujoco
    from robocommons.core.scene_assembly import AliasObjectManager
    from robocommons.core import control
    from robocommons.core.scene_context import actuated_tree_root
    from robocommons.core.scene_assembly import apply_scene_physics
    apply_scene_physics(model)  # the re-committed robot scene keeps scene flags
    mujoco.mj_forward(model, data)
    env.mj_model, env.current_data = model, data
    if previous_model is not None and previous_model is not model:
        env.object_manager = AliasObjectManager(
            model, getattr(getattr(env, "object_manager", None), "_aliases", None))
    env._robocommons_base_pose = list(pose)
    if size is _UNKNOWN_MOUNT:
        env.__dict__.pop("_robocommons_base_size", None)
        env._robocommons_robot_export_error = (
            "Native robot support cannot be represented by a measured box "
            "pedestal or verified no-pedestal; refusing a default mount export.")
    else:
        env._robocommons_base_size = None if size is None else list(size)
        env.__dict__.pop("_robocommons_robot_export_error", None)
    env._robocommons_robot_export_body = None  # Body ids belong to this compiled model only.
    try:
        env._robocommons_robot_export_body = _bind_native_base_frame(
            model, data, descriptor.robot_base_body_id(env), pose)
    except (AttributeError, TypeError, ValueError, IndexError) as exc:
        env._robocommons_robot_export_error = getattr(env, "_robocommons_robot_export_error", None) or str(exc)
    declared_rig = getattr(descriptor, "rig_camera", None)
    try:
        camera_name = declared_rig() if callable(declared_rig) else None
    except Exception:
        camera_name = None
    _audit_rig_view(env, previous_model, model, data,
                    camera_name=camera_name)
    # Mark only after initialized state and export metadata have been committed.
    # Same-model calls must not reset a live arm, contacts or episode history.
    env._robocommons_finalized_robot_model = model
    env._robocommons_finalized_robot_data = data
    with suppress(Exception):  # Advisory: a point inside the reach square is not proof of IK reach.
        base = actuated_tree_root(model)
        if base is not None:
            env._robocommons_reach = {
                "envelope_m": float(control.measured_arm_reach(model, base)),
                "horizontal_m": float(control.measured_horizontal_reach(
                    model, data, base, work_z=anchor_plane))}
            for name, low, high in (_workspace_anchor_boxes(env) or []):
                rect = ((float(low[0]), float(high[0])), (float(low[1]), float(high[1])))
                if control.reach_clamped_rect(rect, pose[:2], env._robocommons_reach["horizontal_m"]) is None:
                    print(f"[attach_robot][reach] task fixture {name!r} lies outside "
                          "the measured reach square — part-level IK remains separate",
                          file=sys.stderr, flush=True)


def _hold_robot_init_qpos(descriptor, mm, m, d, *, robot_body_id=None) -> None:
    """Write the descriptor's init qpos into the attached robot and hold it with ctrl.

    Attached joints are the non-free joints in ``m`` but not ``mm`` (or in the
    ``robot_body_id`` subtree when ``mm`` is None), in model order. Joint actuators
    get ctrl = target so position actuators hold through settles.
    tendon/site actuators (a coupled gripper) keep ctrl 0; grippers idle in probes."""
    import mujoco
    fn = getattr(descriptor, "robot_init_qpos", None)
    vals = list((fn() if callable(fn) else None) or [])
    if not vals:
        return
    from robocommons.core.control import _subtree_body_ids
    scope = set(_subtree_body_ids(m, robot_body_id)) if robot_body_id is not None else set()
    new_j = [j for j in range(int(m.njnt))
             if int(m.jnt_type[j]) != int(mujoco.mjtJoint.mjJNT_FREE)
             and (nm := mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_JOINT, j))
             and (int(m.jnt_bodyid[j]) in scope if mm is None else
                  mujoco.mj_name2id(mm, mujoco.mjtObj.mjOBJ_JOINT, nm) < 0)]
    for j, v in zip(new_j, vals):
        d.qpos[int(m.jnt_qposadr[j])] = float(v)
    held = set(new_j)
    for a in range(int(m.nu)):
        if (int(m.actuator_trntype[a])
                == int(mujoco.mjtTrn.mjTRN_JOINT)):
            j = int(m.actuator_trnid[a][0])
            if j in held:
                d.ctrl[a] = float(d.qpos[int(m.jnt_qposadr[j])])


def robot_export_state(env):
    """The robot base for export: ``robot_base_pose`` and, when known, ``robot_base_size``.

    After :func:`_finalize_robot`, reads the native base frame from the live
    data and adds ``robot_base_size_measured``. Before, uses
    :func:`robot_base_pose_from_props` and the stashed base size. Returns
    ``{"robot_export_error": ...}`` instead when the model or data changed
    after finalization or no native frame could be bound."""
    from robocommons.core.framework import robocommons_stash
    owners = (env, getattr(env, "_env", None))
    measured = next((owner for owner in owners if owner is not None
                     and getattr(owner, "_robocommons_finalized_robot_model", None) is not None
                     and owner._robocommons_finalized_robot_model is getattr(owner, "mj_model", None)), None)
    # A task wrapper's stale mirror cannot override the finalized raw env;
    # unfinalized envs read the stash.
    owner = measured if measured is not None else env
    if measured is None and any(getattr(item, "_robocommons_finalized_robot_model", None) is not None
                                for item in owners if item is not None):
        return {"robot_export_error": "Robot model changed after finalization; native base frame must be rebound"}
    error = robocommons_stash(owner, "_robocommons_robot_export_error")
    if error:
        return {"robot_export_error": str(error)}
    if measured is not None:
        try:
            # MuJoCo 2.x has no MjData.model; finalization owns the association.
            if getattr(measured, "_robocommons_finalized_robot_data", None) is not measured.current_data:
                raise ValueError("Robot data changed after finalization; native base frame must be rebound")
            pose = _native_base_pose(measured.mj_model, measured.current_data,
                                     getattr(measured, "_robocommons_robot_export_body", None))
        except (AttributeError, TypeError, ValueError, IndexError) as exc:
            return {"robot_export_error": str(exc)}
        result = {"robot_base_pose": pose, "robot_base_size": measured._robocommons_base_size,
                  "robot_base_size_measured": True}
    else:
        result = {"robot_base_pose": robot_base_pose_from_props(owner)}
        size = robocommons_stash(env, "_robocommons_base_size", _UNKNOWN_MOUNT)
        if size is not _UNKNOWN_MOUNT:
            result["robot_base_size"] = size
    return result


# ── Candidate stand spots ────────────────────────────────────────────────────


def robot_base_pose_from_props(env, *, setback: float = 0.55):
    """Default robot base pose ``[x, y, z, qw, qx, qy, qz]``, world frame, from the scene.

    The anchor is the workspace fixture in ``env._workspace_binding`` when
    there is one, else the bounding box of the movable props. Welded bodies
    are left out of the prop box, since a sink or counter would pull it off
    the task; a scene with only fixtures uses the whole scene box. Re-seatable
    props (donors and ``_native_rest_quats`` keys) are left out too. The base
    stands on the measured floor at the first spot from
    :func:`_stand_spot_candidates` and faces the anchor centre. ``setback`` (m)
    is the ring distance around a prop box and the −x fallback distance.

    The first result is cached on ``env._robocommons_base_pose``, so the robot keeps
    one base per task even after props move. :func:`robot_export_state` reads
    the attached robot's native base frame instead of this cache. Returns the
    origin, uncached, for an empty scene."""
    from robocommons.core.scene_assembly import scene_prop_aabb
    import numpy as np
    from robocommons.core.framework import robocommons_stash
    cached = robocommons_stash(env, "_robocommons_base_pose")
    if cached is not None:
        return list(cached)

    def _cache(pose):
        with suppress(Exception):
            env._robocommons_base_pose = list(pose)
        return pose

    anchored = _base_pose_from_workspace_anchor(env, setback)
    if anchored is not None:
        return _cache(anchored)
    # Re-seatable props (donors, native rest-quat keys) boot on a staging row and
    # move onto the surface only after the base is cached, so they are not anchors.
    _reseat = {str(x) for x in
               (set(getattr(env, "_native_rest_quats", None) or {})
                | set(getattr(env, "donors", None) or ()))}
    boxes = []
    # Framework props: env attrs exposing .body.get_position. RawSceneEnv has
    # none and falls through to the raw census below.
    # A welded fixture without is_welded is counted and pulls the
    # centroid; acceptable because it is a task surface.
    try:
        _seen = set()
        for _an in dir(env):
            if _an.startswith("_"):
                continue
            _a = getattr(env, _an, None)
            _members = (list(_a) if isinstance(_a, (list, tuple))
                        else list(_a.values()) if isinstance(_a, dict)
                        else [_a])
            for _o in _members:
                _b = getattr(_o, "body", None)
                if _b is None or not hasattr(_b, "get_position"):
                    continue
                if id(_o) in _seen or getattr(_o, "is_welded", False):
                    continue
                if str(getattr(_o, "name", "")) in _reseat:
                    continue  # re-seatable donor: boot pose is not an anchor
                _seen.add(id(_o))
                _ab = getattr(_o, "_aabb", None)
                _ab = _ab() if callable(_ab) else None
                if _ab is not None:
                    boxes.append((np.asarray(_ab[0], float),
                                  np.asarray(_ab[1], float)))
                else:
                    _p = np.asarray(_b.get_position(), float)
                    _r = float(getattr(_o, "footprint_radius", 0.0) or 0.0)
                    _hz = float(getattr(_o, "footprint_radius_z", 0.0) or 0.0)
                    if _r > 0.0:
                        boxes.append((_p - np.array([_r, _r, _hz]),
                                      _p + np.array([_r, _r, _hz])))
    except Exception:
        boxes = []
    if boxes:
        mn = np.min([b[0] for b in boxes], axis=0)
        mx = np.max([b[1] for b in boxes], axis=0)
        return _cache(_base_pose_from_cloud(env, mn, mx, setback))
    try:
        from robocommons.core.scene_context import raw_prop_candidates
        cands = raw_prop_candidates(env)
        # Only bound aliases count: background movables would drag the centroid off the task.
        try:
            _alias = {str(a) for a in (getattr(getattr(
                env, "object_manager", None), "_aliases", None) or {})}
        except Exception:
            _alias = set()
        if _alias:
            cands = [c for c in cands if c[0] in _alias] or cands
        for _nm, p in cands:
            if getattr(p, "is_welded", False):
                continue  # fixture geometry must not drag the centroid
            if str(_nm) in _reseat:
                continue  # re-seatable donor: boot pose is not an anchor
            b = p._aabb()
            if b is not None:
                boxes.append(b)
    except Exception:
        boxes = []
    if boxes:
        mn = np.min([b[0] for b in boxes], axis=0)
        mx = np.max([b[1] for b in boxes], axis=0)
    else:
        aabb = scene_prop_aabb(env)  # fixture-only scene: full census
        if aabb is None:
            return [0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0]  # empty: uncached
        mn, mx = aabb
    return _cache(_base_pose_from_cloud(env, mn, mx, setback))


def _base_pose_from_workspace_anchor(env, setback):
    """Base pose beside the workspace-bound fixture, facing it; None without a binding.

    Uses the body the goal ops target, so stance and goal cannot split across two
    same-named fixtures. Falls back to the smallest task fixture when the bound
    body has no AABB."""
    boxes = _workspace_anchor_boxes(env)
    if not boxes:
        return None
    import numpy as np
    binding = getattr(env, "_workspace_binding", None) or {}
    target = str(binding.get("body", ""))
    hit = next((b for b in boxes if str(b[0]) == target), None)
    _, mn, mx = hit if hit is not None else min(
        boxes, key=lambda b: float((b[2][0] - b[1][0]) * (b[2][1] - b[1][1])))
    mn = np.array(mn, dtype=float)
    mn[2] = float(mx[2])  # this fixture's own work plane
    return _base_pose_from_cloud(env, mn, mx, setback, measured=True)


def _workspace_anchor_boxes(env):
    """Measured world AABBs ``[(body_name, mn, mx), …]`` of the task fixtures, or None.

    Fixtures are the ``workspace_binding`` body plus bound aliases that resolve to
    welded bodies, clipped to any selected region. Raises PlacementSamplingError
    when a selected region lies outside its support."""
    from robocommons.core.errors import PlacementSamplingError
    binding = getattr(env, "_workspace_binding", None)
    if not (isinstance(binding, dict) and binding.get("body")):
        return None
    try:
        import mujoco

        from robocommons.core.measured_prop import (MeasuredProp, _raw_data,
                                               _raw_model)
        model, data = _raw_model(None, env), _raw_data(None, env)

        def _bid(name):
            b = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, str(name))
            return int(b) if b >= 0 else None

        names = [str(binding["body"])]
        with suppress(Exception):
            aliases = dict(getattr(getattr(env, "object_manager", None),
                                   "_aliases", None) or {})
            for nm in aliases.values():
                if str(nm) in names:
                    continue
                b = _bid(nm)
                if b is None:
                    continue
                if getattr(MeasuredProp(model, data, b), "is_welded", False):
                    names.append(str(nm))
        boxes = []
        for nm in names:
            b = _bid(nm)
            if b is None:
                continue
            prop = MeasuredProp(model, data, b)
            box = prop._aabb()
            if box is not None:
                from robocommons.core.workspace_region import selected_region, intersect_regions
                region = selected_region(binding, nm)
                if region is not None:
                    xy = intersect_regions(region, ((box[0][0], box[1][0]),
                                                    (box[0][1], box[1][1])))
                    if xy is None:
                        raise PlacementSamplingError(
                            f"Selected region {region!r} lies outside native support {nm!r}")
                    mn, mx = box[0].copy(), box[1].copy()
                    mn[:2] = [xy[0][0], xy[1][0]]
                    mx[:2] = [xy[0][1], xy[1][1]]
                    site = prop.get_affordance("top_surface")
                    if site is not None:
                        mx[2] = float(site[2])
                        mn[2] = min(float(mn[2]), float(mx[2]))
                    box = mn, mx
                boxes.append((nm, box[0], box[1]))
        return boxes or None
    except PlacementSamplingError:
        raise
    except Exception:
        return None


def _anchor_xy_bounds(boxes, *, margin=0.55):
    """``(xlo, xhi, ylo, yhi)`` of the smallest anchor box grown by ``margin``, or None.

    Tells a prop already on the workspace from one that must be moved there."""
    if not boxes:
        return None
    _, mn, mx = min(boxes, key=lambda b: float(
        (b[2][0] - b[1][0]) * (b[2][1] - b[1][1])))
    return (float(mn[0]) - margin, float(mx[0]) + margin,
            float(mn[1]) - margin, float(mx[1]) + margin)


def _stand_spot_candidates(env, mn, mx, setback, measured=False):
    """Ordered stand spots ``[(px, py, pz), …]`` around the box ``mn``–``mx``.

    The framework's ``robot_base_xy_candidates`` come first, then rings of
    eight directions around the box, then a −x fallback. The first entry is
    the default. Attach walks the list until the attached robot's volume
    clears the scene, since a floor ray cannot see a volume conflict such as a
    window above a counter."""
    cx, cy = float((mn[0] + mx[0]) / 2), float((mn[1] + mx[1]) / 2)
    out = []
    fz = None
    with suppress(Exception):
        import numpy as np
        from robocommons.core import control
        from robocommons.core import occupancy
        from robocommons.core.measured_prop import _raw_data, _raw_model
        model, data = _raw_model(None, env), _raw_data(None, env)
        span = max(float(mx[0] - mn[0]), float(mx[1] - mn[1]),
                   2.0 * float(setback))
        floor_z = occupancy.floor_surface_z(
            model, data, (cx - span, cx + span, cy - span, cy + span))
        from robocommons.core.framework import active_framework
        native = getattr(active_framework(), "robot_base_xy_candidates", None)
        if callable(native) and floor_z is not None:
            try:
                points = native(env, (cx, cy), 1.0)
                for x, y in points or ():
                    if np.isfinite([x, y]).all():
                        out.append((float(x), float(y), float(floor_z)))
                if out:
                    print(f"[stand_spots] {len(out)} native occupancy proposals; "
                          "live collision/reach checks remain required", file=sys.stderr)
            except Exception as exc:
                print(f"[stand_spots] native map unavailable: {exc}", file=sys.stderr)
        # Within each ring, spots nearest the other task fixtures go first so
        # one stance can reach them too.
        _ocs = []
        try:
            for _, bmn, bmx in (_workspace_anchor_boxes(env) or []):
                ox = float((bmn[0] + bmx[0]) / 2)
                oy = float((bmn[1] + bmx[1]) / 2)
                if abs(ox - cx) > 1e-6 or abs(oy - cy) > 1e-6:
                    _ocs.append((ox, oy))
        except Exception:
            _ocs = []
        _d = 0.7071067811865476
        # Ring radius = box exit distance + platform half-width + 0.06 m gap, so the
        # platform just clears the fixture edge; the next ring is 0.35 m farther out.
        from robocommons.core.framework import robocommons_stash as _gs
        _bs = _gs(env, "_robocommons_base_size")
        _bhalf = (0.5 * max(float(_bs[0]), float(_bs[1]))
                  if _bs and len(_bs) == 3 else 0.30)  # Franka
        # platform default; measured _robocommons_base_size overrides when known
        _hx_e = max(float(mx[0] - cx), 0.0)
        _hy_e = max(float(mx[1] - cy), 0.0)

        def _exit_t(dx, dy):
            tx = _hx_e / abs(dx) if abs(dx) > 1e-9 else float("inf")
            ty = _hy_e / abs(dy) if abs(dy) > 1e-9 else float("inf")
            return min(tx, ty)

        # An unmeasured box is a prop cloud, not a fixture: edge-exit radii would
        # put the platform on the slab under the props, so use setback rings.
        _extras = ((_bhalf + 0.06, _bhalf + 0.41, None) if measured
                   else (0.0, None))
        for extra in _extras:
            ring = []
            # Diagonals too: in an L-shaped counter's inner corner the only open floor is diagonal.
            for dx, dy in ((-1.0, 0.0), (1.0, 0.0), (0.0, -1.0), (0.0, 1.0),
                           (-_d, -_d), (-_d, _d), (_d, -_d), (_d, _d)):
                r = (2.0 * float(setback) if extra is None
                     else (_exit_t(dx, dy) + float(extra) if measured
                           else float(setback)))
                qx, qy = cx + dx * r, cy + dy * r
                if floor_z is not None:
                    ring.append((qx, qy, float(floor_z)))
                    continue
                # Cast from above the resting plane; a ray starting inside the slab reads open.
                hit = control.support_top_hit(
                    model, data, (qx, qy), z_start=float(mn[2]) + 0.5,
                    collidable_only=True)
                if hit is not None and float(hit[0]) < float(mn[2]) - 0.30:
                    ring.append((qx, qy, float(hit[0])))
            if _ocs:
                ring.sort(key=lambda s: min(
                    (s[0] - x) ** 2 + (s[1] - y) ** 2 for x, y in _ocs))
            out.extend(ring)
        if floor_z is not None:
            fz = float(floor_z)
        else:
            hit = control.support_top_hit(
                model, data, (cx - float(setback), cy),
                z_start=float(mn[2]) + 0.5, collidable_only=True)
            if hit is not None and float(hit[0]) < float(mn[2]) - 0.30:
                fz = float(hit[0])
    # −x fallback last (dedup); No floor ray → 0.0 = the
    # ground plane; multi-storey scenes would need the ray to carry.
    fx, fy = cx - float(setback), cy
    if not any(abs(p[0] - fx) < 1e-9 and abs(p[1] - fy) < 1e-9 for p in out):
        out.append((fx, fy, float(fz) if fz is not None else 0.0))
    return out


def _pose_facing(cx, cy, spot):
    """``[x,y,z,qw,qx,qy,qz]`` standing at ``spot`` facing ``(cx, cy)``."""
    import numpy as np
    yaw = float(np.arctan2(cy - spot[1], cx - spot[0]))
    return [float(spot[0]), float(spot[1]), float(spot[2]),
            float(np.cos(yaw / 2.0)), 0.0, 0.0, float(np.sin(yaw / 2.0))]


def _base_pose_from_cloud(env, mn, mx, setback, measured=False):
    """Pose at the first stand spot, facing the AABB centre.

    z is the measured floor, not the prop resting plane: samplers place the pose
    as given and the robot's platform is built upward from it."""
    cx, cy = float((mn[0] + mx[0]) / 2), float((mn[1] + mx[1]) / 2)
    return _pose_facing(
        cx, cy, _stand_spot_candidates(env, mn, mx, setback,
                                       measured=measured)[0])


# ── Scoring a stance ─────────────────────────────────────────────────────────


def _required_interaction_points(env, m, d) -> list:
    """``(body_name, xyz, scope_body_id)`` per resolvable part in ``env._robocommons_interaction_targets``.

    Parts resolve through ``reachability.joint_target``, as in validation."""
    import mujoco
    from robocommons.core.reachability import joint_target
    from robocommons.core.framework import robocommons_stash

    aliases = dict(getattr(getattr(env, "object_manager", None), "_aliases", None) or {})
    out = []
    for target in robocommons_stash(env, "_robocommons_interaction_targets") or ():
        if not isinstance(target, dict) or not target.get("prop"):
            continue
        body_name = str(aliases.get(str(target["prop"]), target["prop"]))
        body = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, body_name)
        selector = {k: str(target[k]) for k in ("affordance_name", "semantic_geom_name")
                    if target.get(k)}
        resolved = joint_target(m, d, body, selector)
        if resolved.get("applicable") is not False and "pos" in resolved:
            out.append((body_name, resolved["pos"], resolved["scope_body_id"]))
    return out


def _stance_reach_report(env, m, d, mm, descriptor, required_points=()):
    """Reach rows for the bound props and ``required_points`` from the robot in ``(m, d)``.

    Uses the solver mechanical validation uses. Covers only movable props that
    are not re-seated, plus the resolved part points, so it is partial evidence
    for the initial state, not for the authored layout or its goal. An unknown
    result stays ``ik_feasible=None``.
    """
    from copy import copy
    import mujoco
    from robocommons.core.reachability import measure_centroid_reach, measure_position_reach

    # The descriptor must read the candidate model, not env's pre-attach scene.
    candidate = copy(env)
    candidate.mj_model, candidate.current_data = m, d
    root_fn = getattr(descriptor, "robot_base_body_id", None)
    root = root_fn(candidate) if callable(root_fn) else None
    if root is None:
        from robocommons.core.scene_context import actuated_tree_root
        root = actuated_tree_root(m)
    if root is None:
        return [{"name": "robot", "ik_feasible": None, "reason": "Native robot binding missing"}]
    aliases = dict(getattr(getattr(env, "object_manager", None), "_aliases", None) or {})
    reseat = set(getattr(env, "_native_rest_quats", None) or ())
    reseat.update(getattr(env, "donors", None) or ())
    rows = []
    for name, body_name in sorted(aliases.items()):
        if name in reseat:
            continue  # Checked where it is seated (placement_ops._shared._centroid_reach_ok).
        body = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, str(body_name))
        if body <= 0:
            continue
        point = measure_centroid_reach(candidate, m, d, root, body, descriptor=descriptor)
        if point.get("applicable") is not False:
            rows.append({**point, "name": name})
    for name, xyz, _scope in required_points:
        point = measure_position_reach(candidate, m, d, root, xyz, descriptor=descriptor)
        rows.append({**point, "name": name, "source": "mujoco.geom_xpos"})
    return rows


def _artic_open_entries(env, mm, md) -> list:
    """Open-pose geometry of articulated anchor fixtures, one entry per limited joint.

    Entry keys: fixture, joint, front_xy, front_z, travel_mn, travel_mx, travel_m.
    front is the open moving-subtree AABB face along the travel direction (a
    handle proxy); the travel box is the closed ∪ open AABB. Measured once on the
    pre-attach model, with joint state restored afterward. [] when nothing
    articulates.
    set_state(1.0) opens every limited joint at once and reach takes
    the min over a fixture's joints; bind to the named affordance when a task
    names one drawer of many."""
    import mujoco

    import numpy as _np

    from robocommons.core import control as _ctl
    from robocommons.core.measured_prop import (MeasuredProp,
                                           articulation_probe_state)
    out = []
    try:
        boxes = _workspace_anchor_boxes(env) or []
        for nm, _bmn, _bmx in boxes:
            try:
                bid = mujoco.mj_name2id(mm, mujoco.mjtObj.mjOBJ_BODY, str(nm))
                if bid < 0:
                    continue
                prop = MeasuredProp(mm, md, int(bid))
                joints = [jt for jt in prop._articulated_joints()
                          if jt[3] is not None]
                if not joints:
                    continue  # rigid fixture → contributes exactly nothing
                per = []
                for jn, j, _qa, _rng in joints:
                    gids = sorted(_ctl.body_geom_ids(
                        mm, int(mm.jnt_bodyid[j])))
                    bb = _ctl.geoms_world_aabb(mm, md, gids)
                    if bb is not None:
                        per.append((jn, gids, _np.asarray(bb[0], float),
                                    _np.asarray(bb[1], float)))
                if not per:
                    continue
                with articulation_probe_state(mm, md):
                    prop.set_state(1.0)
                    for jn, gids, cmn, cmx in per:
                        bb = _ctl.geoms_world_aabb(mm, md, gids)
                        if bb is None:
                            continue
                        omn = _np.asarray(bb[0], float)
                        omx = _np.asarray(bb[1], float)
                        oc, cc = (omn + omx) / 2.0, (cmn + cmx) / 2.0
                        t = oc[:2] - cc[:2]
                        n = float(_np.linalg.norm(t))
                        if n > 1e-6:
                            th = t / n
                            half = (abs(float(th[0])) * (omx[0] - omn[0])
                                    + abs(float(th[1])) * (omx[1] - omn[1])
                                    ) / 2.0
                            fx = float(oc[0] + th[0] * half)
                            fy = float(oc[1] + th[1] * half)
                        else:  # in-place swing (e.g. lid straight up)
                            fx, fy = float(oc[0]), float(oc[1])
                        out.append({
                            "fixture": str(nm), "joint": str(jn),
                            "front_xy": (fx, fy), "front_z": float(oc[2]),
                            "travel_mn": [float(v) for v in
                                          _np.minimum(cmn, omn)],
                            "travel_mx": [float(v) for v in
                                          _np.maximum(cmx, omx)],
                            "travel_m": n,
                        })
            except Exception:
                continue  # skip a fixture that fails to measure
    except Exception:
        return []
    return out


def _artic_band_radii(m, d, rb, entries) -> list:
    """Horizontal radius of the fixed robot base within each entry's travel z-band.

    Measured from the base root axis, which yaw preserves, so one measurement
    scores every candidate. None for an entry with no base geom in its band. The
    arm is excluded because it has to enter the swept volume."""
    from robocommons.core import control as _ctl
    rx, ry = float(d.xpos[int(rb)][0]), float(d.xpos[int(rb)][1])
    fixed = {int(rb)}
    for b in range(int(rb) + 1, int(m.nbody)):
        if (int(m.body_parentid[b]) in fixed
                and int(m.body_jntnum[b]) == 0):
            fixed.add(b)
    boxes = []
    for b in fixed:
        for g in range(int(m.body_geomadr[b]),
                       int(m.body_geomadr[b]) + int(m.body_geomnum[b])):
            bb = _ctl.geoms_world_aabb(m, d, [int(g)])
            if bb is not None:
                boxes.append((bb[0], bb[1]))
    out = []
    for e in entries:
        z0, z1 = float(e["travel_mn"][2]), float(e["travel_mx"][2])
        r = None
        for mn, mx in boxes:
            if float(mx[2]) < z0 or float(mn[2]) > z1:
                continue
            for cx in (float(mn[0]), float(mx[0])):
                for cy in (float(mn[1]), float(mx[1])):
                    rr = ((cx - rx) ** 2 + (cy - ry) ** 2) ** 0.5
                    r = rr if r is None else max(r, rr)
        out.append(r)
    return out


def _artic_stance_block(entries, radii, bx, by):
    """Deepest ``(fixture, joint, overlap_m)`` of a base at ``(bx, by)`` into a travel box.

    Tests the robot's in-band disk against each XY travel box; None unless some
    overlap exceeds 5 mm, the same tolerance as ``audit_robot_clearance``."""
    worst = None
    for e, r in zip(entries, radii):
        if r is None:
            continue  # no robot geometry in this travel band
        mn, mx = e["travel_mn"], e["travel_mx"]
        dx = max(float(mn[0]) - bx, 0.0, bx - float(mx[0]))
        dy = max(float(mn[1]) - by, 0.0, by - float(mx[1]))
        pen = float(r) - (dx * dx + dy * dy) ** 0.5
        if pen > 0.005 and (worst is None or pen > worst[2]):
            worst = (e["fixture"], e["joint"], pen)
    return worst


def _artic_reach_shortfall(entries, bx, by, hr) -> float:
    """Summed distance beyond reach ``hr`` to each fixture's nearest open-pose handle.

    0.0 when ``entries`` is empty.
    ``hr`` is measured at the anchor work plane, not the handle height;
    use the front_z band if a low drawer's reach is miscalibrated."""
    byfix = {}
    for e in entries:
        fd = ((float(e["front_xy"][0]) - bx) ** 2
              + (float(e["front_xy"][1]) - by) ** 2) ** 0.5
        k = e["fixture"]
        byfix[k] = min(fd, byfix.get(k, float("inf")))
    return float(sum(max(0.0, v - float(hr)) for v in byfix.values()))


def _goal_fixture_shortfall(boxes, anchor_name, bx, by, hr) -> float:
    """Summed distance beyond reach ``hr`` to every non-anchor task fixture.

    Distance is to the nearest point of each fixture's XY rect, so goal surfaces
    affect stance ranking. 0.0 for a single-fixture task."""
    tot = 0.0
    for nm, mn, mx in boxes or []:
        if str(nm) == str(anchor_name):
            continue
        dx = max(float(mn[0]) - bx, 0.0, bx - float(mx[0]))
        dy = max(float(mn[1]) - by, 0.0, by - float(mx[1]))
        tot += max(0.0, (dx * dx + dy * dy) ** 0.5 - float(hr))
    return float(tot)


def _stance_rank(artic_pen, ovf, sees, manip):
    """Sort key for a walked stance, larger is better.

    Clear of all travel volumes is the first key, so a clear stance beats any
    penetrating one whatever its reach."""
    return (float(artic_pen) <= 0.0, -float(ovf), bool(sees), float(manip))


def _stance_line_blocker(env, mm, m, d, bp, mount_top, diagnostics=None, *,
                         robot_root=None):
    """Name of the body blocking the ray from the arm root to the anchor work plane, else None.

    The ray skips the robot's and task fixtures' geoms; any other body hit well
    short of the target is the blocker. Fills ``diagnostics`` with the ray ends.
    Returns None on error."""
    try:
        import mujoco
        import numpy as np
        boxes = _workspace_anchor_boxes(env)
        if not boxes:
            return None
        fix_names = {str(nm) for nm, _, _ in boxes}
        _, amn, amx = min(boxes, key=lambda b: float(
            (b[2][0] - b[1][0]) * (b[2][1] - b[1][1])))
        tgt = np.array([(float(amn[0]) + float(amx[0])) / 2.0,
                        (float(amn[1]) + float(amx[1])) / 2.0,
                        float(amx[2]) - 0.05])
        root = np.array([float(bp[0]), float(bp[1]),
                         float(bp[2]) + float(mount_top or 0.58) + 0.15])
        if diagnostics is not None:
            diagnostics.update(origin_world_m=root.tolist(), target_world_m=tgt.tolist(),
                               frame="world", query="workspace_center_ray_proxy",
                               scope="A blocked ray is not a proof that all arm paths are blocked")
        vec = tgt - root
        dist = float(np.linalg.norm(vec))
        if dist < 1e-6:
            return None
        vec = vec / dist

        def _name(b):
            return mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_BODY, int(b)) or ""

        if robot_root is not None:
            from robocommons.core.control import _subtree_body_ids
            robot_bodies = set(_subtree_body_ids(m, int(robot_root)))
        else:
            robot_bodies = {b for b in range(int(m.nbody))
                            if _name(b) and mujoco.mj_name2id(
                                mm, mujoco.mjtObj.mjOBJ_BODY, _name(b)) < 0}
        gid = np.zeros(1, dtype=np.int32)
        t = 0.35  # start beyond the robot's own column
        for _ in range(8):  # march past self/fixture grazes
            pnt = (root + vec * t).astype(np.float64)
            hit = mujoco.mj_ray(m, d, pnt, vec.astype(np.float64),
                                None, 1, -1, gid)
            if hit < 0 or int(gid[0]) < 0:
                return None
            t_hit = t + float(hit)
            if t_hit >= dist - 0.10:
                return None  # reached the workspace neighborhood
            b = int(m.geom_bodyid[int(gid[0])])
            r = b
            while int(m.body_parentid[r]) not in (0, r):
                r = int(m.body_parentid[r])
            if (b in robot_bodies or r in robot_bodies
                    or _name(b) in fix_names or _name(r) in fix_names):
                t = t_hit + 0.02
                continue
            # Free-rooted props can be moved; only welded structure blocks a stance.
            from robocommons.core import control as _lb_ctl
            if _lb_ctl._free_qpos_adr(m, int(r)) is not None:
                t = t_hit + 0.02
                continue
            # A body mostly inside a task fixture's box is part of it (duplicate
            # exports, unnamed panels); a tall window pane barely overlaps and blocks.
            try:
                from robocommons.core.measured_prop import MeasuredProp
                hb = MeasuredProp(m, d, r)._aabb()
            except Exception:
                hb = None
            if hb is not None:
                hmn = np.asarray(hb[0], float)
                hmx = np.asarray(hb[1], float)
                hv = float(np.prod(np.maximum(hmx - hmn, 1e-6)))

                def _ov(bmn, bmx):
                    lo = np.maximum(hmn, np.asarray(bmn, float))
                    hi = np.minimum(hmx, np.asarray(bmx, float))
                    return float(np.prod(np.maximum(hi - lo, 0.0)))

                if hv > 0 and any(_ov(bmn, bmx) / hv >= 0.5
                                  for _, bmn, bmx in boxes):
                    t = t_hit + 0.02
                    continue
            if diagnostics is not None:
                diagnostics.update(hit_geom_id=int(gid[0]), hit_body=_name(b),
                                   hit_world_m=(root + vec*t_hit).tolist(), distance_m=t_hit)
            return _name(b) or _name(r) or f"body_{b}"
        return None
    except Exception:
        return None


def _robot_penetration(mm, m, d, *, robot_root=None) -> tuple[float, str]:
    """Deepest signed distance (m) from the attached robot to the scene, and the pair it came from.

    The attached robot is the bodies in ``m`` that are not in ``mm`` (or the
    ``robot_root`` subtree when the robot is already in ``mm``). Returns
    ``(0.0, "")`` when clear; raises ValueError if static clearance is unverified."""
    import mujoco
    if robot_root is not None:
        from robocommons.core.control import _subtree_body_ids
        new_bodies = set(_subtree_body_ids(m, int(robot_root)))
    else:
        new_bodies = {b for b in range(int(m.nbody))
                      if (nm := mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_BODY, b))
                      and mujoco.mj_name2id(mm, mujoco.mjtObj.mjOBJ_BODY, nm) < 0}
    worst = 0.0
    pair = None
    method = ""
    from robocommons.core.control import robot_static_clearance
    for root in sorted(new_bodies):
        if int(m.body_parentid[root]) in new_bodies:
            continue
        clearance = robot_static_clearance(m, d, root)
        if clearance["status"] != "complete":
            raise ValueError(f"Robot static clearance UNVERIFIED: "
                             f"{clearance.get('reason') or clearance.get('unknown_examples')}")
        if clearance["min_dist"] is not None and clearance["min_dist"] < worst:
            worst = float(clearance["min_dist"])
            pair = tuple(clearance["closest_pair"][side]["geom_id"] for side in ("robot", "scene"))
            method = "native static clearance"
    for i in range(int(d.ncon)):
        c = d.contact[i]
        b1 = int(m.geom_bodyid[int(c.geom1)])
        b2 = int(m.geom_bodyid[int(c.geom2)])
        if (b1 in new_bodies) == (b2 in new_bodies):
            continue  # robot-internal or scene-internal contact
        if float(c.dist) < worst:
            worst = float(c.dist)
            pair = (int(c.geom1), int(c.geom2)) if b1 in new_bodies else (int(c.geom2), int(c.geom1))
            method = "native contact"
    if pair is None:
        return worst, ""
    labels = []
    for geom in pair:
        body = int(m.geom_bodyid[geom])
        labels.append(f"geom {geom} ({m.geom(geom).name!r}), body {body} ({m.body(body).name!r})")
    return worst, f"{method}: {labels[0]} vs {labels[1]}; signed distance {worst:.6g} m"


def _diversity_alternate(env, bp, win_ovf, ranked, bsz):
    """Pick a different ranked stance for seeded episodes; returns ``(pose, overflow)``.

    Seed 0 or unseeded returns ``(bp, win_ovf)`` unchanged. Otherwise draws
    uniformly with the env's np_random among stances farther than the base
    footprint circumradius from the winner and within that radius of its reach
    overflow; keeps the winner when none qualify. ROBOCOMMONS_STANCE_DIVERSITY=0
    disables it."""
    import sys as _sys

    from robocommons.core.env import genv as _genv
    try:
        if str(_genv("STANCE_DIVERSITY", "1") or "1").strip().lower() in (
                "0", "false", "no"):
            return bp, win_ovf
        # Keyed on the env seed, not boot history, so a seed always gets the same base.
        seed = getattr(env, "seed", None)
        rng = getattr(env, "np_random", None)
        if (callable(seed) or not seed or bp is None
                or win_ovf == float("inf") or rng is None
                or not (hasattr(rng, "integers") or hasattr(rng, "randint"))):
            return bp, win_ovf  # seed 0 / unseeded / keyless: winner verbatim
        hist = [(float(bp[0]), float(bp[1]))]  # exclude the ranked winner
        if not (isinstance(bsz, (list, tuple)) and len(bsz) == 3):
            print("[attach_robot][diversity] no measured base size — "
                  "exclusion radius underivable, keeping the ranked winner",
                  file=_sys.stderr, flush=True)
            return bp, win_ovf
        rad = 0.5 * (float(bsz[0]) ** 2 + float(bsz[1]) ** 2) ** 0.5

        def _far(p):
            return all(((float(p[0]) - hx) ** 2
                        + (float(p[1]) - hy) ** 2) ** 0.5 > rad
                       for hx, hy in hist)

        pool = [(float(win_ovf), list(bp))]
        seen = {(round(float(bp[0]), 6), round(float(bp[1]), 6))}
        for k, p in sorted(ranked, key=lambda t: t[0]):
            xy = (round(float(p[0]), 6), round(float(p[1]), 6))
            if xy not in seen:
                seen.add(xy)
                pool.append((float(k[0]), list(p)))
        eligible = [e for e in pool
                    if _far(e[1]) and e[0] <= float(win_ovf) + rad]
        if not eligible:
            print(f"[attach_robot][diversity] {len(hist)} prior base(s), "
                  f"exclusion radius {rad:.3f} m: no ranked alternate is "
                  f"both novel and within +{rad:.3f} m overflow of the "
                  f"winner ({float(win_ovf):.3f}) — keeping the winner",
                  file=_sys.stderr, flush=True)
            return bp, win_ovf
        n = len(eligible)
        i = int(rng.integers(n)) if hasattr(rng, "integers") \
            else int(rng.randint(n))
        ovf2, bp2 = eligible[i]
        print(f"[attach_robot][diversity] seed {seed}: drew stance "
              f"({bp2[0]:.2f},{bp2[1]:.2f}) among {n} alternates ≥"
              f"{rad:.3f} m from {len(hist)} prior base(s) "
              f"(overflow {ovf2:.3f} vs winner {float(win_ovf):.3f})",
              file=_sys.stderr, flush=True)
        return bp2, ovf2
    except Exception:
        return bp, win_ovf  # advisory — diversity must never break the walk


# ── Rebuilding the model with the robot in it ────────────────────────────────


# One parsed MjSpec per scene doc, copied per rebuild; cleared on scene change.
_SPEC_PARSE_CACHE: dict = {}


def _z_rebuild_tol_m() -> float:
    """Stand-spot z tolerance (m) for reusing the compiled walk model.

    2 mm is below what any mount-height consumer resolves and above floor-ray
    jitter. Set ``ROBOCOMMONS_WALK_Z_REBUILD_TOL_M``; 0 requires an exact match.
    """
    from robocommons.core.env import genv as _genv
    try:
        return float(_genv("WALK_Z_REBUILD_TOL_M", "0.002") or "0.002")
    except (TypeError, ValueError):
        return 0.002


def _restore_spec_meshdir(spec, env) -> None:
    """Point the spec's mesh and texture dirs at the scene's source dir.

    Relative mesh paths do not survive re-parsing the XML string. Uses
    ``env.scene_dir`` if set, else the preset root (or a direct child) that
    contains the spec's first relative mesh path."""
    with suppress(Exception):
        _sd = getattr(env, "scene_dir", None)
        if not _sd:
            _mf = next((str(getattr(_m, "file", "") or "")
                        for _m in (getattr(spec, "meshes", None) or [])
                        if getattr(_m, "file", None)), "")
            if _mf and not _os.path.isabs(_mf):
                from pathlib import Path as _P

                from robocommons.core.framework import active_framework
                _pr = getattr(active_framework(), "preset_root",
                              lambda: None)()
                if _pr:
                    _cands = [_P(_pr)]
                    with suppress(Exception):
                        _cands += [c for c in _P(_pr).iterdir() if c.is_dir()]
                    for _c in _cands:
                        if (_c / _mf).exists():
                            _sd = str(_c)
                            break
        if _sd and not _os.path.isabs(str(getattr(spec, "meshdir", "") or "")):
            spec.meshdir = str(_sd)
            spec.texturedir = str(_sd)


def _carry_named_qpos(mm, md, m, d) -> None:
    """Copy joint state from ``(mm, md)`` into ``(m, d)`` after a spec rebuild.

    Free joints are usually unnamed, so they match by body name; other joints
    match by joint name."""
    import mujoco

    from robocommons.core import control
    for bid in range(int(mm.nbody)):
        nm = mujoco.mj_id2name(mm, mujoco.mjtObj.mjOBJ_BODY, bid)
        a_src = control._free_qpos_adr(mm, bid) if nm else None
        if a_src is None:
            continue
        bid2 = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, nm)
        a_dst = control._free_qpos_adr(m, bid2) if bid2 >= 0 else None
        if a_dst is not None:
            d.qpos[a_dst:a_dst + 7] = md.qpos[a_src:a_src + 7]
    _span = {int(mujoco.mjtJoint.mjJNT_BALL): 4}
    for j in range(int(mm.njnt)):
        if int(mm.jnt_type[j]) == int(mujoco.mjtJoint.mjJNT_FREE):
            continue  # carried above via the body name
        nm = mujoco.mj_id2name(mm, mujoco.mjtObj.mjOBJ_JOINT, j)
        if not nm:
            continue
        j2 = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, nm)
        if j2 < 0 or int(m.jnt_type[j2]) != int(mm.jnt_type[j]):
            continue
        n = _span.get(int(mm.jnt_type[j]), 1)
        a1, a2 = int(mm.jnt_qposadr[j]), int(m.jnt_qposadr[j2])
        d.qpos[a2:a2 + n] = md.qpos[a1:a1 + n]


def _is_planar_mobile_base(model, mount_bid: int) -> bool:
    """True when ``mount_bid`` is an in-scene planar mobile base (e.g. PandaOmron's mobilebase0_base)."""
    from robocommons.core.scene_context import planar_base
    root = int(mount_bid)
    while int(model.body_parentid[root]) > 0:
        root = int(model.body_parentid[root])
    return int(mount_bid) != root and planar_base(model, root) == int(mount_bid)


def _move_planar_mobile_base(m, d, bid: int, pose) -> bool:
    """Set a planar mobile base body's world pose via its horizontal slide + yaw hinge joints."""
    import math
    import mujoco
    import numpy as np

    bid = int(bid)
    jadr, jnum = int(m.body_jntadr[bid]), int(m.body_jntnum[bid])
    slides, hinges = [], []
    for j in range(jadr, jadr + jnum):
        jt = int(m.jnt_type[j])
        ax = np.asarray(m.jnt_axis[j], dtype=float)
        if jt == int(mujoco.mjtJoint.mjJNT_SLIDE) and abs(float(ax[2])) <= 0.5:
            slides.append(j)
        elif jt == int(mujoco.mjtJoint.mjJNT_HINGE) and abs(float(ax[2])) > 0.5:
            hinges.append(j)
    if len(slides) < 2 or not hinges:
        return False
    for j in slides + hinges:
        d.qpos[int(m.jnt_qposadr[j])] = 0.0
    mujoco.mj_kinematics(m, d)
    R0 = np.asarray(d.xmat[bid], dtype=float).reshape(3, 3).copy()
    yaw0 = math.atan2(float(R0[1, 0]), float(R0[0, 0]))
    qw, qx, qy, qz = [float(v) for v in pose[3:7]]
    target_yaw = math.atan2(2.0 * (qw * qz + qx * qy),
                            1.0 - 2.0 * (qy * qy + qz * qz))
    dyaw = math.atan2(math.sin(target_yaw - yaw0), math.cos(target_yaw - yaw0))
    jh = hinges[0]
    hsign = 1.0 if float(m.jnt_axis[jh][2]) >= 0.0 else -1.0
    d.qpos[int(m.jnt_qposadr[jh])] = dyaw * hsign
    mujoco.mj_kinematics(m, d)
    delta = np.asarray(pose[:3], dtype=float) - np.asarray(d.xpos[bid], dtype=float)
    for js in slides:
        u_world = R0 @ np.asarray(m.jnt_axis[js], dtype=float)
        d.qpos[int(m.jnt_qposadr[js])] = float(np.dot(delta[:2], u_world[:2]))
    if hasattr(m, "qpos_spring"):
        for j in slides + [jh]:
            adr = int(m.jnt_qposadr[j])
            m.qpos_spring[adr] = float(d.qpos[adr])
    return True


def _sync_planar_mobile_base_env(env, m, d, bid: int) -> None:
    """Persist a relocated planar mobile base's joint values into ``env.joint_qpos``."""
    import mujoco

    bid = int(bid)
    jadr, jnum = int(m.body_jntadr[bid]), int(m.body_jntnum[bid])
    jq = getattr(env, "joint_qpos", None)
    for j in range(jadr, jadr + jnum):
        adr = int(m.jnt_qposadr[j])
        val = float(d.qpos[adr])
        if hasattr(m, "qpos_spring"):
            m.qpos_spring[adr] = val
        if isinstance(jq, dict):
            jnm = mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_JOINT, j)
            if jnm:
                jq[jnm] = [val]


def _move_body_pose(m, d, bid, pose) -> None:
    """Set a world-child or planar mobile-base body's pose in a compiled model.

    Mocap bodies read d.mocap_pos/quat (writing m.body_pos is silently ignored);
    planar mobile-base bodies write their slide/hinge joints; plain bodies read
    m.body_pos/quat."""
    _mid = int(m.body_mocapid[int(bid)])
    if _mid >= 0:
        d.mocap_pos[_mid][:] = [float(v) for v in pose[:3]]
        d.mocap_quat[_mid][:] = [float(v) for v in pose[3:]]
    elif int(m.body_parentid[int(bid)]) > 0 and _move_planar_mobile_base(m, d, int(bid), pose):
        return
    else:
        m.body_pos[int(bid)][:] = [float(v) for v in pose[:3]]
        m.body_quat[int(bid)][:] = [float(v) for v in pose[3:]]


# ── The robot's native base frame ────────────────────────────────────────────


_UNKNOWN_MOUNT = object()


def _native_robot_mount(model, data, mount):
    """Return ``(root, root_pose, size)`` for the robot mounted at ``mount``.

    size is the box pedestal's full extents, None for no pedestal, or
    _UNKNOWN_MOUNT for a mesh, tilted, multi-support or articulated base.
    """
    import mujoco
    import numpy as np
    if _is_planar_mobile_base(model, int(mount)):
        pose = [*map(float, data.xpos[int(mount)]), *map(float, data.xquat[int(mount)])]
        return int(mount), pose, None
    root = int(mount)
    while int(model.body_parentid[root]) > 0:
        root = int(model.body_parentid[root])
    pose = [*map(float, data.xpos[root]), *map(float, data.xquat[root])]
    path, current = [], int(mount)
    while current != root:
        path.append(current)
        current = int(model.body_parentid[current])
    path.append(root)
    if any(int(model.body_jntnum[b]) for b in path):
        return root, pose, _UNKNOWN_MOUNT
    # The ancestor assembly must be this robot's rigid support, not a scene
    # grouping body carrying unrelated children or another embodiment.
    ancestors = set(path[1:])
    if any(int(model.body_parentid[b]) in ancestors and b not in path
           for b in range(1, model.nbody)):
        return root, pose, _UNKNOWN_MOUNT
    rotation = np.asarray(data.xmat[root]).reshape(3, 3)
    offset = rotation.T @ (data.xpos[mount] - data.xpos[root])
    relative = rotation.T @ np.asarray(data.xmat[mount]).reshape(3, 3)
    geoms = [g for b in ancestors for g in range(
        int(model.body_geomadr[b]), int(model.body_geomadr[b] + model.body_geomnum[b]))]
    if not geoms and np.allclose(offset, 0, atol=1e-6) and np.allclose(relative, np.eye(3), atol=1e-6):
        return root, pose, None
    if len(geoms) == 1 and np.allclose(relative, np.eye(3), atol=1e-6):
        g = geoms[0]
        size = 2 * np.asarray(model.geom_size[g])
        center = rotation.T @ (data.geom_xpos[g] - data.xpos[root])
        axes = rotation.T @ np.asarray(data.geom_xmat[g]).reshape(3, 3)
        if (model.geom_type[g] == mujoco.mjtGeom.mjGEOM_BOX
                and np.all(size > 0) and np.all(np.isfinite(size))
                and np.allclose(axes, np.eye(3), atol=1e-6)
                and np.allclose(center, [0, 0, size[2]/2], atol=1e-6)
                and np.allclose(offset, [0, 0, size[2]], atol=1e-6)):
            return root, pose, size.tolist()
    return root, pose, _UNKNOWN_MOUNT


def _native_base_pose(model, data, body):
    """World pose ``[x, y, z, qw, qx, qy, qz]`` of ``body`` from current data.

    Does not call ``mj_forward``. Raises ValueError for a missing body, data
    from another model, or a non-finite pose."""
    import numpy as np
    if not isinstance(body, (int, np.integer)) or not 0 < body < model.nbody:
        raise ValueError("Native export base frame is missing or invalid")
    if getattr(data, "model", model) is not model:
        raise ValueError("Native export data belongs to a different model")
    pose = np.r_[data.xpos[body], data.xquat[body]]
    if (pose.shape != (7,) or not np.isfinite(pose).all()
            or not np.isclose(np.linalg.norm(pose[3:]), 1.0, atol=1e-6, rtol=0)):
        raise ValueError("Native export base pose is non-finite or has an invalid quaternion")
    return pose.tolist()


def _bind_native_base_frame(model, data, mount, pose):
    """The body on ``mount``'s rigid ancestry whose world pose equals ``pose``.

    Walks up from ``mount`` and stops at the first body with a joint, so an
    arm link or an enclosing scene group is never chosen. Raises ValueError
    when no body matches within 1e-6."""
    import numpy as np
    desired = np.asarray(pose, dtype=float)
    if (desired.shape != (7,) or not np.isfinite(desired).all()
            or not np.isclose(np.linalg.norm(desired[3:]), 1.0, atol=1e-6, rtol=0)):
        raise ValueError("Committed robot placement pose is invalid")
    body = mount
    while body is not None and 0 < int(body) < model.nbody:
        body = int(body)
        current = np.asarray(_native_base_pose(model, data, body))
        if (np.allclose(current[:3], desired[:3], atol=1e-6, rtol=0)
                and min(np.linalg.norm(current[3:] - desired[3:]),
                        np.linalg.norm(current[3:] + desired[3:])) <= 1e-6):
            return body
        if model.body_jntnum[body]:
            break  # A moving arm joint cannot define a rigid placement ancestor.
        body = model.body_parentid[body]
    raise ValueError("Committed robot pose has no matching native frame on the rigid mount ancestry")


# ── The rig camera ───────────────────────────────────────────────────────────


def render_robot_rig_rgb(env, *, attach, mount_body, camera,
                         base_setback: float = 0.55,
                         size: Tuple[int, int] = (1200, 900),
                         base_pose=None):
    """Render the scene through a framework's robot-mounted camera; returns an HxWx3 array.

    The descriptor supplies:

      * ``attach(spec, base_pos, base_quat)``: adds the framework's robot to an
        ``MjSpec`` (MolmoSpaces uses ``FrankaRobot.add_robot_to_scene``);
      * ``mount_body``: the compiled body the camera hangs off;
      * ``camera``: ``(name, pos, quat, fovy)``, relative to ``mount_body``.

    When the live model already has that camera and body (the robot was added
    by :func:`attach_robot_into_env`), the live state is rendered as is.
    Otherwise the robot is added to a throwaway model rebuilt from
    ``extract_scene_xml(env)``, with joint state copied by name; the live model
    and data are not changed. The base is ``base_pose`` if given, else
    :func:`robot_base_pose_from_props`. ``base_setback`` is the only
    calibration knob, and it is unused when ``base_pose`` is given."""
    from robocommons.core.scene_assembly import extract_scene_xml, _render_raw_rgb
    import mujoco
    from mujoco import MjSpec

    from robocommons.core.measured_prop import _raw_data, _raw_model

    mm = _raw_model(None, env)
    md = _raw_data(None, env)
    name, pos, quat, fovy = camera
    if (mujoco.mj_name2id(mm, mujoco.mjtObj.mjOBJ_CAMERA, str(name)) >= 0
            and mujoco.mj_name2id(mm, mujoco.mjtObj.mjOBJ_BODY,
                                  str(mount_body)) >= 0):
        # boot-attached rig: render the live measured state as-is
        with suppress(Exception):
            mm.vis.global_.offwidth = max(int(mm.vis.global_.offwidth), int(size[0]))
            mm.vis.global_.offheight = max(int(mm.vis.global_.offheight), int(size[1]))
        return _render_raw_rgb(mm, md, camera=str(name), size=size)
    spec = MjSpec.from_string(extract_scene_xml(env))  # bench + settled props
    _restore_spec_meshdir(spec, env)
    # A base_pose captured at the initial state keeps the goal render on the same robot pose.
    bp = (list(base_pose) if base_pose is not None
          else robot_base_pose_from_props(env, setback=base_setback))
    attach(spec, bp[:3], bp[3:])

    cam = spec.body(mount_body).add_camera()
    cam.name = name
    cam.pos = [float(v) for v in pos]
    cam.quat = [float(v) for v in quat]
    cam.fovy = float(fovy)

    m = spec.compile()
    with suppress(Exception):
        m.vis.global_.offwidth = max(int(m.vis.global_.offwidth), int(size[0]))
        m.vis.global_.offheight = max(int(m.vis.global_.offheight), int(size[1]))
    d = mujoco.MjData(m)
    _carry_named_qpos(mm, md, m, d)
    mujoco.mj_forward(m, d)
    return _render_raw_rgb(m, d, camera=str(name), size=size)


def rig_visibility(m, d, cam_name, body_ids, *, size=(160, 120)):
    """Fraction of the image's pixels that show ``body_ids`` through camera ``cam_name``.

    One small segmentation render. Mirrors MolmoSpaces' ``env.check_visibility``
    on raw ``(m, d)``, since probe scenes do not hold a MolmoSpaces env. Counts
    geoms attached directly to the listed bodies. Returns 0.0 when nothing
    renders, and None for an unknown camera, empty ``body_ids`` or any error."""
    import mujoco
    import numpy as np
    try:
        cid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_CAMERA, str(cam_name))
        if cid < 0 or not body_ids:
            return None
        r = _rig_renderer(m, size)
        r.update_scene(d, camera=cid)
        seg = r.render()
        gids = seg[:, :, 0].astype(int)
        vis = (gids >= 0)
        if not bool(vis.any()):
            return 0.0
        want = set()
        for b in body_ids:
            gadr = int(m.body_geomadr[int(b)])
            want.update(range(gadr, gadr + int(m.body_geomnum[int(b)])))
        hit = np.isin(gids, sorted(want)) & vis
        return float(hit.sum()) / float(gids.size)
    except Exception:
        return None


def _audit_rig_view(env, mm, m, d, *, camera_name=None) -> None:
    """Record on ``env._robocommons_rig_view`` whether the rig camera sees the workspace.

    The rig camera keeps its own extrinsics; the workspace is framed by moving
    the base, never by rewriting ``m.cam_quat``, so a miss is reported as a
    stance problem. Never raises."""
    with suppress(Exception):
        best = _best_rig_cam(env, mm, m, d, camera_name=camera_name)
        if best is None:
            return
        nm, ang, half_fov = best
        in_view = ang <= half_fov
        env._robocommons_rig_view = {"camera": nm,
                                "workspace_in_view": bool(in_view),
                                "off_axis_deg": round(ang, 1)}
        # Pixel visibility of the task movables; advisory.
        with suppress(Exception):
            import mujoco
            als = dict(getattr(getattr(env, "object_manager", None),
                               "_aliases", None) or {})
            fixn = {n3 for n3, _, _ in (_workspace_anchor_boxes(env) or [])}
            bids = [b3 for v3 in set(als.values()) - fixn
                    if (b3 := mujoco.mj_name2id(
                        m, mujoco.mjtObj.mjOBJ_BODY, str(v3))) >= 0]
            frac = rig_visibility(m, d, nm, bids)
            if frac is not None:
                env._robocommons_rig_view["visibility"] = round(frac, 4)
        if not in_view:
            import sys as _sys
            print(f"[attach_robot][rig_view] best rig camera {nm!r}: "
                  f"workspace {ang:.1f}° off the optical axis (half-fov "
                  f"{half_fov:.1f}°) — the STANCE does not face the "
                  f"workspace; reposition the base, never the camera",
                  file=_sys.stderr, flush=True)


def _best_rig_cam(env, mm, m, d, *, camera_name=None):
    """The rig's base-mounted camera as ``(name, off_axis_deg, half_fov_deg)``, or None.

    Among the cameras the attach added (or ``camera_name``), fewest joints to
    the root wins and the off-axis angle to the workspace only breaks ties, so
    the wrist camera never replaces the shoulder camera."""
    from robocommons.core.scene_assembly import _resolve_scene_camera, scene_prop_aabb
    import mujoco
    import numpy as np
    if camera_name and mujoco.mj_name2id(
            m, mujoco.mjtObj.mjOBJ_CAMERA, str(camera_name)) < 0:
        camera_name = _resolve_scene_camera(m)
    if mm is None and not camera_name:
        return None  # An existing scene is not authority to invent a policy rig.
    tgt = None
    # Target the smallest task fixture's work-plane centre; a union-box centroid
    # can sit far down a counter run.
    boxes = _workspace_anchor_boxes(env)
    if boxes:
        _, mn, mx = min(boxes, key=lambda b: float(
            (b[2][0] - b[1][0]) * (b[2][1] - b[1][1])))
        tgt = np.array([(mn[0] + mx[0]) / 2.0, (mn[1] + mx[1]) / 2.0,
                        float(mx[2])])
    else:
        ab = scene_prop_aabb(env)
        if ab is not None:
            tgt = np.array([(ab[0][0] + ab[1][0]) / 2.0,
                            (ab[0][1] + ab[1][1]) / 2.0,
                            float(ab[1][2])])
    if tgt is None:
        return None
    best = None
    for c in range(int(m.ncam)):
        nm = mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_CAMERA, c)
        if not nm or (camera_name and nm != camera_name):
            continue
        if not camera_name and mujoco.mj_name2id(
                mm, mujoco.mjtObj.mjOBJ_CAMERA, nm) >= 0:
            continue  # pre-existing scene camera: not this rig's
        bid = int(m.cam_bodyid[c])
        bmat = np.array(d.xmat[bid]).reshape(3, 3)
        cpos_w = np.array(d.xpos[bid]) + bmat @ np.array(m.cam_pos[c])
        f = tgt - cpos_w
        n = float(np.linalg.norm(f))
        if n < 1e-6:
            continue
        rq = np.zeros(9)
        mujoco.mju_quat2Mat(rq, np.array(m.cam_quat[c], dtype=float))
        axis = bmat @ rq.reshape(3, 3) @ np.array([0.0, 0.0, -1.0])
        ang = float(np.degrees(np.arccos(
            np.clip(axis @ (f / n), -1.0, 1.0))))
        half_fov = float(m.cam_fovy[c]) / 2.0
        # Joints to root first, so an off-axis shoulder cam still beats the wrist cam.
        _key = (_joints_to_root(m, bid), ang)
        if best is None or _key < best[0]:
            best = (_key, nm, ang, half_fov)
    return None if best is None else (best[1], best[2], best[3])


def _joints_to_root(m, body_id) -> int:
    """Number of joints between ``body_id`` and the world root.

    A base-mounted camera has ~0; a wrist camera has the whole arm's joints."""
    n, b = 0, int(body_id)
    while b > 0:
        n += int(m.body_jntnum[b])
        b = int(m.body_parentid[b])
    return n


# One segmentation Renderer per model, since building a GL context dominates attach
# latency. The cache holds the model, so id(m) stays unique while cached.
_RIG_RENDERER: dict = {"key": None, "r": None}


def _rig_renderer(m, size):
    import mujoco
    key = (id(m), tuple(size))
    if _RIG_RENDERER["key"] != key:
        old = _RIG_RENDERER.get("r")
        if old is not None:
            with suppress(Exception):
                old.close()
        w, h = int(size[0]), int(size[1])
        with suppress(Exception):
            m.vis.global_.offwidth = max(int(m.vis.global_.offwidth), w)
            m.vis.global_.offheight = max(int(m.vis.global_.offheight), h)
        r = mujoco.Renderer(m, height=h, width=w)
        r.enable_segmentation_rendering()
        _RIG_RENDERER["key"] = key
        _RIG_RENDERER["r"] = r
        _RIG_RENDERER["m"] = m  # keep the model alive with its renderer
    return _RIG_RENDERER["r"]
