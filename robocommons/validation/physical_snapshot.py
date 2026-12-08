"""Measurements of a live MuJoCo scene that the validation probes report.

``capture_props``, ``capture_surfaces``, ``capture_joint_state`` and
``capture_robot`` read prop poses, contacts and stability, support surfaces,
non-robot joints and the robot's reach; ``capture_physical_state`` merges them.
``hold_goal`` runs physics with fixed controls to check that a goal state
stays true and still. The probe scripts in ``robocommons.tools.probing_tools``
call these inside the sandbox.
"""
from contextlib import suppress


def _preserve_observation_state(reader):
    """Decorator: run ``reader`` and restore the full integration state afterwards.

    mj_forward can normalize freejoint quaternions and refresh solver inputs, so
    the state is saved and restored with mj_getState/mj_setState. Model
    mutations are not undone.
    """
    from functools import wraps

    @wraps(reader)
    def capture(env, *args, **kwargs):
        from robocommons.core.framework import active_framework
        from robocommons.core.measured_prop import _raw_model, _raw_data

        try:
            fw = active_framework()
            model, data = _raw_model(fw, env), _raw_data(fw, env)
        except Exception:
            return reader(env, *args, **kwargs)  # let the reader report the missing native handles
        import mujoco
        import numpy as np

        spec = mujoco.mjtState.mjSTATE_INTEGRATION
        state = np.empty(mujoco.mj_stateSize(model, spec))
        mujoco.mj_getState(model, data, state, spec)
        try:
            return reader(env, *args, **kwargs)
        finally:
            mujoco.mj_setState(model, data, state, spec)
            try:
                # Refresh derived geometry if a native query temporarily moved it.
                mujoco.mj_forward(model, data)
            finally:
                # Forward itself may normalize qpos or refresh warmstart again.
                mujoco.mj_setState(model, data, state, spec)

    return capture


def capture_state_difference(expected, actual, *, limit=6):
    """Bounded diagnostics for an exact capture mismatch; never an acceptance test."""
    import numpy as np

    differences = []
    def compare(path, before, after):
        if len(differences) >= limit:
            return
        if isinstance(before, dict) and isinstance(after, dict):
            for key in sorted(before.keys() | after.keys()):
                compare(f"{path}.{key}" if path else key,
                        before.get(key), after.get(key))
            return
        if before == after:
            return
        detail = path or "capture"
        if isinstance(before, list) and isinstance(after, list):
            with suppress(TypeError, ValueError):  # The differing field name still identifies nonnumeric data.
                a, b = np.asarray(before, float), np.asarray(after, float)
                if a.shape != b.shape:
                    detail += f" shape {a.shape}->{b.shape}"
                else:
                    changed = np.flatnonzero(a.ravel() != b.ravel())
                    delta = np.abs(a.ravel()[changed] - b.ravel()[changed])
                    maximum = float(delta.max()) if len(delta) else 0.0
                    detail += (f" changed={len(changed)} first_indices={changed[:4].tolist()}"
                               f" max_abs={maximum:.6g}")
        differences.append(detail)
    compare("", expected, actual)
    return differences


def _semantic_observations(_obj):
    """Small, generic identity readout from zero-argument get_* accessors."""
    import inspect as _inspect_obs

    _out_obs = {}
    for _name_obs in dir(_obj):
        if not _name_obs.startswith("get_") or len(_out_obs) >= 8:
            continue
        try:
            _fn_obs = getattr(_obj, _name_obs)
            if not callable(_fn_obs):
                continue
            _required_obs = [
                _p
                for _p in _inspect_obs.signature(_fn_obs).parameters.values()
                if _p.default is _inspect_obs.Parameter.empty
                and _p.kind
                in (
                    _inspect_obs.Parameter.POSITIONAL_ONLY,
                    _inspect_obs.Parameter.POSITIONAL_OR_KEYWORD,
                    _inspect_obs.Parameter.KEYWORD_ONLY,
                )
            ]
            if _required_obs:
                continue
            _value_obs = _fn_obs()
            if isinstance(_value_obs, (str, int, float, bool)):
                _out_obs[_name_obs] = _value_obs
        except Exception:
            continue
    return _out_obs


@_preserve_observation_state
def capture_props(env):
    import numpy as _np
    from robocommons.core.scene_context import prop_candidates
    from robocommons.core.control import prop_settle_evidence as _prop_settle_evidence

    props_snapshot = {}
    capture_errors = {}
    _candidates = prop_candidates(env)
    from robocommons.core.placement_ops._shared import _raw_handles_of
    from robocommons.core.placement_ops.predicates import placement_flags_of
    from robocommons.core.control import _free_qpos_adr

    forwarded = set()
    for attr_name, attr in _candidates:
        try:
            native_model, native_data, native_body = _raw_handles_of(attr)
            if native_model is not None and native_data is not None:
                pair = (id(native_model), id(native_data))
                if pair not in forwarded:
                    import mujoco

                    mujoco.mj_forward(native_model, native_data)
                    forwarded.add(pair)
            body = attr.body
            _ab = None
            _phys = None
            qn = None
            _on_support = None
            pos = list(map(float, body.get_position()))
            quat = (
                list(map(float, body.get_quaternion()))
                if hasattr(body, "get_quaternion")
                else None
            )
            fp_xy = getattr(attr, "footprint_radius", None)
            fp_z = getattr(attr, "footprint_radius_z", None)
            try:
                fp_xy = float(fp_xy) if fp_xy is not None else None
            except (TypeError, ValueError):
                fp_xy = None
            try:
                fp_z = float(fp_z) if fp_z is not None else None
            except (TypeError, ValueError):
                fp_z = None
            qvel_norm = None
            try:
                _v = attr.get_velocities()
                if _v is not None and len(_v) >= 3:
                    qvel_norm = float(_np.linalg.norm(_np.asarray(_v[:3], dtype=float)))
            except Exception:
                qvel_norm = None
            tilt_deg = None
            tilt_reference_quats = []
            stably_settled = None
            stability_facts = None
            try:
                from robocommons.core.stability import (
                    tilt_deg as _neutral_tilt,
                    freejoint_qvel_norm as _neutral_qvel,
                    stability_verdict as _neutral_verdict,
                )

                _refs = None
                try:
                    _refs = getattr(attr, "stable_orientations", None)
                except Exception:
                    _refs = None
                if not _refs:
                    _pq = getattr(attr, "_placed_quat", None)
                    _refs = [_pq] if _pq is not None else []
                _mrq = getattr(attr, "_measured_rest_quats", None)
                if _mrq:
                    _refs = list(_refs) + list(_mrq)
                tilt_reference_quats = [
                    [float(v) for v in (q.get("quat") if isinstance(q, dict) else q)]
                    for q in _refs or ()
                    if (q.get("quat") if isinstance(q, dict) else q) is not None
                ]
                if quat is not None:
                    tilt_deg = _neutral_tilt(quat, _refs)
                _phys = None
                try:
                    from robocommons.core.framework import active_framework

                    _phys = active_framework().physics_handle(env)
                except Exception:
                    _phys = None
                qn = _neutral_qvel(_phys, attr.body) if _phys is not None else None
                if qn is None:
                    with suppress(Exception):
                        _v6 = attr.get_velocities()
                        if _v6 is not None:
                            qn = float(_np.linalg.norm(_np.asarray(_v6, dtype=float)))
                _on_support = None
                _sups = list(getattr(attr, "_support_surfaces", None) or ())
                _sup = getattr(attr, "_support_surface", None)
                if _sup is not None and _sup not in _sups:
                    _sups.append(_sup)
                if _sups and hasattr(attr, "is_colliding"):
                    try:
                        _on_support = any((bool(attr.is_colliding(_s)) for _s in _sups))
                    except Exception:
                        _on_support = None
                if (
                    _on_support is None
                    and hasattr(attr, "model")
                    and hasattr(attr, "body_id")
                ):
                    from robocommons.core.control import on_support_fact

                    support_ids = list(getattr(attr, "support_bodies", None) or [])
                    support = getattr(attr, "support_body", None)
                    if support is not None and int(support) >= 0:
                        support_ids.append(int(support))
                    if support_ids:
                        _on_support = on_support_fact(
                            attr.model, attr.data, int(attr.body_id), support_ids
                        )
            except Exception:
                (tilt_deg, stably_settled, stability_facts) = (None, None, None)
            _contacts = None
            _geom_ids = []
            try:
                from robocommons.core.stability import contact_partners as _cp

                if (
                    native_model is not None
                    and native_data is not None
                    and native_body > 0
                ):
                    from types import SimpleNamespace
                    from robocommons.core.control import body_geom_ids

                    _geom_ids = sorted(body_geom_ids(native_model, native_body))
                    _contacts = _cp(
                        SimpleNamespace(model=native_model, data=native_data), _geom_ids
                    )
                elif (
                    _phys is not None
                    and hasattr(_phys, "bind")
                    and hasattr(attr.body, "geoms")
                ):
                    _geom_ids = sorted(
                        int(_phys.bind(geom.mjcf).element_id)
                        for geom in attr.body.geoms
                    )
                    _contacts = _cp(_phys, _geom_ids)
            except Exception:
                _contacts = None
            try:
                from robocommons.core.stability import collision_speed
                _speed = collision_speed(native_model, native_data, native_body)
            except Exception as exc:
                _speed = {"error": f"{type(exc).__name__}: {exc}"}
            try:
                _verdict = _neutral_verdict(
                    speed_m_s=_speed.get("bound_m_s"), tilt=tilt_deg, on_support=_on_support,
                    contacted=bool(_contacts["count"]) if _contacts is not None else None,
                )
                stably_settled, stability_facts = _verdict["stable"], _verdict["facts"]
            except Exception:
                stably_settled, stability_facts = None, None
            up_delta_vs_t0 = None
            commanded_up_delta = None
            try:
                import numpy as _np
                from robocommons.core.stability import _up_in_body as _uib
                from robocommons.core.placement_ops._shared import (
                    episode_t0_quat_of as _t0_of,
                )

                def _updeg(_qa, _qb):
                    return float(
                        _np.degrees(
                            _np.arccos(
                                _np.clip(_np.dot(_uib(_qa), _uib(_qb)), -1.0, 1.0)
                            )
                        )
                    )

                _t0q = _t0_of(attr)
                if _t0q is not None and quat is not None:
                    up_delta_vs_t0 = _updeg(quat, _t0q)
                _cmdq = getattr(attr, "_placed_quat", None)
                if _t0q is not None and _cmdq is not None:
                    commanded_up_delta = _updeg(_cmdq, _t0q)
            except Exception:
                (up_delta_vs_t0, commanded_up_delta) = (None, None)
            _hexy = None
            try:
                from robocommons.core.placement import _world_aabb as _wab

                try:
                    _ab = _wab(attr)
                except Exception:
                    _ab = (
                        attr._aabb_collidable()
                        if hasattr(attr, "_aabb_collidable")
                        else attr._aabb() if hasattr(attr, "_aabb") else None
                    )
                if _ab is not None:
                    _hexy = [
                        float(_ab[1][0] - _ab[0][0]) / 2.0,
                        float(_ab[1][1] - _ab[0][1]) / 2.0,
                    ]
            except Exception:
                _hexy = None
            _cav_snap = None
            _cavity_history = None
            with suppress(Exception):
                from robocommons.core.cavity import interior_cavity_of, recall_cavity

                _cav_snap = interior_cavity_of(attr)
                if _cav_snap is None:
                    _historical = getattr(attr, "_last_cavity", None) or recall_cavity(
                        getattr(attr, "model", None), int(getattr(attr, "body_id", -1))
                    )
                    if _historical is not None:
                        _cavity_history = {
                            "source": "placement_history",
                            "measured_current": False,
                            "cavity": _historical,
                        }
            from robocommons.tools.scene_manager import _measured_joint_state, _measured_joint_detail

            welded = bool(getattr(attr, "is_welded", False))
            if native_model is not None and 0 < native_body < native_model.nbody:
                # Welded unless a free-joint or mocap ancestor exists; hinge/slide
                # fixtures are covered by the articulation audit.
                chain_body = native_body
                welded = True
                while chain_body:
                    if (
                        _free_qpos_adr(native_model, chain_body) is not None
                        or native_model.body_mocapid[chain_body] >= 0
                    ):
                        welded = False
                        break
                    chain_body = int(native_model.body_parentid[chain_body])

            props_snapshot[attr_name] = {
                "pos": pos,
                "quat": quat,
                "class_name": type(attr).__name__,
                "observations": _semantic_observations(attr),
                "footprint_radius": fp_xy,
                "footprint_radius_z": fp_z,
                "half_extents_xy": _hexy,
                "aabb": (
                    [[float(v) for v in _ab[0]], [float(v) for v in _ab[1]]]
                    if _ab is not None
                    else None
                ),
                "qvel_norm": qn if qn is not None else qvel_norm,
                "collision_speed": _speed,
                "body_id": native_body,
                "geom_ids": _geom_ids,
                "tilt_deg": tilt_deg,
                "tilt_reference": "nearest stable/placed rest pose; not semantic upright",
                "tilt_reference_quats_wxyz": tilt_reference_quats,
                "up_delta_vs_t0": up_delta_vs_t0,
                "commanded_up_delta": commanded_up_delta,
                "stably_settled": stably_settled,
                "stability_facts": stability_facts,
                "on_intended_support": _on_support,
                "settle_evidence": _prop_settle_evidence(attr),
                "contacts": _contacts,
                "welded": welded,
                "placement_flags": placement_flags_of(attr),
                "joint_state": _measured_joint_state(attr),
                "joint_state_unit": "normalized_range_fraction",
                "joints": _measured_joint_detail(attr),
                "cavity": _cav_snap,
                "cavity_history": _cavity_history,
            }
        except Exception as exc:
            capture_errors[attr_name] = f"{type(exc).__name__}: {exc}"
    return {"props": props_snapshot, "capture_errors": capture_errors}


@_preserve_observation_state
def capture_robot(env, interaction_assets=(), transition_start=None):
    import sys

    _robot_block = None
    _robot_expected = True
    try:
        from robocommons.core.framework import active_framework as _af_rb
        from robocommons.core.framework import robocommons_stash as _gs_rb

        _fw_rb = _af_rb()
        _rbid_fn = getattr(_fw_rb, "robot_base_body_id", None)
        _robot_expected = callable(_rbid_fn)
        _rbid = _rbid_fn(env) if _robot_expected else None
        if _robot_expected and _rbid is None:
            # attach_robot_into_env fails open; report why the robot is absent.
            _ev = _gs_rb(env, "_robocommons_stance_evidence") or {}
            raise ValueError("Native robot body was not measured"
                             + (f"; robot attach rejected: {_ev['reason']}" if _ev.get("reason") else ""))
        if _rbid is not None:
            _rm = _rd = None
            try:
                _rphys = _fw_rb.physics_handle(env)
                _rm = getattr(_rphys.model, "ptr", _rphys.model)
                _rd = getattr(_rphys.data, "ptr", _rphys.data)
            except Exception:
                _rm = _rd = None
            if _rm is None or _rd is None:
                from robocommons.core.measured_prop import _raw_data as _rwd
                from robocommons.core.measured_prop import _raw_model as _rwm

                (_rm, _rd) = (_rwm(_fw_rb, env), _rwd(_fw_rb, env))
            from types import SimpleNamespace as _rns

            _rphys = _rns(model=_rm, data=_rd)
            from robocommons.core import control as _rctl
            from robocommons.core.direction_semantics import direction_frames as _df_rb
            from robocommons.core.stability import contact_partners as _rcp
            from robocommons.core.robot_attach import _native_robot_mount
            import mujoco

            mujoco.mj_forward(_rm, _rd)

            _rgids = sorted(_rctl.robot_geom_ids(_rm, int(_rbid)))
            _rstash = _gs_rb(env, "_robocommons_reach") or {}
            _robot_block = {
                "base_pos": [float(v) for v in _rd.xpos[int(_rbid)]],
                "mount_pose": _native_robot_mount(_rm, _rd, int(_rbid))[1],
                "reach_m": float(
                    _rstash.get("horizontal_m")
                    or _rctl.measured_horizontal_reach(_rm, _rd, int(_rbid))
                ),
                "reach_envelope_m": float(
                    _rstash.get("envelope_m")
                    or _rctl.measured_arm_reach(_rm, int(_rbid))
                ),
                "geom_names": _rctl.robot_geom_names(_rm, _rgids),
                "contacts": _rcp(_rphys, _rgids),
                "static_clearance": _rctl.robot_static_clearance(_rm, _rd, int(_rbid)),
                "directions": _df_rb(env),
            }
            from robocommons.tools.mujoco_scene_tools import _mechanical_reach_report

            _robot_block.update(
                _mechanical_reach_report(env, _rm, _rd, int(_rbid), interaction_assets)
            )
            if transition_start is not None:
                from robocommons.core.articulation_transition import (
                    measure_articulation_transition,
                )

                _robot_block["articulation_transition"] = (
                    measure_articulation_transition(
                        _rm, _rd, transition_start, int(_rbid)
                    )
                )
            _sgr = list(_gs_rb(env, "_robocommons_stage_grasp") or [])
            if _sgr:
                _robot_block["stage_grasp"] = _sgr
    except Exception as _rb_exc:
        print("[probe] robot block skipped:", repr(_rb_exc), file=sys.stderr)
        _robot_block = (
            {"unverified_base": True, "reason": repr(_rb_exc)[:200]}
            if _robot_expected
            else None
        )
    return _robot_block or {
        "applicable": False,
        "reason": "Framework has no robot accessor",
    }


@_preserve_observation_state
def capture_surfaces(env):
    from robocommons.core.scene_context import prop_candidates

    _candidates = prop_candidates(env)
    support_surface_z = None
    support_surface_xy = None
    support_surfaces = []
    for _nm, _obj in _candidates:
        try:
            _site = (
                _obj.get_affordance("top_surface")
                if hasattr(_obj, "get_affordance")
                else None
            )
            if _site is not None:
                _sz = float(_site[2])
            elif getattr(_obj, "surface_z", None) is not None:
                _sz = float(_obj.surface_z)
            else:
                _sz = None
        except Exception:
            _sz = None
        if _sz is None:
            continue
        try:
            _ab = _obj._aabb() if hasattr(_obj, "_aabb") else None
            if _ab is not None:
                _sxy = [
                    0.5 * (float(_ab[0][0]) + float(_ab[1][0])),
                    0.5 * (float(_ab[0][1]) + float(_ab[1][1])),
                ]
            else:
                _sp = _obj.body.get_position()
                _sxy = [float(_sp[0]), float(_sp[1])]
            support_surfaces.append({"name": str(_nm), "z": _sz, "xy": _sxy})
        except Exception:
            _sxy = None
        if support_surface_z is None or _sz > support_surface_z:
            support_surface_z = _sz
            support_surface_xy = _sxy
    return {
        "support_surface_z": support_surface_z,
        "support_surface_xy": support_surface_xy,
        "support_surfaces": support_surfaces,
    }


def capture_physical_state(env, interaction_assets=(), scene_bindings=None):
    """All captures in this module plus asset inventory and scene bindings, as one dict."""
    from robocommons.core.framework import active_framework

    fw = active_framework()
    inventory = getattr(fw, "asset_inventory", None)
    extra = {"asset_inventory": inventory(env)} if callable(inventory) else {}
    if scene_bindings:
        import mujoco
        from robocommons.core.measured_prop import _raw_model

        model = _raw_model(fw, env)
        extra["scene_asset_bindings"] = {
            name: {
                "body": body,
                "body_id": int(
                    mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, body)
                ),
            }
            for name, body in scene_bindings.items()
        }
    return {
        **extra,
        **capture_props(env),
        **capture_surfaces(env),
        **capture_joint_state(env),
        "robot": capture_robot(env, interaction_assets),
        "workspace_binding": dict(getattr(env, "_workspace_binding", None) or {}),
    }


def hold_goal(env, judge, *, duration_s=1.0):
    """Advance native physics with fixed controls; require a true, quiet goal.

    Bounds collision-geometry excursion from this call's starting state at
    every native step; samples the full judge every 0.1 seconds. Separate holds
    have separate references. No settle, restore or velocity edits occur here.
    The terminal snapshot is then checked by the ordinary physical audit.
    """
    import math
    import mujoco
    import numpy as np
    from robocommons.core.framework import active_framework
    from robocommons.core.measured_prop import _raw_data, _raw_model
    from robocommons.core.stability import REST_DRIFT_TOL_M

    report = {
        "ok": False,
        "required_duration_s": duration_s,
        "samples": 0,
        "sim_duration_s": 0.0,
        "controls": "held_constant",
    }
    try:
        if not math.isfinite(duration_s) or duration_s <= 0:
            raise ValueError("Goal hold duration must be positive and finite")
        fw = active_framework()
        model, data = _raw_model(fw, env), _raw_data(fw, env)
        dt = float(model.opt.timestep)
        if not math.isfinite(dt) or dt <= 0:
            raise ValueError("Native physics timestep is unavailable")
        controls, start = data.ctrl.copy(), float(data.time)
        if not np.all(np.isfinite(controls)):
            raise ValueError("Nonfinite held controls during goal hold")
        from robocommons.core.control import _subtree_body_ids

        robot_accessor = getattr(fw, "robot_base_body_id", None)
        robot_id = robot_accessor(env) if callable(robot_accessor) else None
        if robot_id is not None and not 0 < int(robot_id) < model.nbody:
            raise ValueError("Goal motion UNVERIFIED: invalid native robot body")
        robot_bodies = (
            set(_subtree_body_ids(model, int(robot_id)))
            if robot_id is not None
            else set()
        )
        task_dofs = {}
        for dof in range(model.nv):
            body = int(model.dof_bodyid[dof])
            if body not in robot_bodies:
                task_dofs.setdefault(body, []).append(dof)
        # Fixed children of moving task bodies move too. Native kinematics
        # covers free, hinge and slide joints without mixing their velocity units.
        colliders = set(np.flatnonzero(model.geom_contype | model.geom_conaffinity))
        colliders.update(int(g) for g in model.pair_geom1)
        colliders.update(int(g) for g in model.pair_geom2)
        task_geoms = set()
        moving_bodies = set(task_dofs) | {
            int(b) for b in np.flatnonzero(model.body_mocapid >= 0) if b not in robot_bodies
        }
        # A mocap body with no colliders and no equality constraint cannot touch
        # the task: a visualization marker (robosuite's *_eef_target).
        constrained = {int(b) for b in (*model.eq_obj1id, *model.eq_obj2id)}
        for body in moving_bodies:
            bodies = set(_subtree_body_ids(model, body)) - robot_bodies
            geoms = {g for g in colliders if int(model.geom_bodyid[g]) in bodies}
            if not geoms and body not in task_dofs and not bodies & constrained:
                continue
            if not geoms:
                raise ValueError(f"Goal motion UNVERIFIED: no collision geometry for "
                                 f"moving task body {model.body(body).name!r}")
            task_geoms.update(geoms)
        gids = np.asarray(sorted(task_geoms), dtype=int)
        radii = np.asarray(model.geom_rbound[gids], dtype=float)
        if not np.all(np.isfinite(radii)) or np.any(radii <= 0):
            raise ValueError("Goal motion UNVERIFIED: invalid native geometry bounds")
        # Allocate one scratch MjData once and reuse it across every hold step.
        scratch = mujoco.MjData(model)

        def geometry():
            if (not np.all(np.isfinite(data.qpos))
                    or not np.all(np.isfinite(data.qvel))
                    or not np.all(np.isfinite(data.mocap_pos))
                    or not np.all(np.isfinite(data.mocap_quat))):
                raise ValueError("Nonfinite native state during goal hold")
            scratch.qpos[:] = data.qpos
            scratch.mocap_pos[:] = data.mocap_pos
            scratch.mocap_quat[:] = data.mocap_quat
            mujoco.mj_kinematics(model, scratch)
            pos, mat = scratch.geom_xpos[gids].copy(), scratch.geom_xmat[gids].copy()
            if not np.all(np.isfinite(pos)) or not np.all(np.isfinite(mat)):
                raise ValueError("Nonfinite native geometry during goal hold")
            return pos, mat

        origin_pos, origin_mat = geometry()
        stride = max(1, math.ceil(0.1 / dt))
        count = math.ceil(duration_s / dt)
        report["sample_period_s"] = stride * dt
        report["max_task_speed"] = 0.0
        report.update(motion_criterion="native_geometry_excursion",
                      motion_reference="start_of_this_hold",
                      motion_tolerance_m=REST_DRIFT_TOL_M,
                      geometry_count=len(gids), geometry_steps=0,
                      max_task_displacement_m=0.0, velocity_sample_period_s=dt,
                      velocity_units="native joint units; diagnostic only")
        for step in range(1, count + 1):
            data.ctrl[:] = controls
            fw.step_physics(env, 1)
            elapsed = float(data.time) - start
            if not math.isfinite(elapsed) or elapsed <= report["sim_duration_s"]:
                raise ValueError("Native physics did not advance simulated time")
            report["sim_duration_s"] = elapsed
            pos, mat = geometry()
            report["geometry_steps"] += 1
            # ||R-R0||_F/sqrt(2) = 2*sin(theta/2). A native bounding sphere
            # gives a conservative bound on displacement of every geom point.
            translation = np.linalg.norm(pos - origin_pos, axis=1)
            rotation = radii * np.linalg.norm(mat - origin_mat, axis=1) / math.sqrt(2)
            excursion = translation + rotation
            displaced = bool(len(excursion) and np.max(excursion) > REST_DRIFT_TOL_M)
            if len(excursion):
                worst = int(np.argmax(excursion))
                displacement = float(excursion[worst])
                if displacement >= report["max_task_displacement_m"]:
                    geom = int(gids[worst])
                    body = int(model.geom_bodyid[geom])
                    report["max_task_displacement_m"] = displacement
                    report["geometry_motion"] = {
                        "geom_id": geom, "geom_name": model.geom(geom).name,
                        "body_id": body, "body_name": model.body(body).name,
                        "sample_time_s": elapsed, "displacement_bound_m": displacement,
                        "translation_m": float(translation[worst]),
                        "rotation_bound_m": float(rotation[worst]),
                    }
            # Free object and articulation motion is measured; robot commands
            # remain fixed, while its native controller may still maintain pose.
            qvel = np.asarray(data.qvel, dtype=float)
            speeds = {
                body: float(np.linalg.norm(qvel[dofs]))
                for body, dofs in task_dofs.items()
            }
            speed = max(speeds.values(), default=0.0)
            report["max_task_speed"] = max(report["max_task_speed"], speed)
            motion_detail = ""
            if speeds:
                body = max(
                    speeds,
                    key=lambda b: speeds[b] if math.isfinite(speeds[b]) else math.inf,
                )
                dofs = [
                    {
                        "dof_id": dof,
                        "joint_id": int(model.dof_jntid[dof]),
                        "joint_name": model.joint(int(model.dof_jntid[dof])).name,
                        "qvel": float(qvel[dof]),
                    }
                    for dof in task_dofs[body]
                ]
                report["sampled_task_motion"] = {
                    "body_id": body,
                    "body_name": model.body(body).name,
                    "sample_time_s": elapsed,
                    "qvel_norm": speeds[body],
                    "dofs": dofs,
                }
                joint_detail = ", ".join(
                    f"{d['joint_name'] or d['joint_id']}[dof={d['dof_id']}]={d['qvel']:.5g}"
                    for d in dofs
                )
                motion_detail = (
                    f"; body={model.body(body).name!r} (id={body}), "
                    f"qvel_norm={speeds[body]:.5g}, {joint_detail}"
                )
            if step % stride == 0 or step == count:
                report["samples"] += 1
                if not bool(judge()):
                    raise ValueError(
                        "Success became false or unverified during the goal hold" + motion_detail
                    )
            if displaced:
                raise ValueError(
                    "Task bodies moved during goal hold: "
                    f"geometry excursion {displacement:.6g} m exceeds "
                    f"{REST_DRIFT_TOL_M:.6g} m; geom={model.geom(int(gids[worst])).name!r}"
                    + motion_detail
                )
            if elapsed + dt * 1e-6 >= duration_s:
                break
        report["ok"] = report["sim_duration_s"] + dt * 1e-6 >= duration_s
    except Exception as exc:
        report["error"] = f"{type(exc).__name__}: {exc}"
    return report


def capture_joint_state(env):
    """Native non-robot hinge/slide reset state, including fixed-root fixtures."""
    import mujoco
    from robocommons.core.framework import active_framework
    from robocommons.core.measured_prop import _raw_model, _raw_data
    from robocommons.core.control import _subtree_body_ids

    try:
        fw = active_framework()
        model, data = _raw_model(fw, env), _raw_data(fw, env)
        robot_accessor = getattr(fw, "robot_base_body_id", None)
        robot = robot_accessor(env) if callable(robot_accessor) else None
        excluded = (
            set(_subtree_body_ids(model, int(robot))) if robot is not None else set()
        )
        joints = [
            j
            for j in range(model.njnt)
            if model.jnt_bodyid[j] not in excluded
            and model.jnt_type[j]
            in (mujoco.mjtJoint.mjJNT_HINGE, mujoco.mjtJoint.mjJNT_SLIDE)
        ]
        return {
            "joint_positions": {
                model.joint(j).name
                or f"joint_{j}": float(data.qpos[model.jnt_qposadr[j]])
                for j in joints
            },
            "joint_velocities": {
                model.joint(j).name
                or f"joint_{j}": float(data.qvel[model.jnt_dofadr[j]])
                for j in joints
            },
        }
    except Exception as exc:
        return {
            "joint_positions": None,
            "joint_velocities": None,
            "joint_state_error": f"{type(exc).__name__}: {exc}",
        }
