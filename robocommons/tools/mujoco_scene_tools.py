"""MuJoCo live-scene MCP tools, keyed by ``scene_id``.

Agents drive a live, stateful simulation while authoring, not only at
validation. Every tool acts on an environment that the in-process
SceneManager holds under a ``scene_id``, so an agent (or a vision model
reading the rendered snapshots) can loop:

    spawn → inspect poses → place props → settle → check collisions →
    eval the success check → render PNG → iterate

Design:

  - The ``scene_id`` handle keeps simulation state across the agent loop.
  - Tools are orthogonal and self-describing; ``mujoco_spawn_scene``'s
    description names the loop.
  - Every handler returns a JSON-safe dict with ``"ok"``. Failures return
    ``{"ok": False, "error": ...}`` so the agent gets an actionable signal.
  - The ``mujoco_`` name prefix namespaces the tools for deferred loading.
  - Placement and settling call the same primitives generated tasks use
    (place_on / place_beside / place_inside / stack_on and the framework's
    settle), so what the agent sees live is what the authored code does at
    runtime.

The MCP server process owns the GL context: rendering works because this
process never sets MUJOCO_GL=disable (only the validation sandbox does, and
``_ensure_gl_enabled`` clears an inherited value).

Tool schemas live in mujoco_scene_tooldefs.py;
``server._bootstrap_default_registry`` registers them with the other tools.

Sections, in order: the shared SceneManager; spawning, listing, resetting and
closing scenes; reading scene, robot and camera state and rendering; placing
props and stepping physics; evaluating the success check and exercising prop
methods; reach measurement, also used by validation
(``_mechanical_reach_report``); prop lookup helpers; registration.
"""
from __future__ import annotations

from contextlib import suppress
import io
import os
import sys
import time
import uuid
from pathlib import Path
from typing import Any, Dict, Optional

from robocommons.tools.geometry_evidence import _cavity_provenance, _part_geometry_state
from robocommons.core.framework import mcp_tool_prefix, resolve_workspace_bounds
from robocommons.validation.success_traceability import success_entrypoint


from robocommons.tools.scene_manager import (
    SceneHandle,
    SceneManager,
    _ensure_gl_enabled,
    _instantiate_env,
    _is_prop,
    _iter_props,
    _load_class_from_code,
    _load_class_from_module,
    _measured_joint_detail,
    _measured_joint_state,
)
from robocommons.core.snapshot_integrity import RESTING_TOL


# ── The scene manager ────────────────────────────────────────────────────────


_MANAGER = SceneManager()


def get_scene_manager() -> SceneManager:
    return _MANAGER


# ── Opening and closing scenes ───────────────────────────────────────────────


def _spawn_scene_handler(
    task_name: str = "",
    code: str = "",
    module_path: str = "",
    asset_class: str = "",
    workspace: Any = None,
    code_path: str = "",
) -> dict:
    # code_path matches compile/probe/validate; never pick between conflicting sources.
    if code_path and (code or (module_path and module_path != code_path)):
        return {"ok": False, "error": "Pass code_path or code/module_path, not conflicting sources."}
    module_path = code_path or module_path
    # ``workspace`` (WorkspaceSpec or ((xlo, xhi), (ylo, yhi))) bounds the free
    # region; None leaves it unbounded, which is the case over MCP (no manifest).
    # ``build_phase`` tags failures for the intent gate: "candidate_code" is a
    # defect in the authored task, "substrate" is inconclusive.
    build_phase = "substrate"
    try:
        _ensure_gl_enabled()
        # Identical spawns reuse the live scene: the key ignores comment-only
        # edits, and a module_path .py is keyed by content, not path.
        # Blind to external file edits (donor XML/manifest) within one
        # process; close_scene forces a fresh spawn.
        _mp_key = module_path
        if module_path and (module_path.endswith(".py")
                            or os.path.isfile(module_path)):
            with suppress(OSError):  # unreadable path fails loud in the loader below
                _mp_key = _normalized_code_key(
                    Path(module_path).read_text(encoding="utf-8"))
        spawn_key = (
            f"asset|{asset_class}" if asset_class
            else f"{task_name}|{_normalized_code_key(code)}|{_mp_key}"
        )
        spawn_key += f"|{mcp_tool_prefix()}|{resolve_workspace_bounds(workspace)!r}"
        existing = _MANAGER.find_by_key(spawn_key)
        if existing is not None:
            return {
                "ok": True, "scene_id": existing.scene_id,
                "task_name": existing.task_name, "source": existing.source,
                "reused": True,
                "props": {n: _prop_state(n, p)
                          for n, p in _iter_props(existing.env).items()},
                "note": (
                    "REUSED an already-open scene for this identical spawn "
                    "request — do NOT spawn again; use this scene_id for "
                    "exercise/settle/state calls."
                ),
            }
        if asset_class:
            # Minimal table+asset probe env; no task code needed.
            from robocommons.assets.resolve import resolve_prop_class
            from robocommons.assets.research.probe_runner import _build_scratch_env
            cls, _mod = resolve_prop_class(asset_class)
            if cls is None:
                return {
                    "ok": False,
                    "error": f"could not resolve asset_class {asset_class!r} "
                             f"to a Prop class",
                }
            env = _build_scratch_env(cls)
            source = "asset"
            task_name = task_name or asset_class
        elif code:
            build_phase = "candidate_code"
            cls = _load_class_from_code(code, task_name)
            source = "code"
            try:
                env = _instantiate_env(cls, workspace=workspace)
            except Exception:
                import shutil
                tmp_dir = getattr(cls, "_robocommons_scene_tmp_dir", None)
                if tmp_dir:
                    shutil.rmtree(tmp_dir, ignore_errors=True)
                raise
        elif module_path:
            build_phase = "candidate_code"
            cls = _load_class_from_module(module_path, task_name)
            source = "module"
            env = _instantiate_env(cls, workspace=workspace)
        else:
            return {
                "ok": False,
                "error": "pass asset_class= (bare asset by class name), or "
                         "code= (authored task source), or module_path= "
                         "(e.g. a task_library module)",
            }
        build_phase = "substrate"
        scene_id = f"scene_{uuid.uuid4().hex[:8]}"
        _MANAGER.add(SceneHandle(
            scene_id=scene_id, env=env, task_name=task_name, source=source,
            spawn_key=spawn_key,
        ))
        props = {
            n: _prop_state(n, p) for n, p in _iter_props(env).items()
        }
        _mcp = mcp_tool_prefix()
        return {
            "ok": True, "scene_id": scene_id, "task_name": task_name,
            "source": source, "props": props,
            # Model-facing text: name tools with the active server's prefix and
            # the active framework's success entrypoint.
            "next_steps": (
                f"{_mcp}mujoco_scene_state to inspect poses; "
                f"{_mcp}mujoco_place_prop to construct layouts; "
                f"{_mcp}mujoco_settle before reading final poses; "
                f"{_mcp}mujoco_render_snapshot for visual verification; "
                f"{_mcp}mujoco_eval_success to test {success_entrypoint()}()."
            ),
        }
    except Exception as exc:
        return {
            "ok": False,
            "error": f"{type(exc).__name__}: {exc}",
            "error_class": type(exc).__name__,
            "phase": build_phase,
        }


def _normalized_code_key(code: str) -> str:
    """16-hex digest of ``code`` that ignores comments, whitespace and docstrings.

    Falls back to hashing the raw text when ``code`` does not parse."""
    import ast
    import hashlib
    try:
        tree = ast.parse(code or "")
        for node in ast.walk(tree):
            body = getattr(node, "body", None)
            if (isinstance(node, (ast.Module, ast.ClassDef, ast.FunctionDef,
                                  ast.AsyncFunctionDef))
                    and body and isinstance(body[0], ast.Expr)
                    and isinstance(body[0].value, ast.Constant)
                    and isinstance(body[0].value.value, str)):
                node.body = body[1:] or [ast.Pass()]
        dump = ast.dump(tree, annotate_fields=False)
    except SyntaxError:
        dump = code or ""
    return hashlib.sha256(dump.encode("utf-8")).hexdigest()[:16]


def _list_scenes_handler() -> dict:
    out = []
    for sid in _MANAGER.list_ids():
        h = _MANAGER.get(sid)
        out.append({
            "scene_id": sid, "task_name": h.task_name,
            "source": h.source, "age_s": round(time.time() - h.created_at, 1),
        })
    return {"ok": True, "scenes": out}


def _reset_scene_handler(scene_id: str) -> dict:
    try:
        h = _MANAGER.get(scene_id)
        h.env.reset()
        props = {
            n: _prop_state(n, p) for n, p in _iter_props(h.env).items()
        }
        return {"ok": True, "props": props}
    except Exception as exc:
        return {"ok": False, "error": f"{type(exc).__name__}: {exc}"}


def _close_scene_handler(scene_id: str) -> dict:
    try:
        _MANAGER.close(scene_id)
        return {"ok": True, "closed": scene_id,
                "open_scenes": _MANAGER.list_ids()}
    except Exception as exc:
        return {"ok": False, "error": f"{type(exc).__name__}: {exc}"}


# ── Reading scene state ──────────────────────────────────────────────────────


def _scene_state_handler(scene_id: str, prop: str = "",
                         interiors: bool = False,
                         work_surfaces: bool = False,
                         orientations: bool = False,
                         part_geometry: bool = False) -> dict:
    try:
        if part_geometry and not prop:
            return {"ok": False,
                    "error": "part_geometry=true requires one exact prop="}
        h = _MANAGER.get(scene_id)
        _ws_rows = None
        _ws_err = None
        if work_surfaces:
            # Measured fresh each call: fixtures may have moved or articulated.
            try:
                from robocommons.core.scene_assembly import (
                    describe_work_surfaces, enumerate_work_surfaces)
                _ws_rows = describe_work_surfaces(
                    h.env, enumerate_work_surfaces(h.env))
            except Exception as _we:
                _ws_err = f"{type(_we).__name__}: {_we}"

        def _state(n, p):
            st = _prop_state(n, p)
            if part_geometry:
                try:
                    st["part_geometry"], st["part_geometry_summary"] = \
                        _part_geometry_state(p)
                except Exception as _ge:
                    st["part_geometry_error"] = \
                        f"{type(_ge).__name__}: {_ge}"
            if interiors:
                # Opt-in (costly). Uses the same interior_cavity_of seam as
                # place_inside, so planning and placing agree on the cavity.
                try:
                    from robocommons.core.cavity import (apertured_cavity,
                                                    cavity_mouth,
                                                    interior_cavity_of)
                    from robocommons.core.placement_ops._shared import (
                        _raw_handles_of)
                    cm, cd, cbid = _raw_handles_of(p)
                    provenance = {}
                    cav = interior_cavity_of(p, provenance=provenance)
                    original_cavity = cav
                    if cav is not None:
                        # Like place_inside, apertured_cavity may adopt a
                        # pulled-out child (open drawer); report that cavity.
                        # Clearance is a full extent, 2*min(half_extents), the
                        # unit place_inside uses (a half extent is 2x too lenient).
                        # That is the prop that exactly fills the
                        # narrowest axis, so a snug container reports no mouth
                        # though smaller props fit; upgrade: have cavity_mouth
                        # return the largest clearance per face.
                        hx = [float(v) for v in cav["half_extents"]]
                        selection_clearance = 2.0 * min(hx)
                        if cm is not None and cbid >= 0:
                            cav2, mouth = apertured_cavity(
                                cm, cd, int(cbid), cav, selection_clearance,
                                provenance=provenance)
                            if cav2 is not cav:
                                # Adopted child: recompute the mouth at its size.
                                cav = cav2
                                hx = [float(v) for v in cav["half_extents"]]
                                mouth = cavity_mouth(cm, cd, int(cbid), cav,
                                                     2.0 * min(hx))
                            st["interior_mouth"] = mouth
                            st["interior_mouth_clearance"] = 2.0 * min(hx)
                        c = [float(v) for v in cav["center"]]
                        st["interior_center"] = c
                        st["interior_half_extents"] = hx
                        st["interior_floor"] = [c[0], c[1], c[2] - hx[2]]
                        st["interior_observation"] = {
                            **_cavity_provenance(cm, provenance, data=cd),
                            "original_cavity": original_cavity,
                            "selected_cavity": cav,
                            "selection_clearance_m": selection_clearance,
                            "scope": "Cavity-derived clearance; sample_placements uses the named prop's extents. Local aperture is not a transport path.",
                        }
                    else:
                        st["interior_observation"] = {
                            **_cavity_provenance(cm, provenance, data=cd),
                            "selected_cavity": None,
                        }
                except Exception as _ie:
                    # Report, not swallow: a crash must not read as "no cavity".
                    st["interior_error"] = f"{type(_ie).__name__}: {_ie}"
            if orientations:
                # Measured rest poses (opt-in, cached per body). Entries are
                # {quat, prob?} dicts or bare quats, as is_stably_settled accepts.
                with suppress(Exception):
                    _so = list(getattr(p, "stable_orientations", None)
                               or [])[:8]
                    _mr = list(getattr(p, "_measured_rest_quats", None)
                               or [])[:8]
                    if _so or _mr:
                        from robocommons.core.stable_poses import orientation_evidence
                        st["stable_orientations"] = orientation_evidence(_so)
                        if _mr:
                            st["measured_rest_quats"] = _mr
            return st

        if prop:
            p = _resolve_prop(h.env, prop)
            out = {"ok": True, "props": {prop: _state(prop, p)}}
        else:
            out = {"ok": True, "props": {
                n: _state(n, p) for n, p in _iter_props(h.env).items()}}
        if _ws_err is not None:
            out["work_surfaces_error"] = _ws_err
        if _ws_rows is not None:
            out["work_surfaces"] = [
                # The tool description promises `articulated`.
                {k: r[k] for k in ("ref", "label", "body", "kind",
                                   "plane_z", "rect", "area_m2",
                                   "articulated")
                 if k in r}
                for r in _ws_rows]
        return out
    except Exception as exc:
        return {"ok": False, "error": f"{type(exc).__name__}: {exc}"}


def _group_census_handler(scene_id: str, partition_by: str) -> dict:
    """Group movable props by ``prop.get_<partition_by>()`` and measure each group.

    Returns members, xy centroid, intra-group spread (max member-to-centroid)
    and the minimum cross-group centroid distance, in metres and in median
    footprint radii. Props without the accessor count as ``skipped_props``.
    """
    try:
        import numpy as np
        h = _MANAGER.get(scene_id)
        groups: Dict[Any, list] = {}
        footprints: list = []
        skipped = 0
        for name, p in _iter_props(h.env).items():
            val = _partition_value(p, partition_by)
            if val is None:
                skipped += 1
                continue
            pos = [float(v) for v in p.body.get_position()]
            groups.setdefault(val, []).append({"name": name, "pos": pos})
            fr = getattr(p, "footprint_radius", None)
            if fr is not None:
                with suppress(TypeError, ValueError):
                    footprints.append(float(fr))
        footprint = float(np.median(footprints)) if footprints else 0.0
        out: Dict[str, Any] = {}
        centroids: Dict[Any, Any] = {}
        for val, members in groups.items():
            xy = np.asarray([m["pos"][:2] for m in members], dtype=float)
            c = xy.mean(axis=0)
            centroids[val] = c
            intra = float(np.max(np.linalg.norm(xy - c, axis=1))) if len(xy) > 1 else 0.0
            out[str(val)] = {
                "members": [m["name"] for m in members],
                "size": len(members),
                "centroid_xy": [float(c[0]), float(c[1])],
                "intra_spread": intra,
                "intra_spread_footprints": (intra / footprint) if footprint else None,
            }
        # cross-group minimum centroid distance
        keys = list(centroids.keys())
        inter_min = None
        for i in range(len(keys)):
            for j in range(i + 1, len(keys)):
                d = float(np.linalg.norm(centroids[keys[i]] - centroids[keys[j]]))
                inter_min = d if inter_min is None else min(inter_min, d)
        return {
            "ok": True, "partition_by": partition_by,
            "n_groups": len(groups), "groups": out,
            "footprint_radius": footprint,
            "inter_min_dist": inter_min,
            "inter_min_footprints": (inter_min / footprint) if (footprint and inter_min is not None) else None,
            "skipped_props": skipped,
        }
    except Exception as exc:
        return {"ok": False, "error": f"{type(exc).__name__}: {exc}"}


def _partition_value(prop, partition_by: str):
    """``prop.get_<partition_by>()`` as a hashable key, or None if unavailable.

    Array-like values become tuples rounded to 3 decimals."""
    acc = getattr(prop, f"get_{partition_by}", None)
    if not callable(acc):
        return None
    try:
        v = acc()
    except Exception:
        return None
    if hasattr(v, "__len__") and not isinstance(v, str):
        try:
            return tuple(round(float(x), 3) for x in v)
        except (TypeError, ValueError):
            return tuple(v)
    return v


def _robot_state_handler(scene_id: str, include_interactions: bool = False) -> dict:
    """Robot base pose, reach, contacts and direction frames for a live scene.

    Needs the descriptor's optional ``robot_base_body_id``; without it the
    result is ok with ``robot`` None."""
    try:
        h = _MANAGER.get(scene_id)
        from robocommons.core.framework import active_framework
        fw = active_framework()
        fn = getattr(fw, "robot_base_body_id", None)
        rbid = fn(h.env) if callable(fn) else None
        # Before the no-robot return: the world frame needs no robot. Advisory.
        try:
            from robocommons.core.direction_semantics import direction_frames
            _df = direction_frames(h.env)
            _dirs = {k: _df.get(k) for k in ("world", "robot", "workspace")}
        except Exception:
            _dirs = None
        if rbid is None:
            return {"ok": True, "robot": None, "directions": _dirs,
                    "note": "active framework declares no robot_base_body_id "
                            "seam — robot state unavailable (fail-open)"}
        # physics_handle may be a bare MjData or absent; fall back to raw model/data.
        m = d = None
        try:
            phys = fw.physics_handle(h.env)
            m = getattr(phys.model, "ptr", phys.model)
            d = getattr(phys.data, "ptr", phys.data)
        except Exception:
            m = d = None
        if m is None or d is None:
            from robocommons.core.measured_prop import _raw_data, _raw_model
            m, d = _raw_model(fw, h.env), _raw_data(fw, h.env)
        # Measure from the actuated-tree root, as the reach stash and seat
        # rulers do; the descriptor base may be a different body.
        from robocommons.core.scene_context import actuated_tree_root
        descriptor_base = int(rbid)
        rbid = actuated_tree_root(m) or rbid
        from types import SimpleNamespace
        phys = SimpleNamespace(model=m, data=d)
        from robocommons.core import control as ctl
        from robocommons.core.framework import robocommons_stash
        from robocommons.core.stability import contact_partners
        gids = sorted(ctl.robot_geom_ids(m, descriptor_base))
        # Advisory ray-cast: is the base in a floor column clear of fixture
        # volume, visual meshes included (contacts miss those)?
        # probe_z=0.6 assumes the work surface sits above it; deepen
        # for a very low bench.
        _base_placement = None
        try:
            from robocommons.core import occupancy as _occ
            import numpy as _np
            _bx, _by = float(d.xpos[int(rbid)][0]), float(d.xpos[int(rbid)][1])
            _bg = [g for g in gids if int(m.geom_bodyid[g]) == int(rbid)] or gids
            _halfs = []
            for g in _bg:
                _hh = m.geom_aabb[g][3:]
                _R = _np.asarray(d.geom_xmat[g]).reshape(3, 3)
                _wh = _np.abs(_R) @ _hh
                _halfs.append(max(float(_wh[0]), float(_wh[1])))
            _half = min(max(_halfs or [0.25]), 0.35)
            _excl = _occ.robot_subtree_bodies(m, int(rbid))
            _fz = _occ.floor_surface_z(
                m, d, (_bx - 1.2, _bx + 1.2, _by - 1.2, _by + 1.2))
            if _fz is not None:
                _clear, _frac = _occ.base_footprint_clear(
                    m, d, _bx, _by, _fz, half=_half, exclude=_excl)
                _base_placement = {
                    "floor_z": round(_fz, 3),
                    "footprint_half_m": round(_half, 3),
                    "clear": bool(_clear),
                    "occupied_frac": round(_frac, 3),
                    "note": ("base column clear of fixture volume" if _clear
                             else "base footprint overlaps fixture volume "
                                  "(visual meshes included) — pick a clearer "
                                  "stand spot"),
                }
        except Exception as _e:  # advisory — never break the state read
            _base_placement = {"error": f"{type(_e).__name__}: {_e}"}
        required = robocommons_stash(h.env, "_robocommons_interaction_targets") or ()
        mechanical = _mechanical_reach_report(h.env, m, d, int(rbid), required)
        return {
            "ok": True,
            "base_body": m.body(int(rbid)).name,
            "base_pos": [float(v) for v in d.xpos[int(rbid)]],
            "base_quat": [float(v) for v in d.xquat[int(rbid)]],
            "descriptor_base": {
                "body": m.body(descriptor_base).name,
                "pos": [float(v) for v in d.xpos[descriptor_base]],
                "quat": [float(v) for v in d.xquat[descriptor_base]],
            },
            "measurement_scope": "Current configuration only. base_pos is the "
                "actuated-tree root; descriptor_base is the framework-declared "
                "robot base, not a discovered TCP. Horizontal samples are not "
                "vertical reach or an IK/path test. Empty interactables means "
                "no reported interaction evidence, not all interactions reachable.",
            # left/right/front/back as world-frame unit vectors; pass the
            # vector, not a token
            "directions": _dirs,
            "base_placement": _base_placement,
            # FK-sampled horizontal reach; reach_envelope_m is the chain-sum bound.
            "reach_estimate_m": float(
                (robocommons_stash(h.env, "_robocommons_reach") or {}).get(
                    "horizontal_m")
                or ctl.measured_horizontal_reach(m, d, int(rbid))),
            "reach_estimate_basis": "horizontal envelope, not IK (reach_estimate_m, "
                                    "within_horizontal_reach, workspaces); IK "
                                    "verdicts are interactables[].ik_feasible",
            "reach_envelope_m": float(ctl.measured_arm_reach(m, int(rbid))),
            "geom_count": len(gids),
            "contacts": contact_partners(phys, gids),
            "static_clearance": ctl.robot_static_clearance(m, d, descriptor_base),
            # The camera keeps its rig's relative angle; reframe by moving the base.
            "rig_view": robocommons_stash(h.env, "_robocommons_rig_view"),
            "mechanical": mechanical,
            "stance_proposal": robocommons_stash(h.env, "_robocommons_stance_evidence"),
            "interactables": (_interactables_reach(h.env, m, d, int(rbid), required)
                              if include_interactions else mechanical["interactables"]),
            # Reachable region per fixture (interactables skip fixtures).
            "workspaces": mechanical["workspaces"],
            # Release-approach rows the layout verbs recorded, in order.
            "stage_grasp": list(
                robocommons_stash(h.env, "_robocommons_stage_grasp") or []),
        }
    except Exception as exc:
        return {"ok": False, "error": f"{type(exc).__name__}: {exc}"}


def _camera_state_handler(scene_id: str) -> dict:
    """Observation camera extrinsics and viewer directions for a live scene.

    Uses the framework's camera_geometry module; ``camera`` is None when the
    module or the camera is missing."""
    try:
        h = _MANAGER.get(scene_id)
        from robocommons.core.framework import active_framework, robocommons_stash
        # Read from the rig camera, so it works without camera_geometry. Advisory.
        try:
            from robocommons.core.direction_semantics import direction_frames
            _dirs = {"viewer": direction_frames(h.env).get("viewer")}
        except Exception:
            _dirs = None
        _cg = active_framework().camera_geometry()
        fn = getattr(_cg, "derive_camera_view", None) if _cg else None
        if not callable(fn):
            return {"ok": True, "camera": None, "directions": _dirs,
                    "note": "active framework declares no camera_geometry "
                            "module — extrinsics unavailable (fail-open); "
                            "`directions.viewer` is still observed from the "
                            "rig camera when one exists"}
        # Observe through the rig camera, not the helper's default "external".
        _rig_cam = (robocommons_stash(h.env, "_robocommons_rig_view") or {}).get(
            "camera")
        if _rig_cam:
            # A single-argument derive_camera_view uses its own default camera.
            try:
                view = fn(h.env, _rig_cam)
            except TypeError:
                view = fn(h.env)
        else:
            view = fn(h.env)
        if view is None:
            return {"ok": True, "camera": None, "directions": _dirs,
                    "note": "no matching observation camera in the loaded "
                            "model"}
        # An elevated camera looks down and a grounded prop cannot tilt up to
        # meet it, so also report the readable direction a seated face can take.
        cam = dict(view)
        _rd = getattr(_cg, "readable_dir_from_view", None)
        if callable(_rd):
            r = _rd(view, grounded=True)
            cam["readable_face_dir"] = r.get("dir")
            cam["readable_rationale"] = r.get("rationale")
        return {"ok": True, "camera": cam, "directions": _dirs}
    except Exception as exc:
        return {"ok": False, "error": f"{type(exc).__name__}: {exc}"}


def _render_snapshot_handler(
    scene_id: str, label: str = "", from_keyframe: bool = False,
) -> dict:
    try:
        _ensure_gl_enabled()
        h = _MANAGER.get(scene_id)
        env = h.env
        # Render the current state; replay the keyframe only when asked, and
        # fail rather than render the current state if it cannot be restored.
        rendered_from_keyframe = False
        if from_keyframe:
            from robocommons.core.framework import active_framework
            _res = getattr(active_framework(), "restore_integration_state", None)
            if getattr(h, "keyframe", None) is None or not callable(_res):
                return {"ok": False, "error": "No restorable settle keyframe; render the current state explicitly."}
            _res(env, h.keyframe)
            rendered_from_keyframe = True
        # Same pixel path as the validator. A task wrapper that cannot render
        # delegates to its raw env at ._env.
        from robocommons.validation.snapshot_rendering import _capture_frame
        _tgt = env
        if not any(callable(getattr(env, a, None))
                   for a in ("get_observation", "render")):
            _raw = getattr(env, "_env", None)
            if any(callable(getattr(_raw, a, None))
                   for a in ("get_observation", "render")):
                _tgt = _raw
        png, note = _capture_frame(_tgt, (1200, 1200), None)
        if png is None:
            return {"ok": False, "error": note or "env produced no RGB frame"}

        import imageio.v2 as imageio
        arr = imageio.imread(io.BytesIO(png))

        h.snapshot_count += 1
        # Scene snapshots live with session results.
        from robocommons.core.env import genv
        _base = genv("RUNS_DIR")
        if not _base:
            _repo = genv("REPO_ROOT")
            from robocommons.core.framework import framework_name
            _base = (
                str(Path(_repo) / "results" / "runs") if _repo
                else f".{framework_name()}"
            )
        out_dir = Path(_base).parent / "scene_snapshots" \
            if _base.endswith("runs") else Path(_base) / "scene_snapshots"
        out_dir.mkdir(parents=True, exist_ok=True)
        tag = label or f"{h.snapshot_count:03d}"
        out_path = out_dir / f"{scene_id}_{tag}.png"
        out_path.write_bytes(png)
        return {
            "ok": True, "path": str(out_path),
            "bytes": out_path.stat().st_size,
            "resolution": [int(arr.shape[1]), int(arr.shape[0])],
            "rendered_from_keyframe": rendered_from_keyframe,
            **({"note": note} if note else {}),
        }
    except Exception as exc:
        return {"ok": False, "error": f"{type(exc).__name__}: {exc}"}


# ── Placing props and stepping physics ───────────────────────────────────────


def _place_prop_handler(
    scene_id: str,
    prop: str,
    on: str = "",
    beside: str = "",
    inside: str = "",
    stack: Optional[list] = None,
    # Token or raw [x, y, z] world vector; a vector is the only way to say
    # "the robot's left", since the base frame has no token.
    direction: Any = "+x",
    position: Optional[list] = None,
    quat: Optional[list] = None,
    gap: str = "safe",
    settle: bool = True,
    face_base: bool = False,
    affordance_name: str = "",
    semantic_geom_name: str = "",
    semantic_point_local: Optional[list] = None,
) -> dict:
    """Place a prop with the primitives generated tasks use.

    Several ``stack`` supports make a saddle stack."""
    try:
        h = _MANAGER.get(scene_id)
        p = _resolve_prop(h.env, prop)
        selectors = sum(bool(value) for value in (
            affordance_name, semantic_geom_name,
            semantic_point_local is not None,
        ))
        if face_base and selectors > 1:
            return {"ok": False, "error": "face_base accepts exactly one of "
                    "affordance_name, semantic_geom_name, or "
                    "semantic_point_local"}
        if sum(1 for t in (on, beside, inside, stack) if t) > 1:
            return {"ok": False,
                    "error": "pass only one of on=, beside=, inside=, "
                             "stack="}
        if quat is not None and (beside or inside or stack):
            return {"ok": False,
                    "error": "quat was NOT applied: beside=/inside=/stack= "
                             "choose their own orientation; pass quat with "
                             "on= or alone (set_pose), then place"}
        if stack:
            sups = [_resolve_prop(h.env, s) for s in stack]
            # Free function, so non-MeasuredProp frameworks work too.
            from robocommons.core.placement_ops.arrange_rel import stack_on
            stack_on(p, sups if len(sups) > 1 else sups[0],
                     gap=gap, settle=settle)
            action = f"stack_on({stack})"
        elif inside:
            container = _resolve_prop(h.env, inside)
            # A closed container raises with an open-first hint, returned as the error.
            in_kw: Dict[str, Any] = {"settle": settle}
            if position is not None:
                in_kw["position"] = position[:2]
            p.place_inside(container, **in_kw)
            action = f"place_inside({inside})"
        elif on:
            surface = _resolve_prop(h.env, on)
            kwargs: Dict[str, Any] = {"gap": gap, "settle": settle}
            if position is not None:
                kwargs["position"] = position
            if quat is not None:
                kwargs["quat"] = [float(v) for v in quat]
            p.place_on(surface, **kwargs)
            action = f"place_on({on})"
        elif beside:
            ref = _resolve_prop(h.env, beside)
            p.place_beside(ref, direction, gap=gap, settle=settle)
            action = f"place_beside({beside}, {direction})"
        elif position is not None or quat is not None:
            import numpy as np
            kw: Dict[str, Any] = {
                # set_pose defaults position to the origin; keep the live one.
                "position": np.asarray(
                    position if position is not None
                    else p.body.get_position(), dtype=float),
            }
            if quat is not None:
                kw["quat"] = np.asarray(quat, dtype=float)
            p.set_pose(**kw)
            if settle and hasattr(p, "settle_until_static"):
                p.settle_until_static()
            action = "set_pose"
        elif face_base:
            action = "orient_in_place"
        else:
            return {"ok": False,
                    "error": "pass on=, beside=, position=[x,y,z], "
                             "quat=[w,x,y,z], or face_base=true"}
        facing = None
        if face_base:
            # Yaw so the declared affordance faces the base; gates re-judge.
            from robocommons.core.placement_ops import (affordance_faces_base,
                                                   orient_affordance_to_base)
            import math as _math
            _dy = orient_affordance_to_base(
                p, affordance_name=affordance_name,
                semantic_geom_name=semantic_geom_name,
                semantic_point_local=semantic_point_local,
                settle=bool(settle))
            facing = affordance_faces_base(
                p, affordance_name=affordance_name,
                semantic_geom_name=semantic_geom_name,
                semantic_point_local=semantic_point_local)
            action += f" + face_base(yaw {_math.degrees(_dy):+.1f}deg)"
        adv = {}
        with suppress(Exception):
            from robocommons.core.placement_ops._shared import t0_contact_offenders
            allowed = tuple(
                x for x in (getattr(p, "_support_surface", None),)
                if x is not None)
            # Advisory: place_on never rejects, so report t0 penetration as
            # {partner_body: depth_m}, {} when clean.
            # Deepest pair only; list every pair if a lane needs it.
            off = t0_contact_offenders([p], allowed_bodies=allowed)
            o = getattr(p, "_t0_offense", None) if off else None
            adv["t0_penetration_m"] = (
                {str(o[1]): round(float(o[2]), 4)} if o
                else ({"unnamed": RESTING_TOL} if off else {}))
        return {
            "ok": facing is not False, "action": action,
            "prop": _prop_state(prop, p), **adv,
            **({"affordance_faces_base": facing}
               if facing is not None else {}),
            **({"error": "Requested facing condition is false after placement/settle; "
                         "inspect the selected part and robot base before retrying. "
                         "The scene retains the measured attempted pose."}
               if facing is False else {}),
        }
    except Exception as exc:
        err = f"{type(exc).__name__}: {exc}"
        # The error is where the author looks first, so name the specialist here.
        from robocommons.core.env import role_agents_enabled
        if role_agents_enabled():
            err += (" — spawn the spatial-feasibility-researcher (Agent "
                    "tool) with these measured numbers before retrying.")
        return {"ok": False, "error": err}


def _sample_placements_handler(
    scene_id: str,
    prop: str,
    relation: str,
    targets: Optional[list] = None,
    n: int = 8,
    constraints: Optional[dict] = None,
    seed: Optional[int] = None,
) -> dict:
    """Rank up to ``n`` candidate seats for ``prop``; the prop's pose is restored.

    Oversamples 4n candidates and returns the best n. Costs are metres, 0 best:
    collision_depth (t0 penetration), reach_deficit (distance outside the arm's
    measured reach disk or vertical band; None if unmeasured) and
    support_overhang (footprint beyond the region edge). ``view_blocked`` is
    advisory and never ranked. A row is satisfying when every cost is 0, or
    within its bound in ``constraints`` ({cost_name: max_value}). Rows are
    returned even when none satisfies."""
    import numpy as np
    evidence = {}
    try:
        h = _MANAGER.get(scene_id)
        env = h.env
        p = _resolve_prop(env, prop)
        tlist = [_resolve_prop(env, t) for t in (targets or [])]
        if not tlist:
            return {"ok": False,
                    "error": "targets=[...] required (support/reference "
                             "prop name(s); stack accepts several)"}
        rel = str(relation)
        if rel not in ("on", "beside", "stack", "inside"):
            return {"ok": False,
                    "error": "relation must be on|beside|stack|inside"}
        cons = {k: float(v) for k, v in (constraints or {}).items()}
        unknown = set(cons) - {"collision_depth", "reach_deficit", "support_overhang"}
        if unknown or not all(np.isfinite(v) for v in cons.values()):
            return {"ok": False, "error": f"Unknown or non-finite cost bounds: {constraints}"}
        try:
            ctx = _ctx_of(env)
        except Exception:
            ctx = env  # native/fake contexts can supply the same placement protocol
        nn = max(1, min(int(n), 32))
        from robocommons.core import control
        from robocommons.core.placement_ops._shared import (_raw_handles_of,
                                                       t0_contact_offenders)
        # prop world half-extents (fallback: footprint circle)
        hx = hy = float(getattr(p, "footprint_radius", 0.05) or 0.05)
        hz = float(getattr(p, "footprint_radius_z", 0.02) or 0.02)
        with suppress(Exception):
            mn, mx = p._aabb()
            hx = (float(mx[0]) - float(mn[0])) / 2.0
            hy = (float(mx[1]) - float(mn[1])) / 2.0
            hz = (float(mx[2]) - float(mn[2])) / 2.0
        try:
            seat_off = float(p._seat_offset_z())
        except Exception:
            seat_off = hz
        # Region and seat plane per relation.
        mouth = None
        if rel == "inside":
            # The interior region; the exterior one would seat on a closed
            # container's roof. Only SceneContext has the plural resolver.
            from robocommons.core.scene_context import SceneContext
            _cm, _cd, _ = _raw_handles_of(tlist[0])
            region = SceneContext(_cm, _cd)._resolve_placement_regions(
                tlist[0], interior=True, evidence=evidence)[0]
            from robocommons.core.cavity import interior_cavity_of
            provenance = {}
            cav = interior_cavity_of(tlist[0], provenance=provenance)
            evidence["original_cavity"] = cav
            # place_inside refuses a sealed cavity, so its rows must not come
            # back cost-free. Same cavity and clearance helpers as place_inside,
            # so sampler and verb agree.
            from robocommons.core.cavity import (apertured_cavity,
                                            prop_aperture_extents)
            aperture_extents = prop_aperture_extents(p)
            evidence["prop_aperture_extents_m"] = aperture_extents
            m0, d0, b0 = _raw_handles_of(tlist[0])
            if m0 is not None and d0 is not None and b0 >= 0:
                eff, mouth = apertured_cavity(
                    m0, d0, b0, cav, aperture_extents,
                    exclude_body=int(_raw_handles_of(p)[2]), provenance=provenance)
                if eff is not cav:
                    # Adopted child: the resolver measured the parent, so use
                    # the child cavity's XY box.
                    c2 = [float(v) for v in eff["center"]]
                    h2 = [float(v) for v in eff["half_extents"]]
                    region = ((c2[0] - h2[0], c2[0] + h2[0]),
                              (c2[1] - h2[1], c2[1] + h2[1]))
                    cav = eff
            evidence.update(cavity_provenance=_cavity_provenance(m0, provenance, data=d0),
                            selected_cavity=cav, mouth=mouth)
            top_z = float(cav["center"][2]) - float(cav["half_extents"][2])
        elif rel == "on":
            region = ctx._resolve_placement_region(tlist[0])
            top_z = float(ctx._resolve_surface_top_z(tlist[0], [p]))
        elif rel == "stack":
            aabbs = []
            for s in tlist:
                m0, d0, b0 = _raw_handles_of(s)
                ab = (control.body_world_aabb(m0, d0, b0)
                      if m0 is not None and b0 >= 0 else None)
                if ab is None:
                    return {"ok": False,
                            "error": f"no measurable AABB for a stack "
                                     f"support in {targets!r}"}
                aabbs.append(ab)
            region = ((min(float(a[0][0]) for a in aabbs),
                       max(float(a[1][0]) for a in aabbs)),
                      (min(float(a[0][1]) for a in aabbs),
                       max(float(a[1][1]) for a in aabbs)))
            top_z = max(float(a[1][2]) for a in aabbs)
        else:  # beside — rect one prop-width around the reference
            m0, d0, b0 = _raw_handles_of(tlist[0])
            ab = (control.body_world_aabb(m0, d0, b0)
                  if m0 is not None and b0 >= 0 else None)
            if ab is None:
                return {"ok": False,
                        "error": f"no measurable AABB for {targets[0]!r}"}
            region = ((float(ab[0][0]) - 2.0 * hx, float(ab[1][0]) + 2.0 * hx),
                      (float(ab[0][1]) - 2.0 * hy, float(ab[1][1]) + 2.0 * hy))
            top_z = float(ab[0][2])  # the reference's own resting plane
        (rx0, rx1), (ry0, ry1) = region
        rx0, rx1 = min(float(rx0), float(rx1)), max(float(rx0), float(rx1))
        ry0, ry1 = min(float(ry0), float(ry1)), max(float(ry0), float(ry1))
        region = ((rx0, rx1), (ry0, ry1))  # the sampler insets per footprint
        # Candidates come from sample_placement_poses, the sampler the emitted
        # layout replays, seeded from env.np_random, so seats are reproducible.
        seat_z = top_z + float(getattr(p, "footprint_radius_z", 0.0)
                               or seat_off) + 0.005
        try:
            br = ctx._reach_base_and_radius()
        except Exception:
            br = None
        # The reach disk has no z term; the vertical band margin catches seats
        # above or below the arm.
        vmargin = None
        try:
            band = ctx._reach_vertical_band()
            if band is not None:
                vmargin = min(seat_z - float(band[0]), float(band[1]) - seat_z)
        except Exception:
            vmargin = None
        evidence.update(
            sampling_region=region, seat_z=seat_z,
            prop_half_extents_m=[hx, hy, hz],
            scoring_reach_base_xy_radius=br,
            scoring_vertical_band_m=band if vmargin is not None else None,
            scope="Current pose, opening, stance and sampled region only. FK reach envelope is not point IK or a collision-free transport path.",
        )
        basis = None
        try:
            cam = getattr(ctx, "_rig_cam", None)
            if cam:
                m0, d0, _ = _raw_handles_of(p)
                basis = control.camera_basis(m0, d0, cam)
        except Exception:
            basis = None
        from robocommons.core.framework import robocommons_stash
        rng = (np.random.default_rng(seed) if seed is not None
               else robocommons_stash(env, "np_random"))
        pr = (np.asarray(p.body.get_position(), float).copy(),
              np.asarray(p.body.get_quaternion(), float).copy())
        rows = []

        def _cost(_p, xyz):
            """accept_fn: t0 cost at the candidate; records the row."""
            x, y, z = (float(v) for v in xyz)
            p.set_pose(position=np.array([x, y, z]), quat=pr[1])
            off = t0_contact_offenders([p], allowed_bodies=tuple(tlist))
            p.set_pose(position=pr[0], quat=pr[1])
            depth = 0.0
            if off:
                o = getattr(p, "_t0_offense", None)
                # unnamed offense still counts one solver margin deep
                depth = abs(float(o[2])) if o else RESTING_TOL
            reach = None
            if br is not None:
                bx, by, rr = br
                reach = float(rr) - float(np.hypot(x - bx, y - by))
                if vmargin is not None:
                    reach = min(reach, vmargin)
            overhang = max(0.0, (x + hx) - rx1, rx0 - (x - hx),
                           (y + hy) - ry1, ry0 - (y - hy))
            view_blocked = None
            if basis is not None:
                view_blocked = not control.point_in_frustum(
                    basis, (x, y, z))
            costs = {
                "collision_depth": depth,
                "reach_deficit": max(0.0, -reach) if reach is not None else None,
                "support_overhang": overhang,
            }
            rows.append({
                "pose": [x, y, z],
                "quat": [float(v) for v in pr[1]],
                "costs": costs,
                "total_cost": float(sum(v for v in costs.values() if v is not None)),
                "reach_margin": reach,
                "view_blocked": view_blocked,
            })
            return rows[-1]["total_cost"]

        # Duck-typed context for the sampler: this relation's region and seat
        # plane, with the ctx's reach, camera and rng.
        from types import SimpleNamespace
        from robocommons.core.placement_sampling import (PlacementSamplingError,
                                                    sample_placement_poses)
        seat = SimpleNamespace(
            model=getattr(ctx, "model", None), data=getattr(ctx, "data", None),
            _rig_cam=getattr(ctx, "_rig_cam", None), np_random=rng,
            _reach_base_and_radius=getattr(ctx, "_reach_base_and_radius",
                                           None),
            _resolve_placement_region=lambda s: region,
            _resolve_surface_top_z=lambda s, ps: top_z)
        try:
            # Each call pools up to 8 accepted candidates; stop at 4N rows.
            for _ in range(4 * nn):
                if len(rows) >= 4 * nn:
                    break
                try:
                    sample_placement_poses(seat, tlist[0], [p], region=region,
                                           rng=rng, accept_fn=_cost)
                except (PlacementSamplingError, ValueError):
                    if not rows:
                        raise
                    break
        finally:
            p.set_pose(position=pr[0], quat=pr[1])
        for row in rows:
            bounds = cons or {k: 0.0 for k in row["costs"]}
            verd = {k: (row["costs"][k] <= v if row["costs"][k] is not None else None)
                    for k, v in bounds.items()}
            row["constraints"] = verd
            row["satisfying"] = (False if False in verd.values() else
                                 None if None in verd.values() else True)
            # A sealed aperture vetoes the row whatever constraints were named.
            if mouth is not None and not mouth:
                row["satisfying"] = False
        rows.sort(key=lambda r: (not r["satisfying"], r["total_cost"]))
        out = {"ok": True, "relation": rel, "prop": prop,
               "targets": list(targets or []), "seat_z": seat_z,
               "region": [[rx0, rx1], [ry0, ry1]],
               "rows": rows[:nn], "placement_evidence": evidence}
        if mouth is not None:
            out["mouth"] = list(mouth)  # [] ⇒ sealed; open the joint first
        return out
    except Exception as exc:
        return {"ok": False, "error": f"{type(exc).__name__}: {exc}",
                "placement_evidence": evidence}


def _step_physics_handler(scene_id: str, n_steps: int = 10) -> dict:
    try:
        h = _MANAGER.get(scene_id)
        n_steps = max(1, min(int(n_steps), 5000))
        from robocommons.core.framework import active_framework
        fw = active_framework()
        try:
            fw.step_physics(h.env, n_steps)
        except NotImplementedError:
            # No native step: step the raw (MjModel, MjData).
            from robocommons.core.control import step_raw
            from robocommons.core.measured_prop import _raw_model, _raw_data
            step_raw(_raw_model(fw, h.env), _raw_data(fw, h.env), n_steps)
        return {"ok": True, "steps": n_steps}
    except Exception as exc:
        return {"ok": False, "error": f"{type(exc).__name__}: {exc}"}


def _settle_handler(
    scene_id: str, max_steps: int = 0, strict: bool = False,
) -> dict:
    try:
        h = _MANAGER.get(scene_id)
        from robocommons.core.framework import active_framework
        fw = active_framework()
        try:
            res = fw.settle(h.env, max_steps=int(max_steps), strict=bool(strict))
        except NotImplementedError:
            # No native settle: settle the raw (MjModel, MjData).
            from robocommons.core.control import settle_raw
            from robocommons.core.measured_prop import _raw_model, _raw_data
            res = settle_raw(_raw_model(fw, h.env), _raw_data(fw, h.env),
                             max_steps=int(max_steps) or 500)
        steps = res["settle_steps"]
        converged = res.get("converged")  # None: the native settle does not measure convergence (LIBERO)
        props = {
            n: _prop_state(n, p) for n, p in _iter_props(h.env).items()
        }
        # Keep the full integration state on the handle so the settled scene
        # can be restored exactly. Best-effort: never fails the settle.
        keyframe_captured = False
        keyframe_size = 0
        with suppress(Exception):
            # Optional descriptor member.
            from robocommons.core.framework import active_framework
            _cap = getattr(active_framework(), "capture_integration_state", None)
            if callable(_cap):
                kf = _cap(h.env)
                h.keyframe = kf
                h.keyframe_at = time.time()
                keyframe_captured = True
                keyframe_size = int(kf.size)
        return {
            "ok": True, "settle_steps": steps, "converged": converged,
            "settle_evidence": res.get("settle_evidence"),
            **({"memo": res["memo"]} if "memo" in res else {}),
            "past_n": res.get("past_n"), "props": props,
            "keyframe_captured": keyframe_captured,
            "keyframe_size": keyframe_size,
        }
    except Exception as exc:
        return {"ok": False, "error": f"{type(exc).__name__}: {exc}"}


def _check_collision_handler(
    scene_id: str, prop_a: str, prop_b: str,
) -> dict:
    try:
        h = _MANAGER.get(scene_id)
        a = _resolve_prop(h.env, prop_a)
        b = _resolve_prop(h.env, prop_b)
        return {
            "ok": True,
            "colliding": bool(a.is_colliding(b)),
            "prop_a": prop_a, "prop_b": prop_b,
        }
    except Exception as exc:
        return {"ok": False, "error": f"{type(exc).__name__}: {exc}"}


# ── Success checks and prop behavior ─────────────────────────────────────────


def _eval_success_handler(scene_id: str) -> dict:
    try:
        h = _MANAGER.get(scene_id)
        from robocommons.validation.success_traceability import evaluate_success_with_trace
        success, checks = evaluate_success_with_trace(
            h.env, getattr(h.env, success_entrypoint()))
        return {"ok": True, "success": success, "checks": checks}
    except Exception as exc:
        return {"ok": False, "error": f"{type(exc).__name__}: {exc}"}


def _exercise_method_handler(
    scene_id: str,
    prop: str,
    method: str,
    kwargs_grid: list = None,
) -> dict:
    """Call a public prop method once per grid cell and return the results.

    Each cell is {"args": [...], "kwargs": {...}} or a plain dict of kwargs; an
    empty grid makes one zero-argument call. At most 12 cells run. Private
    methods are rejected.
    """
    # Greppable marker that the agent researched a method, for every provider.
    import sys as _sys
    print(
        f"[auto_research][exercise] scene={scene_id} prop={prop} "
        f"method={method} cells={len(kwargs_grid or [])}",
        file=_sys.stderr, flush=True,
    )
    try:
        if method.startswith("_"):
            return {"ok": False,
                    "error": "private methods are not exercisable"}
        h = _MANAGER.get(scene_id)
        p = _resolve_prop(h.env, prop)
        fn = getattr(p, method, None)
        _via = None
        if not callable(fn) and method == "set_state":
            # An articulated asset without set_state is driven through the
            # measured twin; tool descriptions tell the author to call this.
            from robocommons.core.measured_prop import MeasuredProp
            from robocommons.core.placement_ops import _raw_handles_of
            _m, _d, _b = _raw_handles_of(p)
            if _m is not None and _b >= 0:
                fn, _via = MeasuredProp(_m, _d, _b).set_state, "measured_twin"
        if not callable(fn):
            return {"ok": False,
                    "error": f"{prop} has no callable method {method!r}"}
        from robocommons.assets.research.probe_runner import _render_value
        grid = list(kwargs_grid or [{}])[:12]
        cells = []
        for cell in grid:
            if isinstance(cell, dict) and (
                "args" in cell or "kwargs" in cell
            ):
                args = list(cell.get("args", []))
                kwargs = dict(cell.get("kwargs", {}))
            elif isinstance(cell, dict):
                args, kwargs = [], dict(cell)
            else:
                args, kwargs = [cell], {}
            try:
                result = fn(*args, **kwargs)
                out = {
                    "args": _render_value(args),
                    "kwargs": _render_value(kwargs),
                    "ok": True,
                    "value": _render_value(result),
                }
                if _via:
                    out["via"] = _via
                # set_state returns None, so include the joint readback.
                js = _measured_joint_state(p)
                if js:
                    out["joint_state_after"] = js
                cells.append(out)
            except Exception as exc:
                out = {
                    "args": _render_value(args),
                    "kwargs": _render_value(kwargs),
                    "ok": False,
                    "error": f"{type(exc).__name__}: {exc}",
                }
                if method == "set_state":
                    # Framework set_state rejects bare joint names (compiled
                    # names are parent-prefixed); retry through the measured
                    # twin, which matches suffixes. If that fails too, the
                    # original error cell stands.
                    with suppress(Exception):
                        from robocommons.core.measured_prop import MeasuredProp
                        from robocommons.core.placement_ops import _raw_handles_of
                        m, d, bid = _raw_handles_of(p)
                        if m is not None and bid >= 0:
                            MeasuredProp(m, d, bid).set_state(*args, **kwargs)
                            out = {
                                "args": _render_value(args),
                                "kwargs": _render_value(kwargs),
                                "ok": True,
                                "via": "measured_twin",
                                "value": None,
                            }
                            js = _measured_joint_state(p)
                            if js:
                                out["joint_state_after"] = js
                cells.append(out)
        # Cache successful cells so the next probe of this asset is
        # pre-answered. Best-effort.
        if any(c.get("ok") for c in cells if isinstance(c, dict)):
            with suppress(Exception):
                from robocommons.assets.research.probe_runner import promote_agent_cells
                promote_agent_cells(type(p), method, cells)
        _mcp = mcp_tool_prefix()
        return {"ok": True, "prop": prop, "method": method, "cells": cells,
                "next_steps": (
                    f"{_mcp}mujoco_settle then {_mcp}mujoco_scene_state to "
                    f"observe physical consequences; "
                    f"{_mcp}mujoco_render_snapshot for visual verification."
                )}
    except Exception as exc:
        return {"ok": False, "error": f"{type(exc).__name__}: {exc}"}


def _classify_prop_role_handler(scene_id: str, prop: str) -> dict:
    """Classify a prop as fixed or dynamic without changing the live scene.

    Uses its body-to-world chain, or a gravity probe on copied data."""
    import sys as _sys
    print(
        f"[auto_research][classify_role] scene={scene_id} prop={prop}",
        file=_sys.stderr, flush=True,
    )
    try:
        h = _MANAGER.get(scene_id)
        p = _resolve_prop(h.env, prop)
        from robocommons.core.placement_ops import _raw_handles_of
        from robocommons.core.stability import classify_physics_role
        facts = classify_physics_role(*_raw_handles_of(p))
        return {
            "ok": True,
            "prop": prop,
            **facts,
            "grounding": (
                "Base fell in a native copied-data probe; verify the intended placement and runtime separately."
                if facts["physics_role"] == "kinematic_dynamic"
                else "Base has a fixed body-to-world chain; no drop probe was run."
            ),
        }
    except Exception as exc:
        return {"ok": False, "error": f"{type(exc).__name__}: {exc}"}


# ── Reach measurement ────────────────────────────────────────────────────────


def _mechanical_reach_report(env, model, data, robot_body, required_assets=()):
    """Reach report shared by the initial and goal checks (position IK only)."""
    from robocommons.core.reachability import mechanical_reach_failures

    rows = _interactables_reach(env, model, data, robot_body, required_assets,
                               include_interactions=False)
    return {"reachability_mode": "native_points",
            "interactables": rows,
            "reach_applicable": any(point.get("applicable") is not False for row in rows
                                    for point in [row.get("centroid") or {}, *row.get("joint_targets", [])]),
            "infeasible": mechanical_reach_failures(rows),
            "workspaces": _surfaces_reach(env, model, data, robot_body),
            "reach_scope": "Sampleable movable-prop centroids and explicitly bound native joint geoms. "
                           "Whole-fixture centroids excluded. "
                           "Grasp, part access and motion are unverified."}


def _interactables_reach(
    env, m, d, rbid: int, required_fixture_aliases=(), *, include_interactions=True,
) -> list:
    """Reach measurements for each prop and its parts, marking required interactions.

    ``include_interactions=False`` (mechanical callers) measures only centroids
    and required joint targets and raises on failure; otherwise affordance
    points, sites and grasps are measured too and a failure returns []. A
    failed finite search never proves an interaction impossible.
    """
    import math

    import mujoco
    out = []
    try:
        from robocommons.core.control import (
            affordance_points, selected_affordance_point)
        from robocommons.core.framework import active_framework, robocommons_stash
        from robocommons.core.scene_assembly import _workspace_anchor_boxes
        als = dict(getattr(getattr(env, "object_manager", None),
                           "_aliases", None) or {})
        if not als:
            # Reuse native prop discovery for attribute-based frameworks.
            from robocommons.core.placement_ops._shared import _raw_handles_of
            for name, prop in _iter_props(env).items():
                _, _, bid = _raw_handles_of(prop)
                if bid > 0:
                    als[name] = mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_BODY, bid)
        fixn = {n for n, _, _ in (_workspace_anchor_boxes(env) or [])}
        reach = (robocommons_stash(env, "_robocommons_reach") or {}).get(
            "horizontal_m")
        bx, by = float(d.xpos[rbid][0]), float(d.xpos[rbid][1])
        fw = active_framework()
        ikfn = getattr(fw, "ik_feasible", None)
        # Visibility is re-measured on the live scene: the attach-time audit
        # predates the layout, so a reachable prop can still be out of view.
        _rig_cam = (robocommons_stash(env, "_robocommons_rig_view") or {}).get(
            "camera")
        required = {}
        for item in required_fixture_aliases or ():
            if isinstance(item, dict) and item.get("prop"):
                selector = {
                    key: str(item[key]) for key in (
                        "affordance_name", "semantic_geom_name")
                    if item.get(key)
                }
                group = required.setdefault(str(item["prop"]), [])
                if selector not in group:
                    group.append(selector)
            elif item:
                required.setdefault(str(item), []).append({})
        # Accept canonical body names too, so a native target without an alias
        # is not reported missing.
        for name in required:
            if name not in als and mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, name) > 0:
                als[name] = name
        for word, body in sorted(als.items()):
            b = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, str(body))
            if b < 0:
                if not include_interactions:
                    out.append({"name": word, "centroid": {
                        "ik_feasible": None, "reason": "Asset body binding missing"}})
                continue
            if include_interactions and str(body) in fixn and word not in required:
                continue
            from robocommons.core.reachability import measure_centroid_reach
            centroid = measure_centroid_reach(env, m, d, rbid, b)
            if not include_interactions:
                from robocommons.core.reachability import measure_joint_reach
                joints = [measure_joint_reach(env, m, d, rbid, b, selector, required=True)
                          for selector in required.get(word, []) if selector]
                out.append({"name": word, "body": str(body), "centroid": centroid,
                            "joint_targets": joints, "points": [centroid, *joints],
                            "feasible": centroid["ik_feasible"]})
                continue
            pts = affordance_points(m, d, b)
            _root_xyz = pts[0][1]
            rows = []
            for pname, xyz, _mvb in pts:
                dist = math.hypot(xyz[0] - bx, xyz[1] - by)
                # pos and outward (root-to-point XY direction) let the author
                # yaw the prop so this affordance faces the base.
                pr = {"name": pname, "dist": round(dist, 3),
                      "pos": [round(float(v), 4) for v in xyz]}
                _off = (float(xyz[0]) - float(_root_xyz[0]),
                        float(xyz[1]) - float(_root_xyz[1]))
                _on = math.hypot(_off[0], _off[1])
                if pname != "root" and _on > 1e-3:
                    pr["outward"] = [round(_off[0] / _on, 3),
                                     round(_off[1] / _on, 3)]
                if reach:
                    # Same reach disk as the sampler, with a point footprint.
                    from robocommons.core.placement_ops._shared import \
                        reach_disk_radius
                    pr["within_reach"] = bool(
                        dist <= reach_disk_radius(reach, 0.0))
                if callable(ikfn):
                    with suppress(Exception):
                        v = ikfn(env, xyz)
                        if v is not None:
                            pr["ik_feasible"] = bool(v)
                # Measure each articulated point without declaring that the
                # task requires operating it. Selection below owns that scope.
                if pname != "root":
                    with suppress(Exception):
                        from robocommons.core.control import grasp_feasible
                        # Only the moving part may be touched; the rest of the
                        # prop is an obstacle.
                        _pgv = grasp_feasible(m, d, int(rbid), int(b),
                                              point=xyz,
                                              collision_scope_body_id=_mvb)
                        if _pgv is not None:
                            pr["grasp_feasible"] = bool(_pgv)
                rows.append(pr)
            root = rows[0]
            # Native site landmarks stay advisory unless explicitly selected.
            with suppress(Exception):
                import mujoco as _mj

                from robocommons.core.control import (_subtree_body_ids,
                                                 grasp_feasible,
                                                 is_grasp_site)
                _sub = set(int(x) for x in _subtree_body_ids(m, int(b)))
                for _si in range(int(m.nsite)):
                    if int(m.site_bodyid[_si]) not in _sub:
                        continue
                    _sn = _mj.mj_id2name(m, _mj.mjtObj.mjOBJ_SITE, _si)
                    if not _sn:
                        continue
                    _sxyz = [float(v) for v in d.site_xpos[_si]]
                    _sr = {"name": _sn, "source": "site", "advisory": True,
                           "pos": [round(v, 4) for v in _sxyz],
                           "dist": round(math.hypot(_sxyz[0] - bx,
                                                    _sxyz[1] - by), 3)}
                    _soff = (_sxyz[0] - float(_root_xyz[0]),
                             _sxyz[1] - float(_root_xyz[1]))
                    _son = math.hypot(_soff[0], _soff[1])
                    if _son > 1e-3:
                        _sr["outward"] = [round(_soff[0] / _son, 3),
                                          round(_soff[1] / _son, 3)]
                    if is_grasp_site(_sn):
                        with suppress(Exception):
                            _sgv = grasp_feasible(
                                m, d, int(rbid), int(b), point=_sxyz,
                                collision_scope_body_id=int(
                                    m.site_bodyid[_si]))
                            if _sgv is not None:
                                _sr["grasp_feasible"] = bool(_sgv)
                                if _sgv is False:
                                    _sr["teach"] = (
                                        "grasp site '%s' at (%.3f, %.3f, "
                                        "%.3f): none of the 9 SE(3) "
                                        "approaches (down + 4 side + 4 "
                                        "diagonal) solves a collision-free "
                                        "pregrasp+grasp in this configuration; "
                                        "this diagnostic neither requires "
                                        "operating the part nor proves that "
                                        "other approaches are impossible"
                                        % (_sn, _sxyz[0], _sxyz[1],
                                           _sxyz[2]))
                    rows.append(_sr)
            # A declared interaction scopes outer-loop evidence to its selected
            # part. It never changes the independent mechanical centroid verdict.
            _targets = required.get(word) or []
            for _target in _targets:
                if len(_target) != 1:
                    continue  # preserved below as an unresolved requirement
                _selector_kind, _selector_name = next(iter(_target.items()))
                try:
                    resolved = selected_affordance_point(m, d, int(b), **_target)
                except Exception:
                    resolved = None
                if resolved is not None:
                    _xyz, _scope_body, _source = resolved
                    _selected = next((p for p in rows
                        if p.get("name") == _selector_name
                        and (p.get("source") == "geom") == (_source == "geom")), None)
                    if _selected is None:
                        _selected = {"name": _selector_name, "source": _source,
                                     "pos": [round(float(v), 4) for v in _xyz]}
                        rows.append(_selected)
                    _xyz = [float(v) for v in _selected["pos"]]
                    _dist = math.hypot(_xyz[0] - bx, _xyz[1] - by)
                    _selected["dist"] = round(_dist, 3)
                    if reach:
                        from robocommons.core.placement_ops._shared import \
                            reach_disk_radius
                        _selected["within_reach"] = bool(
                            _dist <= reach_disk_radius(reach, 0.0))
                    if callable(ikfn):
                        with suppress(Exception):
                            _iv = ikfn(env, _xyz)
                            if _iv is not None:
                                _selected["ik_feasible"] = bool(_iv)
                    with suppress(Exception):
                        from robocommons.core.control import grasp_feasible
                        _gv = grasp_feasible(
                            m, d, int(rbid), int(b), point=_xyz,
                            collision_scope_body_id=(_scope_body
                                                     if _scope_body is not None
                                                     else int(b)),
                        )
                        if _gv is not None:
                            _selected["grasp_feasible"] = bool(_gv)
                    _selected.pop("advisory", None)
                    _selected["required_interaction"] = True
                    _selected["interaction_selector"] = dict(_target)
            row = {"name": word, "body": str(body), "centroid": centroid,
                   "dist_from_base_m": root["dist"],
                   "points": rows}
            with suppress(AttributeError, TypeError, ValueError):
                _obj = getattr(env, word)
                _surface = getattr(_obj, "_support_surface", None)
                _surface_body = int(getattr(_surface, "body_id"))
                _surface_name = mujoco.mj_id2name(
                    m, mujoco.mjtObj.mjOBJ_BODY, _surface_body)
                if _surface_name:
                    _body_to_alias = {str(v): str(k) for k, v in als.items()}
                    row["support_surface"] = _body_to_alias.get(
                        str(_surface_name), str(_surface_name))
            if word in required:
                row["required_interaction"] = True
                row["interaction_selectors"] = _targets
                if len(_targets) == 1 and _targets[0]:
                    row["interaction_selector"] = _targets[0]
            for point in rows:
                if point.get("name") != "root" and not point.get("required_interaction"):
                    point["advisory"] = True
            # The rollup follows the same task scope as the token producer;
            # all per-point measurements remain available for investigation.
            row["feasible"] = centroid["ik_feasible"]
            row["interaction_advisories"] = interaction_reach_findings([row], include_grasp=True)
            # Advisory top-down grasp at the root (handles are pull-points);
            # never part of the feasible rollup.
            if not _targets:
                with suppress(Exception):
                    from robocommons.core.control import grasp_feasible
                    _gv = grasp_feasible(m, d, int(rbid), int(b))
                    if _gv is not None:
                        row["grasp_feasible"] = bool(_gv)
            if _rig_cam:
                with suppress(Exception):
                    from robocommons.core.control import _subtree_body_ids
                    from robocommons.core.scene_assembly import rig_visibility
                    _vf = rig_visibility(
                        m, d, str(_rig_cam),
                        [int(_sb) for _sb in _subtree_body_ids(m, int(b))])
                    if _vf is not None:
                        row["rig_visibility"] = round(float(_vf), 4)
            if "within_reach" in root:
                row["within_horizontal_reach"] = root["within_reach"]
            if "ik_feasible" in root:
                row["ik_feasible"] = root["ik_feasible"]
            out.append(row)
        seen = {row["name"] for row in out}
        for name, selectors in required.items():
            if name not in seen:
                if not include_interactions:
                    if not any(selectors):
                        continue
                    out.append({"name": name, "centroid": {"applicable": False},
                                "joint_targets": [{"name": next(iter(s.values()), "unspecified"),
                                    "ik_feasible": None, "reason": "Asset binding missing"}
                                    for s in selectors if s]})
                    continue
                out.append({"name": name, "points": [], "feasible": None,
                            "centroid": {"ik_feasible": None, "reason": "Asset binding missing"},
                            "required_interaction": True,
                            "interaction_selectors": selectors})
    except Exception as exc:
        # Log it: a silent [] would read as "nothing infeasible".
        print(f"[robot_state][telemetry] interactables_unmeasured=1 "
              f"reason={type(exc).__name__}: {exc}", file=sys.stderr)
        if not include_interactions:
            raise RuntimeError("Native centroid census failed") from exc
        return []
    return out


def _surfaces_reach(env, m, d, rbid: int) -> list:
    """Exterior top placement rectangles clipped to horizontal reach.

    Advisory candidate regions, not IK or collision-free motion; each row
    carries its scope because callers copy rows. Cavity goals use
    ``relation=inside`` instead. Returns [] when unmeasured.
    """
    import mujoco
    out = []
    try:
        from robocommons.core import control
        from robocommons.core.measured_prop import MeasuredProp
        from robocommons.core.scene_assembly import _workspace_anchor_boxes
        from robocommons.core.scene_context import SceneContext
        try:
            ctx = _ctx_of(env)  # same reach as the emitted layout
        except Exception:
            ctx = SceneContext(m, d)
        br = ctx._reach_base_and_radius()
        if br is None:
            return []  # no single fixed base → reach is undefined here
        bx, by, reach = br
        als = dict(getattr(getattr(env, "object_manager", None),
                           "_aliases", None) or {})
        body_to_alias = {str(v): k for k, v in als.items()}

        def _area(r):
            return (r[0][1] - r[0][0]) * (r[1][1] - r[1][0])

        for name, _box, *_ in (_workspace_anchor_boxes(env) or []):
            b = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, str(name))
            if b < 0:
                continue
            surf = MeasuredProp(m, d, b, env=ctx)
            try:
                rects = list(ctx._resolve_placement_regions(surf))
            except Exception:
                rects = []
            reachable = [cr for r in rects
                         if (cr := control.reach_clamped_rect(
                             r, (bx, by), reach)) is not None]
            reachable.sort(key=_area, reverse=True)
            try:
                top_z = float(ctx._resolve_surface_top_z(surf))
            except (AttributeError, TypeError, ValueError):
                top_z = None
            row = {
                "name": body_to_alias.get(str(name), str(name)),
                "body": str(name),
                "scope": "exterior_top",
                "coordinate_frame": "world_xy",
                "surface_top_z_m": top_z,
                "method": "placement_rectangles_intersect_horizontal_reach",
                "limits": "Placement may fall back to surface bounds. Not cavity, "
                          "handle, IK, grasp or collision-free path evidence; "
                          "inside goals require interior placement and per-seat probes.",
                "has_reachable_region": bool(reachable),
                "reachable_area_m2": round(sum(_area(r) for r in reachable), 4),
            }
            if reachable:
                lr = reachable[0]
                row["largest_reachable_rect"] = {
                    "center": [round((lr[0][0] + lr[0][1]) / 2.0, 3),
                               round((lr[1][0] + lr[1][1]) / 2.0, 3)],
                    "size_m": [round(lr[0][1] - lr[0][0], 3),
                               round(lr[1][1] - lr[1][0], 3)],
                }
                # Top 3, not just the largest: a goal may fit better in a
                # smaller rect nearer an anchor.
                row["reachable_rects"] = [
                    {"center": [round((r0[0][0] + r0[0][1]) / 2.0, 3),
                                round((r0[1][0] + r0[1][1]) / 2.0, 3)],
                     "size_m": [round(r0[0][1] - r0[0][0], 3),
                                round(r0[1][1] - r0[1][0], 3)]}
                    for r0 in reachable[:3]
                ]
            out.append(row)
    except Exception:
        return []
    return out


def interaction_reach_findings(rows, include_grasp: bool = False) -> list:
    """Bounded native interaction findings for outer-loop investigation only.

    Select task-relevant parts without letting them replace the mechanical
    centroid target. Retain unresolved bindings and attempted grasp results;
    these are observations, not mechanical acceptance or global impossibility.
    """
    out = []
    for r in rows or []:
        name = r.get("name")
        points = list(r.get("points") or [])
        selectors = r.get("interaction_selectors")
        if selectors is None:
            selector = r.get("interaction_selector")
            selectors = [selector] if selector else []
        if selectors or r.get("required_interaction"):
            selected = []
            for selector in selectors or [{}]:
                label = next(iter(selector.values()), "unspecified")
                matches = [p for p in points if p.get("required_interaction")
                           and p.get("name") == label
                           and (p.get("interaction_selector", selector) == selector)]
                if len(selector) != 1 or not matches:
                    out.append("unverified_interaction_part:%s:%s" % (name, label))
                selected.extend(matches)
            points = selected
        else:
            points = [p for p in points if p.get("name") == "root"]
        for p in points:
            pn = p.get("name") or ""
            if p.get("source") == "site" and not p.get(
                    "required_interaction"):
                # An unselected landmark cannot impose an interaction.
                continue
            if (p.get("within_reach") is False
                    and p.get("ik_feasible") is False):
                out.append("infeasible:%s:%s" % (name, pn))
            elif (include_grasp and pn not in ("", "root") and "@" not in pn
                    and p.get("grasp_feasible") is False):
                out.append("infeasible:%s:%s" % (name, pn))
    return sorted(set(out))


# ── Prop lookup and state readout ────────────────────────────────────────────


def _resolve_prop(env, name: str):
    # Falls back to _iter_props (which includes donor-composed props), the same
    # list the KeyError reports, so any listed name resolves.
    if "[" not in name:
        prop = getattr(env, name, None)
        if _is_prop(prop):
            return prop
    props = _iter_props(env)
    prop = props.get(name)
    if prop is not None:
        return prop
    # _iter_props lists free bodies only; welded fixtures (doors, drawers, lids)
    # resolve through the raw-MuJoCo adapter.
    with suppress(Exception):
        from robocommons.core.framework import active_framework
        from robocommons.core.measured_prop import measured_prop_for
        try:
            context = _ctx_of(env)
        except Exception:
            context = None
        return measured_prop_for(active_framework(), env, name,
                                 context=context)
    raise KeyError(f"prop {name!r} not found; scene props: {sorted(props)}")


def _ctx_of(env):
    """The scene context read tools share with the emitted layout.

    Restores the two env alias lists ``raw_scene_context`` rebinds. Raises for
    an env without a raw MjModel."""
    from robocommons.core.framework import active_framework
    from robocommons.core.scene_context import raw_scene_context
    keep = {k: getattr(env, k, None)
            for k in ("_robocommons_stage_grasp", "_robocommons_declared_movables")}
    try:
        return raw_scene_context(active_framework(), env)
    finally:
        for k, v in keep.items():
            if v is not None:
                setattr(env, k, v)


def _prop_state(name: str, prop) -> dict:
    body = prop.body
    state = {
        "name": name,
        "class": type(prop).__name__,
        "pos": [float(v) for v in body.get_position()],
    }
    if hasattr(body, "get_quaternion"):
        with suppress(Exception):
            state["quat"] = [float(v) for v in body.get_quaternion()]
    for key in ("footprint_radius", "footprint_radius_z"):
        val = getattr(prop, key, None)
        if val is not None:
            with suppress(TypeError, ValueError):
                state[key] = float(val)
    if hasattr(prop, "is_static"):
        with suppress(Exception):
            state["is_static"] = bool(prop.is_static())
    # Settle verdict and contacts; fail-open because four tools share _prop_state.
    if hasattr(prop, "is_stably_settled"):
        with suppress(Exception):
            state["stably_settled"] = bool(prop.is_stably_settled())
    with suppress(Exception):
        from types import SimpleNamespace

        import numpy as np

        from robocommons.core import control, stability
        from robocommons.core.placement_ops._shared import _raw_handles_of
        m, d, bid = _raw_handles_of(prop)
        if m is not None and bid >= 0:
            state["settle_evidence"] = control.settle_evidence(d, int(bid))
            state["contacts"] = stability.contact_partners(
                SimpleNamespace(model=m, data=d),
                control.body_geom_ids(m, int(bid)))
            # AABB for elongated props, mass for stack order, qvel for creep.
            ab = control.body_world_aabb(m, d, int(bid))
            if ab is not None:
                state["aabb"] = [[float(v) for v in ab[0]],
                                 [float(v) for v in ab[1]]]
            state["mass"] = float(m.body_subtreemass[int(bid)])
            dof = control._free_dofadr(m, int(bid))
            if dof is not None:
                state["qvel_norm"] = float(
                    np.linalg.norm(d.qvel[dof:dof + 6]))
    # The asset XML names its parts; for class-less donors it is the only source.
    for _xk in ("xml_path", "_model_path", "model_path"):
        _xp = getattr(prop, _xk, None)
        if _xp:
            with suppress(Exception):
                state["xml_path"] = str(_xp)
            break
    # No per-face `parts` field: the visual/collision geom split differs per
    # asset, so any grouping rule misleads on some. Authors read `xml_path`.
    # Joint motion lives in qpos, not the body frame.
    js = _measured_joint_state(prop)
    if js:
        state["joint_state"] = js
    # Native-unit qpos and range per joint, for targets like "door at 45°".
    jd = _measured_joint_detail(prop)
    if jd:
        state["joints"] = jd
    return state


# ── Registration ─────────────────────────────────────────────────────────────


# Imported last so mujoco_scene_tooldefs can import the handlers above.
from robocommons.tools.mujoco_scene_tooldefs import register_mujoco_scene_tools


__all__ = [
    "SceneManager",
    "SceneHandle",
    "get_scene_manager",
    "register_mujoco_scene_tools",
]
