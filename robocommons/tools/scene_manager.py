"""Scene handles, the scene manager, and env-boot and prop-listing helpers for the scene tools.

The ``_MANAGER`` singleton, ``_resolve_prop``, ``_prop_state`` and the tool
handlers live in ``mujoco_scene_tools.py``, which imports these helpers.
"""
from __future__ import annotations

from contextlib import suppress
import importlib
import os
import shutil
import sys
import tempfile
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, Optional


# ===========================================================================
# Scene manager — scene_id → live env
# ===========================================================================


@dataclass
class SceneHandle:
    scene_id: str
    env: Any
    task_name: str
    source: str  # "code" | "module"
    created_at: float = field(default_factory=time.time)
    snapshot_count: int = 0
    spawn_key: str = ""  # dedup key (task_name + code/module signature)
    # Full mjSTATE_INTEGRATION of the last settled scene, so the committed
    # artifact can come from the live scene plus a bit-exact keyframe.
    keyframe: Any = None
    keyframe_at: float = 0.0


class SceneManager:
    """Holds live MuJoCo environments keyed by scene_id.

    Process-local; ``mujoco_scene_tools._MANAGER`` is the one instance.
    ``max_scenes`` bounds runaway agents."""

    def __init__(self, max_scenes: int = 8) -> None:
        self._scenes: Dict[str, SceneHandle] = {}
        self.max_scenes = max_scenes

    def add(self, handle: SceneHandle) -> None:
        if len(self._scenes) >= self.max_scenes:
            raise RuntimeError(
                f"scene limit reached ({self.max_scenes}); close a scene "
                f"first (open: {sorted(self._scenes)})"
            )
        self._scenes[handle.scene_id] = handle

    def find_by_key(self, spawn_key: str) -> Optional[SceneHandle]:
        """An open scene with the same ``spawn_key``, or None.

        Makes ``_spawn_scene_handler`` idempotent: an agent that repeats an
        identical spawn gets the same live scene back instead of opening new
        ones and spending its turn budget, however well it follows the
        spawn-once instruction."""
        if not spawn_key:
            return None
        for h in self._scenes.values():
            if h.spawn_key == spawn_key:
                return h
        return None

    def get(self, scene_id: str) -> SceneHandle:
        if scene_id not in self._scenes:
            raise KeyError(
                f"unknown scene_id {scene_id!r}; open scenes: "
                f"{sorted(self._scenes) or '(none)'}"
            )
        return self._scenes[scene_id]

    def close(self, scene_id: str) -> None:
        handle = self.get(scene_id)
        closer = getattr(handle.env, "close", None)
        if callable(closer):
            with suppress(Exception):
                closer()
        tmp_dir = getattr(type(handle.env), "_robocommons_scene_tmp_dir", None)
        if tmp_dir:
            shutil.rmtree(tmp_dir, ignore_errors=True)
        del self._scenes[scene_id]

    def list_ids(self) -> list:
        return sorted(self._scenes)


def _ensure_gl_enabled() -> None:
    # The validation sandbox and CLI author set MUJOCO_GL=disable/disabled; this
    # process must not inherit it or render_snapshot breaks.
    if os.environ.get("MUJOCO_GL", "").strip().lower() in ("disable", "disabled"):
        os.environ.pop("MUJOCO_GL", None)


def _instantiate_env(cls, resolution=(1200, 1200), workspace=None):
    # The same boot path the validator sandbox and snapshot rendering use.
    from robocommons.core.framework import instantiate_env_seeded
    return instantiate_env_seeded(cls, resolution=resolution,
                                  workspace=workspace)


def _load_class_from_code(code: str, task_name: str):
    from robocommons.core.task_runtime import load_task_class, write_task_source
    tmp_dir = Path(tempfile.mkdtemp(prefix="mujoco_scene_"))
    try:
        tmp_path = tmp_dir / f"{task_name}_scene.py"
        write_task_source(tmp_path, code)
        cls = load_task_class(tmp_path, task_name)
        cls._robocommons_scene_tmp_dir = str(tmp_dir)
        return cls
    except Exception:
        shutil.rmtree(tmp_dir, ignore_errors=True)
        raise


def _load_class_from_module(module_path: str, task_name: str):
    # Sessions often pass the .py file they just wrote; load it as a file.
    if module_path.endswith(".py") or os.path.isfile(module_path):
        from robocommons.core.task_runtime import load_task_class
        return load_task_class(module_path, task_name)
    else:
        module = importlib.import_module(module_path)
    cls = getattr(module, task_name, None)
    if cls is None:
        raise AttributeError(
            f"class {task_name!r} not found in module {module_path!r}"
        )
    return cls


def _is_prop(obj: Any) -> bool:
    body = getattr(obj, "body", None)
    return body is not None and hasattr(body, "get_position")


def _iter_props(env) -> Dict[str, Any]:
    """name → prop for every attr exposing a .body with get_position.

    Also unpacks list/tuple/dict attributes one level deep
    (``self.cubes = [...]`` gives ``cubes[0]``, ``cubes[1]``, …). With no
    such attributes, lists the model's free-joint bodies as MeasuredProps."""
    props: Dict[str, Any] = {}
    for attr_name in dir(env):
        if attr_name.startswith("_"):
            continue
        try:
            attr = getattr(env, attr_name, None)
        except Exception:
            continue
        if _is_prop(attr):
            props[attr_name] = attr
        elif isinstance(attr, (list, tuple)):
            for i, item in enumerate(attr):
                if _is_prop(item):
                    props[f"{attr_name}[{i}]"] = item
        elif isinstance(attr, dict):
            for key, item in attr.items():
                if _is_prop(item):
                    props[f"{attr_name}[{key}]"] = item
    if props:
        return props
    # Raw frameworks keep bodies in an object manager, not env attributes; list
    # the model's free-joint bodies as MeasuredProps so the scene is not propless.
    with suppress(Exception):  # no raw handles either — genuinely propless (or opaque) env
        from robocommons.core.framework import active_framework
        from robocommons.core.measured_prop import _raw_data, _raw_model
        from robocommons.core.measured_prop import MeasuredProp
        fw = active_framework()
        model, data = _raw_model(fw, env), _raw_data(fw, env)
        import mujoco
        for bid in range(model.nbody):
            jadr, jnum = model.body_jntadr[bid], model.body_jntnum[bid]
            if jnum < 1 or model.jnt_type[jadr] != mujoco.mjtJoint.mjJNT_FREE:
                continue
            name = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_BODY, bid) or f"body{bid}"
            # The MeasuredProp itself, so the full verb surface (place_on /
            # place_beside / is_colliding) works on raw lanes.
            props[name] = MeasuredProp(model, data, bid, env=env)
    return props


def _measured_joint_state(prop) -> dict:
    """Per-joint normalized [0, 1] state (the is_at_state read); {} for rigid props or on a logged failure."""
    try:
        from robocommons.core.measured_prop import MeasuredProp
        from robocommons.core.placement_ops import _raw_handles_of
        m, d, bid = _raw_handles_of(prop)
        if m is None or bid < 0:
            return {}
        return {k: round(float(v), 4)
                for k, v in MeasuredProp(m, d, bid).get_state().items()}
    except Exception as exc:
        print(f"[mujoco_scene_state] joint_state readout failed: "
              f"{type(exc).__name__}: {exc}", file=sys.stderr, flush=True)
        return {}


def _measured_joint_detail(prop) -> dict:
    """Raw per-joint readout beside the normalized ``joint_state``.

    Per joint: ``value`` in native units (rad for hinge, m for slide),
    ``range`` (None if unlimited), ``type``, ``axis_world`` and ``moves`` (the
    bodies the joint moves). {} for rigid props or on failure."""
    try:
        import mujoco

        from robocommons.core.measured_prop import MeasuredProp
        from robocommons.core.placement_ops import _raw_handles_of
        m, d, bid = _raw_handles_of(prop)
        if m is None or bid < 0:
            return {}
        out = {}
        for name, jid, qadr, rng in (
                MeasuredProp(m, d, bid)._articulated_joints()):
            jbody = int(m.jnt_bodyid[jid])

            def _under(b: int) -> bool:  # jbody's subtree = what the joint moves
                while b > 0:
                    if b == jbody:
                        return True
                    b = int(m.body_parentid[b])
                return False

            out[name] = {
                "value": round(float(d.qpos[qadr]), 4),
                "unit": ("rad" if int(m.jnt_type[jid])
                         == int(mujoco.mjtJoint.mjJNT_HINGE) else "m"),
                "range": ([round(float(rng[0]), 4), round(float(rng[1]), 4)]
                          if rng is not None else None),
                "type": ("hinge" if int(m.jnt_type[jid])
                         == int(mujoco.mjtJoint.mjJNT_HINGE) else "slide"),
                "axis_world": [round(float(v), 4) for v in d.xaxis[jid]],
                "moves": [mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_BODY, b)
                          or f"body{b}"
                          for b in range(int(m.nbody)) if _under(b)],
            }
        return out
    except Exception:
        return {}
