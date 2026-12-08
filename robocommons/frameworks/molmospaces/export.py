"""Open exported task bundles in MolmoSpaces' native evaluation sampler.

:class:`ExportedTaskSampler` is a ``JsonEvalTaskSampler`` that also builds the
episode's declared ``task_config_cls`` and restores the exported fixture joint
positions. :func:`open_exported_task` opens one bundle episode with it. The
native sampler still supplies objects, robot, sensors, controllers and the task
class; MolmoSpaces source, registries and built-in task dispatch are unchanged.
"""
from contextlib import contextmanager
import importlib
import json
from pathlib import Path
import sys

import mujoco
import numpy as np

# Importing eval_main first resolves a circular import in molmo_spaces.
importlib.import_module("molmo_spaces.evaluation.eval_main")
from molmo_spaces.tasks.json_eval_task_sampler import JsonEvalTaskSampler, import_class_from_string


class ExportedTaskSampler(JsonEvalTaskSampler):
    """Native JSON sampler with explicit custom config and fixture-state replay."""

    def _apply_task_config(self):
        config_path = self.episode_spec.task.get("task_config_cls")
        if not config_path:
            return super()._apply_task_config()  # built-in tasks and older bundles
        from molmo_spaces.configs.task_configs import BaseMujocoTaskConfig
        config_cls = import_class_from_string(config_path)
        if not issubclass(config_cls, BaseMujocoTaskConfig):
            raise TypeError("task_config_cls must extend native BaseMujocoTaskConfig")
        # Pass every field the config class declares; its constructor validates
        # them. No global registry is touched.
        values = {key: value for key, value in self.episode_spec.task.items()
                  if key in config_cls.model_fields}
        values.update(
            task_cls=self._get_task_class(),
            added_objects={name: Path(path) for name, path in
                           self.episode_spec.scene_modifications.added_objects.items()},
            object_poses=self.episode_spec.scene_modifications.object_poses,
            referral_expressions=self.episode_spec.language.referral_expressions,
            referral_expressions_priority=self.episode_spec.language.referral_expressions_priority,
        )
        for key in ("articulated_joint_range", "articulated_joint_reset_state", "robot_base_pose"):
            if isinstance(values.get(key), list):
                values[key] = np.asarray(values[key])
        self.config.task_config = config_cls(**values)

    def set_joint_values(self, env):
        super().set_joint_values(env)
        values = self.episode_spec.task.get("robocommons_joint_qpos")
        if values is None:
            return  # older bundles carry no fixture joint state
        from robocommons.core.control import _subtree_body_ids
        from robocommons.frameworks.molmospaces.descriptor import MolmoSpacesDescriptor
        model, data = env.current_model, env.current_data
        base = MolmoSpacesDescriptor().robot_base_body_id(env)
        excluded = set(_subtree_body_ids(model, base)) if base is not None else set()
        writes = []
        for name, position in values.items():
            joint = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, name)
            if (joint < 0 or model.jnt_bodyid[joint] in excluded
                    or model.jnt_type[joint] == mujoco.mjtJoint.mjJNT_FREE):
                raise ValueError(f"Exported scene joint is absent or not a fixture joint: {name!r}")
            width = 4 if model.jnt_type[joint] == mujoco.mjtJoint.mjJNT_BALL else 1
            position = np.asarray(position, dtype=float)
            if position.shape != (width,) or not np.all(np.isfinite(position)):
                raise ValueError(f"Invalid exported scene joint state: {name!r}")
            writes.append((int(model.jnt_qposadr[joint]), position))
        for start, position in writes:
            data.qpos[start:start + len(position)] = position
        mujoco.mj_forward(model, data)


@contextmanager
def open_exported_task(bundle, *, config=None, episode_index=0):
    """Context manager yielding the authored task for one episode of a bundle.

    ``bundle`` is the bundle directory; ``code/benchmark.json`` holds its
    EpisodeSpecs. The caller drives reset and the policy. Use this rather than
    MolmoSpaces' evaluation CLI, which loads neither user-scene paths nor the
    exported joint state. The MolmoSpaces descriptor is active while open.
    Raises ValueError when the task module was already imported from another
    bundle in this process.
    """
    from molmo_spaces.evaluation.benchmark_schema import EpisodeSpec
    from molmo_spaces.evaluation.configs.evaluation_configs import DummyBenchmarkEvalConfig
    from robocommons.core.framework import _ACTIVE, set_framework
    from robocommons.frameworks.molmospaces.descriptor import MolmoSpacesDescriptor
    bundle = Path(bundle).resolve()
    code_dir = bundle / "code"
    rows = json.loads((code_dir / "benchmark.json").read_text())
    episode = EpisodeSpec.model_validate(rows[episode_index])
    config = (config.model_copy(deep=True) if config is not None else
              DummyBenchmarkEvalConfig(seed=episode.seed or 0))
    if episode.scene_dataset == "user":
        scene = (code_dir / episode.task["scene_xml"]).resolve()
        if not scene.is_relative_to(code_dir) or not scene.is_file():
            raise ValueError("Exported scene must be a file inside the bundle code directory")
        config.task_sampler_config.scene_xml_paths = [str(scene)]
        config.task_sampler_config.house_variant = "base"
    # Refuse a task module already imported from another bundle.
    module_name = episode.task["task_cls"].rsplit(".", 1)[0]
    cached = sys.modules.get(module_name)
    if cached is not None and (not getattr(cached, "__file__", None) or
            not Path(cached.__file__).resolve().is_relative_to(code_dir)):
        raise ValueError("Task module already belongs to another bundle; use a fresh consumer process")
    sys.path.insert(0, str(code_dir))
    previous = _ACTIVE.get()
    descriptor = MolmoSpacesDescriptor()
    descriptor._resolved_aliases = dict(
        episode.task.get("robocommons_aliases")
        or {}
    )
    set_framework(descriptor)
    sampler = task = None
    try:
        # Explicit import: the task's companion config registers nothing on import.
        task_cls = import_class_from_string(episode.task["task_cls"])
        module = sys.modules[task_cls.__module__]
        if not Path(module.__file__).resolve().is_relative_to(code_dir):
            raise ValueError("Task import resolved outside this bundle; use a fresh consumer process")
        sampler = ExportedTaskSampler(config, episode)
        task = sampler.sample_task(house_index=episode.house_index)
        if task is None or type(task) is not task_cls:
            raise ValueError("Native sampler did not produce the exported authored task")
        yield task
    finally:
        if task is not None:
            task.close()
        if sampler is not None:
            sampler.close()
        sys.path.remove(str(code_dir))
        _ACTIVE.set(previous)
