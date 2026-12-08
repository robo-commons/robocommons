"""The MolmoSpaces framework descriptor: booting, scenes, robot, rendering and export.

Authored tasks subclass ``BaseMujocoTask`` and are scored by
``judge_success``; the robot is a Franka with the DROID camera rig. Scratch
probes run on a raw MuJoCo scene, which is not a full ``CPUMujocoEnv`` or
``RobotView``, so the two receivers have different APIs. Native evaluation
loads the task through ``JsonEvalTaskSampler`` with a task-local config class
and an ``EpisodeSpec`` sidecar.

``molmo_spaces`` is imported inside methods, so finding the descriptor does
not need an installed asset library. Loading it proves nothing about
compatibility; native boot, reset, step and evaluation tests do.

Sections, in order: constants the class reads at import; the descriptor
class; native helpers its methods call.

The class's members, by job:
  Booting and stepping envs: ``is_target_env``, ``instantiate_env``,
    ``build_from_config``, ``settle``, ``step_physics``, ``physics_handle``,
    ``resolve_body_id``.
  Scenes and presets: ``scene_for_preset``, ``clone_native_subtree``,
    ``scene_disableflags``, ``scene_asset_dir``, ``install_asset``.
  Robot, stance and reach: ``validate_robot``, ``validate_robot_config``,
    ``robot_config_limits``, ``attach_robot``, ``robot_init_qpos``,
    ``robot_base_body_id``, ``robot_base_xy_candidates``, ``ik_feasible``.
  Cameras and rendering: ``rig_camera``, ``render_rig_rgb``,
    ``camera_geometry`` (None).
  Probing: ``build_probe_env`` (raises NotImplementedError: scenes are whole
    houses), ``probe_provenance``.
  Task code the compiler emits: ``codegen_preamble``, ``framework_imports``,
    ``base_class_decl``, ``unseen_base_class_import``, ``lifecycle_template``,
    ``required_task_methods``, ``invariant_task_methods``, ``env_hooks``.
  Placement hooks and IR vocabulary: ``placement_style`` (``"measured_raw"``),
    ``placement_verbs``, ``placement_setters``, ``gap_tokens``,
    ``direction_tokens``, ``predicate_vocabulary``, ``surface_top_accessor``,
    ``settle_exception_name``.
  Prompts for the authoring model: ``framework_api_block``,
    ``utility_modules`` (native sampler, placement and grasp utilities),
    ``project_namespaces``, ``import_rewrites``.
  Episode export: ``emit_episode_spec``, ``emit_companions``,
    ``export_scene_metadata``.
  Roots and sandbox: ``asset_root``, ``preset_root``, ``task_library_root``,
    ``prop_package``, ``sandbox_pythonpath``, ``sandbox_writable_subtrees``.
"""
from __future__ import annotations

from contextlib import suppress
from functools import lru_cache
from pathlib import Path
from typing import Any, Dict, Optional


# ── Constants the descriptor reads at import ─────────────────────────────────


# Native module-level placement function; a hint for introspection, not a full catalog.
_MOLMO_PLACE = "place_object_near"


_UNSET = object()


# ── The descriptor ───────────────────────────────────────────────────────────


class MolmoSpacesDescriptor:
    """Framework descriptor for MolmoSpaces: a Franka with the DROID camera rig."""

    name = "molmospaces"
    uri_scheme = "molmospaces"
    # Limits this adapter supports, not physical limits of the robot.
    robot_config_limits = {"base_size": {"z_m": [0.3, 1.1], "xy": "native_default"}}

    # --- env identity + lifecycle ---------------------------------------
    def robot_base_xy_candidates(self, env, center, radius):
        """Up to 16 random free-floor (x, y) points within ``radius`` of ``center``.

        Read from the native scene's occupancy map with a 0.35 m clearance.
        These are proposals only: the composed scene may differ from the map,
        so live-model checks still decide which stance is used. Returns None
        when the env has no native iTHOR/ProcTHOR/Holodeck map; the caller then
        uses its raw-MuJoCo proposals rather than rendering a new map.
        """
        import numpy as np
        from robocommons.core.framework import task_attr

        source = task_attr(env, "_robocommons_native_scene_path")
        if not source:
            return None
        scene = Path(str(source).replace("_ceiling", ""))
        if not any(p.startswith(("ithor", "procthor", "holodeck")) for p in scene.parts):
            return None
        path = scene.with_name(scene.stem + "_map.png")
        if not path.is_file():
            return None
        points = _native_floor_points(str(path), .35, path.stat().st_mtime_ns)
        distances = np.linalg.norm(points - np.asarray(center), axis=1)
        points = points[(distances > 0) & (distances < float(radius))]
        if not len(points):
            return []
        rng = getattr(env, "np_random", None)
        if rng is None:
            rng = np.random.default_rng(int(getattr(env, "seed", 0)))
        # At most 16 proposals; other map regions remain valid.
        return points[rng.choice(len(points), min(16, len(points)), replace=False)].tolist()

    def validate_robot(self, robot):
        # Attachment, cameras, IK and EpisodeSpec export all assume the Franka.
        if robot not in (None, "", "Franka"):
            raise ValueError(f"MolmoSpaces authoring supports robot='Franka'; got {robot!r}")

    def validate_robot_config(self, config):
        """Accept only ``{"base_size": [x, y, z]}`` with the native XY footprint
        and z within ``robot_config_limits``; returns it normalized, raises
        ValueError otherwise."""
        import math
        from molmo_spaces.configs.robot_configs import FrankaRobotConfig
        if not isinstance(config, dict) or set(config) != {"base_size"}:
            raise ValueError("MolmoSpaces robot_config supports only native base_size=[x,y,z]")
        size = config["base_size"]
        default = FrankaRobotConfig().base_size
        if (not isinstance(size, (list, tuple)) or len(size) != 3
                or any(isinstance(v, bool) or not isinstance(v, (int, float))
                       or not math.isfinite(v) for v in size)):
            raise ValueError("robot_config.base_size requires three finite numeric dimensions")
        if not default or list(size[:2]) != list(default[:2]):
            raise ValueError("robot_config.base_size must preserve the native XY footprint")
        low, high = self.robot_config_limits["base_size"]["z_m"]
        if not low <= size[2] <= high:
            raise ValueError("robot_config.base_size Z is outside the adapter-supported [0.3,1.1] m range")
        return {"base_size": list(FrankaRobotConfig(base_size=list(size)).base_size)}

    def is_target_env(self, cls: type) -> bool:
        # Tasks subclass BaseMujocoTask; their env is BaseMujocoEnv/CPUMujocoEnv.
        names = {c.__name__ for c in getattr(cls, "__mro__", ())}
        return bool(names & {"BaseMujocoTask", "BaseMujocoEnv", "CPUMujocoEnv"})

    def instantiate_env(self, cls: type, *, resolution: tuple = (1200, 1200),
                        workspace: Optional[Any] = None, seed: int = 0,
                        preset: Optional[str] = None, robot: Optional[str] = None,
                        robot_pose: Optional[Any] = None, robot_config: Optional[dict] = None,
                        render: bool = True) -> Any:
        """Boot a preset-only task by composing its preset scene.

        Builds the scene with ``build_preset_env_kwargs`` from the class hints
        (``_ROBOCOMMONS_PRESET``, ``_ROBOCOMMONS_FIXTURES``, ``_ROBOCOMMONS_SCENE_PROPS``,
        ``_ROBOCOMMONS_PRUNE_NATIVE_CLUTTER``), stores it as ``ROBOCOMMONS_ENV_KWARGS``
        and boots through ``instantiate_env_seeded``, the path a task with
        ``_ROBOCOMMONS_SCENE`` takes. Raises NotImplementedError for a class with
        ``ROBOCOMMONS_CONFIG_NAME``, so the caller boots that native experiment
        config with :meth:`build_from_config`. Raises ValueError when there is
        no preset or no scene was produced.
        """
        from robocommons.core.framework import instantiate_env_seeded, task_attr
        if task_attr(cls, "ROBOCOMMONS_CONFIG_NAME"):
            raise NotImplementedError("Use the explicitly declared native experiment config")
        preset = preset or task_attr(cls, "_ROBOCOMMONS_PRESET")
        if not preset or callable(task_attr(cls, "_ROBOCOMMONS_SCENE")):
            raise ValueError(
                "MolmoSpaces task needs a composed _ROBOCOMMONS_SCENE or native preset "
                "hints. TASK_CLASS_TO_CONFIG_CLASS registers JSON evaluation task "
                "configs, not data-generation experiment configs; use an explicit "
                "ROBOCOMMONS_CONFIG_NAME only for a real native experiment.")
        from robocommons.core.scene_assembly import build_preset_env_kwargs

        scene = build_preset_env_kwargs(
            preset, robot=robot or task_attr(cls, "_ROBOCOMMONS_ROBOT"), seed=seed,
            fixtures=task_attr(cls, "_ROBOCOMMONS_FIXTURES", ()),
            scene_props=task_attr(cls, "_ROBOCOMMONS_SCENE_PROPS", ()),
            prune_native_clutter=task_attr(cls, "_ROBOCOMMONS_PRUNE_NATIVE_CLUTTER", False))
        if not scene or not (scene.get("scene_xml") or scene.get("scene_spec") is not None):
            raise ValueError(f"MolmoSpaces preset {preset!r} did not produce a scene")
        cls.ROBOCOMMONS_ENV_KWARGS = scene
        return instantiate_env_seeded(cls, resolution=resolution, workspace=workspace,
                                      seed=seed, preset=preset, robot=robot,
                                      robot_pose=robot_pose, robot_config=robot_config, render=render)

    def build_from_config(self, config_name: str, *,
                          resolution: tuple = (1200, 1200),
                          workspace: Optional[Any] = None,
                          seed: int = 0, render: bool = True) -> Any:
        """Boot a registered native experiment config; returns the sampler's env.

        Runs ``get_config_class(config_name)()``, then the config's task
        sampler, whose ``update_scene()`` builds the ``CPUMujocoEnv``. ``seed``
        and ``resolution`` are written into the config when it allows it.
        ``workspace`` is ignored: MolmoSpaces has no ``set_workspace_bounds``.
        ``render`` is accepted for the descriptor contract; building the env
        starts no renderer either way.
        Needs the robot MJCF under ``$MLSPACES_ASSETS_DIR/robots/<name>/``."""
        from molmo_spaces.data_generation.config_registry import get_config_class

        cfg = get_config_class(config_name)()
        with suppress(Exception):  # frozen config: keep the default
            cfg.seed = int(seed)                       # the sampler seeds from config.seed
        with suppress(Exception):
            cfg.camera_config.img_resolution = tuple(resolution)
        sampler = cfg.task_sampler_config.task_sampler_class(cfg)
        sampler.update_scene()                         # builds and owns the CPUMujocoEnv
        env = sampler.env
        env._robocommons_sampler = sampler             # keep the env's owner alive
        return env

    def lifecycle_template(self) -> Dict[str, str]:
        # BaseMujocoTask's loop calls reset() and judge_success() by name, so the
        # compiler must emit those instead of RoboEval's _on_reset/_success.
        # reset_returns_super: BaseMujocoTask.reset returns (obs, info) without
        # re-spawning, so the emitted reset places the layout, then returns
        # super().reset() (except on the harness RawSceneEnv).
        return {"reset_entrypoint": "reset", "success_entrypoint": "judge_success",
                "step_hook": "step", "reset_returns_super": True}

    def required_task_methods(self) -> list:
        """Stub methods that make an emitted ``BaseMujocoTask`` subclass instantiable.

        ``BaseMujocoTask`` has four abstract methods. The emitted task defines
        ``judge_success`` (see :meth:`lifecycle_template`); without the other
        three, ``task_cls(env, cfg)`` in ``json_eval_task_sampler`` raises.
        Success is scored by ``judge_success``, not by these stubs."""
        # These match what descriptor_crawl derives from the abstract methods'
        # return annotations (str -> "", NDArray -> batch zeros).
        return [
            # The JSON runner replaces this from the episode spec; this is a fallback.
            "def get_task_description(self):\n"
            "    return \"\"",
            # Eval scores judge_success(), not reward; zeros keep step() batch-shaped.
            # Flat reward; add a shaped one only if this class is reused
            # for data generation.
            "def get_reward(self):\n"
            "    return np.zeros(int(getattr(self._env, 'n_batch', 1)), dtype=np.float32)",
            # Not the crawl's empty SensorSuite: reset() reads observation['qpos'],
            # whose sensor comes from get_core_sensors (as PickTask uses).
            "def _create_sensor_suite_from_config(self, exp_config):\n"
            "    from molmo_spaces.env.abstract_sensors import SensorSuite\n"
            "    from molmo_spaces.env.sensors import get_core_sensors\n"
            "    return SensorSuite(get_core_sensors(exp_config))",
        ]

    def invariant_task_methods(self) -> list[str]:
        """Use BaseMujocoTask's batched termination and info channels."""
        return [
            "def is_terminal(self):\n"
            "    violated = not self._check_constraints()\n"
            "    return np.logical_or(super().is_terminal(), violated)",
            "def get_info(self):\n"
            "    infos = super().get_info()\n"
            "    for info in infos:\n"
            "        info['invariant_violations'] = sorted(getattr(self, '_robocommons_invariant_violations', ()))\n"
            "    return infos",
        ]

    def clone_native_subtree(self, scene_xml, body_name, new_names, *,
                             base_assets=None):
        """Copy a scene-native body under new names; see
        ``scene_assembly.clone_native_subtree``. Having this member allows
        more than one copy of a native body."""
        from robocommons.core.scene_assembly import clone_native_subtree
        return clone_native_subtree(scene_xml, body_name, new_names,
                                    base_assets=base_assets)

    # ── the preset seam ──────────────────────────────────────────────────────
    def scene_for_preset(self, preset: Optional[str], *,
                         robot: Optional[str] = None, seed: int = 0,
                         assets: Any = (), surface: str = "bench",
                         workspace: Optional[Any] = None,
                         out_dir: Any = None,
                         task_class_name: str = "RoboCommonsPresetTask",
                         library_name: str = "robocommons_preset") -> dict:
        """Build the MolmoSpaces scene for ``preset``.

        ``preset`` of ``"user"``, ``""`` or None generates a user-scene bundle
        in ``out_dir`` (a temp dir by default): an asset library entry for each
        manifest entry in ``assets`` that has an ``xml_path`` (mass and
        bounding box from ``measure_asset_facts``), a box bench named
        ``surface`` sized from ``workspace``, ``scene.xml`` and
        ``scene_metadata.json``. The library is registered as
        ``USER_ASSET_LIBRARIES[library_name]``. Returns ``{"scene_dir",
        "scene_xml", "aliases", "config_source", "config_name",
        "library_name"}``.

        ``preset`` of ``"<dataset>_<house index>"`` (e.g. ``"ithor_1"``) uses a
        downloaded native house and generates nothing. Returns ``{"route":
        "native", "dataset", "house_ind", "config_source", "config_name",
        "scene_xml_path", "aliases"}``. Raises ValueError for any other name
        and FileNotFoundError if the dataset is not downloaded."""
        self.validate_robot(robot)
        import json

        import mujoco

        from robocommons.core.measured_prop import measure_asset_facts
        from robocommons.core.scene_assembly import (compose_scene_mjcf,
                                                load_asset_mjcf)
        if preset not in (None, "", "user"):
            # Native route: '<dataset>_<house index>' (e.g. 'ithor_1' is FloorPlan1).
            # No bundle is generated; donors are composed onto the booted scene
            # and molmo's sampler places the robot.
            import re as _re
            m = _re.fullmatch(r"([A-Za-z][\w\-]*?)[_\-]?(\d+)", str(preset))
            if not m:
                raise ValueError(
                    f"molmo preset {preset!r}: expected 'user' or "
                    f"'<dataset>_<house index>' (e.g. 'ithor_1')")
            ds, ind = m.group(1), int(m.group(2))
            from molmo_spaces.molmo_spaces_constants import get_scenes_root
            if not (Path(get_scenes_root()) / ds).exists():
                raise FileNotFoundError(
                    f"molmo scene dataset {ds!r} not downloaded under "
                    f"{get_scenes_root()}")
            cfg_src = self.emit_companions(
                task_class_name, robot=(robot or "Franka"),
                dataset=ds, house_inds=[ind])
            sp = None
            try:
                from molmo_spaces.molmo_spaces_constants import get_scenes
                splits = get_scenes(ds)
                for split in ("train", "val", "test"):
                    cand = (splits.get(split) or {}).get(ind)
                    if cand:
                        sp = str(cand.get("base") if isinstance(cand, dict) else cand)
                        break
            except Exception:
                sp = None
            if sp and not Path(sp).is_file():
                with suppress(Exception):
                    from molmo_spaces.utils.lazy_loading_utils import install_scene_from_path
                    install_scene_from_path(sp)
            if sp and not Path(sp).is_file():
                with suppress(Exception):
                    rel = Path(sp).relative_to(Path(sp).parents[2])
                    for alt in sorted(Path(sp).parents[3].glob(f"*/{rel}")):
                        if alt.is_file():
                            sp = str(alt)
                            break
            # Asset refs are relative to the native scene's directory; the
            # curator stamps it as meshdir/texturedir so the saved scene.xml
            # loads standalone in the MuJoCo viewer.
            if sp:
                self._scene_asset_dir = str(Path(sp).parent)
            return {"route": "native", "dataset": ds, "house_ind": ind,
                    "config_source": cfg_src,
                    "config_name": f"RoboCommons{task_class_name}Config",
                    "scene_xml_path": sp,
                    "aliases": {}}
        import tempfile
        out = Path(out_dir) if out_dir is not None else Path(tempfile.mkdtemp(prefix="molmo-preset-"))
        out.mkdir(parents=True, exist_ok=True)

        def _get(e, k, default=None):
            return (e.get(k, default) if isinstance(e, dict)
                    else getattr(e, k, default))

        # 1) Per-asset library entries: attachable MJCF plus measured metadata.
        index: Dict[str, Any] = {}
        meta_objects: Dict[str, Any] = {}
        uids: Dict[str, dict] = {}
        for e in assets:
            xml_path = _get(e, "xml_path")
            if not xml_path:
                continue  # scene fixtures carry no MJCF; the bench is generated
            cls = str(_get(e, "cls") or _get(e, "class"))
            uid = cls.lower()
            category = str(_get(e, "category") or uid)
            src = load_asset_mjcf(str(xml_path))
            (out / uid).mkdir(exist_ok=True)
            (out / uid / f"{uid}.xml").write_text(compose_scene_mjcf(
                [(uid, src, (0.0, 0.0, 0.0))], scaffold=""))
            facts = measure_asset_facts(src)
            words = category.replace("_", " ").split()
            (out / uid / f"{uid}_computed.json").write_text(json.dumps({
                # The metadata db reads every key unguarded; all are required.
                "assetId": uid, "category": category,
                "description_long": f"a {category} imported by robocommons",
                "description": f"a {category}",
                "description_short": {
                    "one_word": words[-1],
                    "two_words": f"{words[0]} {words[-1]}"[:64],
                    "three_words": f"imported {category} asset",
                },
                # Synset guessed from the category word; a manifest
                # 'synset' field overrides it.
                "synset": str(_get(e, "synset") or f"{words[-1]}.n.01"),
                "mass": facts["mass"],
                "boundingBox": facts["bounding_box"],
            }, indent=1))
            index[uid] = {"uid": uid, "object_path": f"{uid}/{uid}.xml",
                          "metadata_path": f"{uid}/{uid}_computed.json",
                          "metadata_npz_path": None}
            meta_objects[uid] = {"asset_id": uid, "object_id": uid,
                                 "category": category, "is_static": False}
            uids[uid] = facts
        (out / "assets_index.json").write_text(json.dumps(index, indent=1))

        # 2) The bench, sized from the manifest workspace.
        from robocommons.core.framework import resolve_workspace_bounds
        ws = resolve_workspace_bounds(workspace) or ((-0.35, 0.35), (-0.55, 0.55))
        (x0, x1), (y0, y1) = ws
        cx, cy = (x0 + x1) / 2.0, (y0 + y1) / 2.0
        hx, hy = max(0.2, (x1 - x0) / 2.0), max(0.2, (y1 - y0) / 2.0)
        top_z = 0.2  # bench height (m); donors are re-seated on its measured top
        bench = str(surface).lower()

        # 3) Spawn frames above the bench; the task's reset sets the real layout.
        spawns = []
        for i, (uid, facts) in enumerate(uids.items()):
            sx = cx + ((-1) ** i) * hx * 0.5
            sy = cy + ((-1) ** (i // 2)) * hy * 0.55
            spawns.append((uid, sx, sy, top_z + 0.1 + facts["height"] / 2.0))
        decls = "".join(f'<model name="{u}_model" file="{u}/{u}.xml"/>'
                        for u in uids)
        frames = "".join(
            f'<frame pos="{sx:.3f} {sy:.3f} {sz:.3f}">'
            f'<attach model="{u}_model" prefix=""/></frame>'
            for u, sx, sy, sz in spawns)
        scene_xml = out / "scene.xml"
        scene_xml.write_text(
            f'<mujoco model="robocommons_preset_scene">'
            f'<option integrator="implicit" timestep="0.002"/>'
            f'<asset>{decls}</asset><worldbody>'
            f'<geom name="floor" type="plane" size="3 3 0.1" pos="0 0 0"/>'
            f'<light name="key_light" pos="1 -1 2" dir="-0.5 0.5 -1" '
            f'directional="true" diffuse="0.8 0.8 0.8"/>'
            f'<body name="{bench}" pos="{cx:.3f} {cy:.3f} {top_z / 2.0:.3f}">'
            f'<geom name="{bench}_g" type="box" '
            f'size="{hx:.3f} {hy:.3f} {top_z / 2.0:.3f}"/></body>'
            f'{frames}</worldbody></mujoco>')
        (out / "scene_metadata.json").write_text(
            json.dumps({"objects": meta_objects}, indent=1))
        # Compile now so a bad bundle fails here rather than inside the framework boot.
        mujoco.MjModel.from_xml_path(str(scene_xml))

        # 4) Register the library with the framework.
        from molmo_spaces.molmo_spaces_constants import USER_ASSET_LIBRARIES
        USER_ASSET_LIBRARIES[library_name] = out

        # 5) The framework-native task config (Repr B).
        config_source = self.emit_companions(
            task_class_name, scene_xml_path=str(scene_xml),
            robot=(robot or "Franka"))
        return {"scene_dir": out, "scene_xml": str(scene_xml),
                "aliases": {str(surface): bench},
                "config_source": config_source,
                "config_name": f"RoboCommons{task_class_name}Config",
                "library_name": library_name}

    def emit_companions(self, task_class_name: str, *,
                        scene_xml_path: str = "scene.xml",
                        robot: str = "Franka",
                        dataset: str = "user",
                        house_inds=None) -> str:
        """Source of ``RoboCommonsPredicateTaskConfig``, the task-local config class.

        It is not registered with MolmoSpaces at import. ``ExportedTaskSampler``
        loads it from the EpisodeSpec's ``task_config_cls``; the stock JSON CLI
        only dispatches built-in tasks, so exported bundles are opened with
        ``export.open_exported_task``. Only ``robot`` is read (and validated).
        """
        self.validate_robot(robot)
        return '''\
# --- robocommons companion: native task-local evaluation config ---
from molmo_spaces.configs.task_configs import BaseMujocoTaskConfig


class RoboCommonsPredicateTaskConfig(BaseMujocoTaskConfig):
    """Configuration for a measured predicate task; native sensors stay enabled."""
    pass
'''

    def export_scene_metadata(self, env, model):
        """Carry native scene identities/frames into the portable sidecar."""
        from robocommons.frameworks.molmospaces.metadata import export_scene_metadata
        return export_scene_metadata(env, model)

    def emit_episode_spec(self, *, task_cls: str, task_description: str,
                          robot_base_pose=None, robot_base_size=_UNSET,
                          object_poses=None, seed=None, scene_joint_qpos=None,
                          removed_objects=None, resolved_aliases=None,
                          scene_dataset: str = "user", house_index: int = 0,
                          data_split: str = "val", img_resolution=None,
                          task_type: str = "robocommons_predicate",
                          scene_xml_path: str = "") -> dict:
        """Build a MolmoSpaces ``EpisodeSpec`` dict that evaluates the authored task.

        ``JsonEvalTaskSampler`` imports ``task_cls`` and calls
        ``task_cls(env, config)``, so the emitted ``judge_success`` scores each
        episode. (Booting through a registered config would instead run
        ``PickTaskSampler``, which scores a generic ``PickTask``.) Uses the
        native ``FrankaRobotConfig`` and the DROID cameras from
        ``_camera_system``; the result is checked with
        ``EpisodeSpec.model_validate`` before it is returned.

        Args:
          task_cls: dotted import path of the emitted task class. Its module
            also holds ``RoboCommonsPredicateTaskConfig``, written as
            ``task_config_cls``.
          task_description: the instruction the policy is given. Take it from
            the same source ``judge_success`` checks (the IR ``goal_invariant``):
            MolmoSpaces patches it onto the task, so another source would tell
            the policy one goal and score a different one.
          robot_base_pose: ``[x, y, z, qw, qx, qy, qz]``, normally the goal
            probe's ``episode_export['robot_base_pose']`` from
            ``scene_assembly.robot_base_pose_from_props(env)``. Defaults to the
            identity pose.
          robot_base_size: ``[x, y, z]`` platform size in metres. None writes an
            explicit None; leaving it out keeps the runtime default.
          object_poses: ``{body_name: [x, y, z, qw, qx, qy, qz]}`` settled poses,
            e.g. from ``measured_prop.settled_object_poses``.

        Raises ValueError when ``robot_base_pose`` and ``object_poses`` are
        both empty, or ``robot_base_size`` is not three positive finite numbers.
        """
        from molmo_spaces.configs.robot_configs import FrankaRobotConfig
        from molmo_spaces.evaluation.benchmark_schema import EpisodeSpec
        if robot_base_size is not _UNSET and robot_base_size is not None:
            import math
            if (not isinstance(robot_base_size, (list, tuple)) or len(robot_base_size) != 3
                    or not all(math.isfinite(float(v)) and float(v) > 0 for v in robot_base_size)):
                raise ValueError("robot_base_size must be three positive finite dimensions or explicit None")

        if robot_base_pose is None and not object_poses:
            # Without any measured state the spec would validate but reproduce nothing.
            raise ValueError(
                "emit_episode_spec: no measured state (robot_base_pose and "
                "object_poses both absent) — refusing to emit a hollow spec"
            )
        rc = FrankaRobotConfig()
        cam_sys = _camera_system()
        aliases = dict(resolved_aliases if resolved_aliases is not None
                       else (getattr(self, "_resolved_aliases", None) or {}))
        # Only robot-mounted cameras have an EpisodeSpec form; the wrist camera
        # is defined in the robot XML.
        cameras = []
        for c in cam_sys.cameras:
            off = getattr(c, "camera_offset", None)
            quat = getattr(c, "camera_quaternion", None)
            if off is None or quat is None:
                continue  # MJCF-mounted, not an EpisodeSpec camera
            cameras.append({
                "name": c.name, "type": "robot_mounted",
                "reference_body_names": list(getattr(c, "reference_body_names", None)
                                             or [f"{rc.robot_namespace}fr3_link0"]),
                "camera_offset": [float(x) for x in off],
                "lookat_offset": [float(x) for x in getattr(c, "lookat_offset", (0.0, 0.0, 0.08))],
                "camera_quaternion": [float(x) for x in quat],
                "fov": float(getattr(c, "fov", 71.0)),
            })
        if img_resolution is None:
            img_resolution = getattr(cam_sys, "img_resolution", (624, 352))
        if robot_base_pose is None:
            # Identity placeholder that validates; real runs pass the
            # measured robot_base_pose_from_props(env).
            robot_base_pose = [0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0]
        spec = {
            "house_index": int(house_index),
            "scene_dataset": scene_dataset,
            "data_split": data_split,
            # base_size: the mount measured at probe time, so probe and runtime
            # mount identically; omitted keeps the runtime default.
            "robot": {"robot_name": rc.name, "init_qpos": dict(rc.init_qpos),
                      **({"base_size": None if robot_base_size is None else
                          [float(v) for v in robot_base_size]}
                         if robot_base_size is not _UNSET else {})},
            "img_resolution": [int(img_resolution[0]), int(img_resolution[1])],
            "cameras": cameras,
            # removed_objects: the eval sampler deletes these bodies before
            # compiling, reproducing our prune exactly.
            "scene_modifications": {"added_objects": {},
                                    "object_poses": dict(object_poses or {}),
                                    "removed_objects": [
                                        str(n) for n in
                                        (removed_objects or [])]},
            # task_type is required: JsonEvalTaskSampler can only infer it for
            # built-in task classes. It is a label only; judge_success ignores it.
            "task": {"task_cls": str(task_cls),
                     "task_config_cls": str(task_cls).rsplit(".", 1)[0] + ".RoboCommonsPredicateTaskConfig",
                     "task_type": str(task_type),
                     "robot_base_pose": [float(x) for x in robot_base_pose],
                     # For the replay harness only; native tasks use compiled body names.
                     "robocommons_aliases": aliases},
            "language": {"task_description": str(task_description)},
            # Native task interactables, by resolved compiled body name.
            "task_relevant_objects": sorted(
                {str(v) for v in aliases.values()}),
        }
        # Poses are the replay source of truth; the seed also reproduces the
        # harness's layout draw via instantiate_env_seeded.
        if seed is not None:
            spec["seed"] = int(seed)
        if scene_joint_qpos is not None:
            spec["task"]["robocommons_joint_qpos"] = dict(scene_joint_qpos)
        if scene_xml_path:
            # Extra task keys are ignored by molmo but document the bundle for consumers.
            spec["task"]["scene_xml"] = str(scene_xml_path)
            spec["task"]["import_contract"] = (
                "sys.path must include the directory containing task.py; "
                "task_cls resolves as task.<ClassName>; use "
                "robocommons.frameworks.molmospaces.export.open_exported_task(bundle) "
                "for custom config dispatch and measured scene replay")
        EpisodeSpec.model_validate(spec)  # fail fast against molmo's own schema
        return spec

    # Settled object poses come from the generic measured_prop.settled_object_poses.

    def build_probe_env(self, prop_class: type) -> Any:
        # Scenes are whole houses, so there is no scratch scene; callers fail open.
        raise NotImplementedError(
            "MolmoSpaces has no single-surface scratch scene for asset probing "
            "(scenes are pre-authored houses)."
        )

    def settle(self, env: Any, *, max_steps: int = 0, strict: bool = False) -> dict:
        # MolmoSpaces settles with a fixed step count (sim_settle_timesteps, 500)
        # and no convergence check; use the same budget and report convergence.
        cap = int(max_steps) or int(getattr(getattr(getattr(
            env, "config", None), "task_sampler_config", None),
            "sim_settle_timesteps", 500) or 500)
        from robocommons.core.control import settle_raw
        return settle_raw(env.mj_model, env.current_data, max_steps=cap)

    def step_physics(self, env: Any, n_steps: int) -> None:
        # Step the env, not the task: Task.step takes actions.
        getattr(env, "_env", env).step(int(n_steps))

    def physics_handle(self, env: Any) -> Any:
        # The env is batched (one mj_model, n_batch MjData); use the active batch's data.
        return env.current_data

    def resolve_body_id(self, env: Any, obj) -> int:
        # Map a human alias ('counter') through _resolved_aliases (set at boot),
        # then ask the env's object manager. No aliases means a plain lookup.
        name = (getattr(self, "_resolved_aliases", None) or {}).get(
            str(obj), str(obj))
        om = getattr(env, "object_manager", None)
        if om is None:
            # Batched env: body ids are shared, so the current batch's manager works.
            om = env.object_managers[getattr(env, "current_batch_index", 0)]
        return int(om.get_object_body_id(name))

    # No measured_prop method: MolmoSpaces objects are raw MjData views, so the
    # generic measured_prop_for works from env.mj_model, env.current_data and
    # resolve_body_id.

    def camera_geometry(self) -> Optional[Any]:
        # MolmoSpaces has no fixed camera-geometry description.
        return None

    def probe_provenance(self) -> Optional[dict]:
        # Probe scenes include the Franka, so key the probe cache on the rig.
        return {"robot": "franka_droid", "attach": "boot_v1",
                "camera": "native_droid_624x352_v1"}

    def attach_robot(self, spec, base_pos, base_quat, mount_top=None, *, robot_config=None):
        """Add the native Franka to ``spec``; returns the ``base_size`` used.

        Uses ``FrankaRobot.add_robot_to_scene``, which builds the platform up
        from ``base_pos`` (its z is the floor), as ``json_eval_task_sampler``
        does with the exported ``robot_base_pose``. ``mount_top`` is the
        measured work-plane height above the floor: the platform is made that
        tall, clamped to 0.3-1.1 m, so the arm root sits at bench height rather
        than on the 0.58 m default. An explicit ``robot_config`` takes
        precedence. The calibrated shoulder camera is added too, so renders can
        use the live model. The returned size goes into the episode spec."""
        from molmo_spaces.configs.robot_configs import FrankaRobotConfig
        from molmo_spaces.robots.franka import FrankaRobot

        rc = FrankaRobotConfig()
        if robot_config is not None:
            rc = FrankaRobotConfig(**self.validate_robot_config(robot_config))
        elif mount_top is not None and float(mount_top) > 0.0:
            # Clamp the platform to 0.3-1.1 m (below is no mount,
            # above is a tower); keep the native footprint.
            h = max(0.3, min(1.1, float(mount_top)))
            rc = FrankaRobotConfig(
                base_size=[float(rc.base_size[0]), float(rc.base_size[1]), h]
                if rc.base_size else [0.5, 0.5, h])
        ns = rc.robot_namespace
        FrankaRobot.add_robot_to_scene(
            rc, spec, ns, [float(v) for v in base_pos],
            [float(v) for v in base_quat])
        exo = next(c for c in _camera_system().cameras
                   if c.name == self.rig_camera())
        cam = spec.body(f"{ns}fr3_link0").add_camera()
        cam.name = exo.name
        cam.pos = [float(v) for v in exo.camera_offset]
        cam.quat = [float(v) for v in exo.camera_quaternion]
        cam.fovy = float(exo.fov)
        return list(rc.base_size) if rc.base_size else None

    def rig_camera(self):
        """The existing native calibrated shoulder rig, also used at rollout."""
        return next(c.name for c in _camera_system().cameras
                    if getattr(c, "camera_offset", None) is not None)

    def robot_init_qpos(self) -> Optional[list]:
        """``FrankaRobotConfig``'s home pose, arm joints then gripper, as one
        flat list. ``attach_robot_into_env`` holds it through qpos and ctrl so
        the arm does not sag while a probe settles."""
        try:
            from molmo_spaces.configs.robot_configs import FrankaRobotConfig
            iq = FrankaRobotConfig().init_qpos or {}
            return list(iq.get("arm", [])) + list(iq.get("gripper", []))
        except Exception:
            return None

    def robot_base_body_id(self, env: Any) -> Optional[int]:
        """The Franka root body (``<namespace>fr3_link0``, by default
        ``robot_0/fr3_link0``) in the live model; ``render_rig_rgb`` mounts on
        the same body. None when the model has no Franka, which makes
        robot-aware checks pass vacuously."""
        try:
            import mujoco
            m = getattr(env, "mj_model", None)
            if m is None:
                return None
            ns = "robot_0/"
            with suppress(Exception):
                from molmo_spaces.configs.robot_configs import FrankaRobotConfig
                ns = FrankaRobotConfig(base_size=None).robot_namespace
            bid = mujoco.mj_name2id(
                m, mujoco.mjtObj.mjOBJ_BODY, f"{ns}fr3_link0")
            return int(bid) if bid >= 0 else None
        except Exception:
            return None

    def ik_feasible(self, env: Any, point: Any, *, diagnostics=None) -> Optional[bool]:
        """Position-only IK of a world point at <= 5e-3 m tolerance.

        Uses the native RobotView's arm TCP and actuated joints on the live
        model, with the shared translation-only solver. No orientation or
        grasp constraint. Missing native metadata stays unmeasured; never
        substitute the geometric chain leaf after a native lookup failure.
        """
        try:
            if diagnostics is not None:
                diagnostics.clear()
                diagnostics.update(termination="native_binding_unavailable", query="position_only",
                                   collision_checked=False, orientation_checked=False)
            rbid = self.robot_base_body_id(env)
            if rbid is None:
                return None
            from robocommons.core.control import ik_position_feasible
            from robocommons.core.measured_prop import _raw_data, _raw_model
            from molmo_spaces.configs.robot_configs import FrankaRobotConfig
            m, d = _raw_model(self, env), _raw_data(self, env)
            config = FrankaRobotConfig()
            view = config.robot_view_factory(d, config.robot_namespace)
            arm = view.get_move_group("arm")
            if arm.leaf_frame_type != "site":
                return None
            return ik_position_feasible(
                m, d, int(rbid), point, tol=5e-3,
                site_id=arm.leaf_frame_id, joint_ids=arm.joint_ids, diagnostics=diagnostics)
        except Exception as exc:
            if diagnostics is not None:
                diagnostics.update(termination="native_binding_error", error=f"{type(exc).__name__}: {exc}")
            return None

    def render_rig_rgb(self, env: Any, *, size: tuple = (1200, 900),
                       base_pose=None):
        """RGB from the DROID shoulder camera (``exo_camera_1``) at the rig's aspect ratio.

        ``robot_attach.render_robot_rig_rgb`` renders the live state, or a copy
        with a Franka attached when the scene has none. The camera calibration
        from ``_camera_system`` is used as is, never re-aimed. On failure, sets
        ``_rig_fallback_reason``, prints it and returns None so the caller
        falls back to a free view.
        """
        try:
            from molmo_spaces.configs.robot_configs import FrankaRobotConfig
            from molmo_spaces.robots.franka import FrankaRobot

            from robocommons.core.scene_assembly import render_robot_rig_rgb

            # Default 0.58 m platform, as at runtime (base_size=None would put the
            # arm at floor level, below every counter). A measured mount height or
            # workspace plane overrides it so probe and snapshot platforms match.
            rc = FrankaRobotConfig()
            with suppress(Exception):
                from robocommons.core.framework import robocommons_stash
                _bsz = robocommons_stash(env, "_robocommons_base_size")
                if _bsz and len(_bsz) == 3:
                    rc = FrankaRobotConfig(
                        base_size=[float(v) for v in _bsz])
                else:
                    _pz = (getattr(env, "_workspace_binding", None)
                           or {}).get("plane_z")
                    if _pz is not None:
                        # Base on the floor (z~0); same clamp as attach_robot.
                        _h = max(0.3, min(1.1, float(_pz)))
                        rc = FrankaRobotConfig(
                            base_size=[float(rc.base_size[0]),
                                       float(rc.base_size[1]), _h])
            ns = rc.robot_namespace
            system = _camera_system()
            exo = next(c for c in system.cameras
                       if c.name == "exo_camera_1")
            width = int(size[0])
            size = (width, round(width * system.img_resolution[1] / system.img_resolution[0]))
            return render_robot_rig_rgb(
                env, size=size, base_pose=base_pose,
                attach=lambda spec, pos, quat: FrankaRobot.add_robot_to_scene(
                    rc, spec, ns, pos, quat),
                mount_body=f"{ns}fr3_link0",
                camera=("exo_camera_1", exo.camera_offset,
                        exo.camera_quaternion, exo.fov))
        except Exception as exc:
            # Report the fallback; snapshot_rendering records the stored reason
            # in the run artifacts, which do not capture stderr.
            import sys as _sys
            self._rig_fallback_reason = f"{type(exc).__name__}: {exc}"
            print(f"[render_rig] DROID rig unavailable — falling back to "
                  f"auto-frame: {type(exc).__name__}: {exc}",
                  file=_sys.stderr, flush=True)
            return None

    # --- filesystem roots (lazy, fail-open) -----------------------------
    def asset_root(self) -> Optional[Path]:
        try:
            from molmo_spaces.molmo_spaces_constants import ASSETS_DIR
            return Path(ASSETS_DIR)
        except Exception:
            return None

    def preset_root(self) -> Optional[Path]:
        # The prebuilt scenes root, the nearest analog to RoboEval presets.
        try:
            from molmo_spaces.molmo_spaces_constants import get_scenes_root
            return Path(get_scenes_root())
        except Exception:
            return None

    def task_library_root(self) -> Optional[Path]:
        # Task classes live in the cloned package; benchmark JSONs are remote.
        root = self._repo_root()
        if root is not None:
            cand = root / "molmo_spaces" / "tasks"
            if cand.exists():
                return cand
        return None

    # --- codegen string surfaces ---
    def codegen_preamble(self) -> str:
        return (
            "from __future__ import annotations\n"
            "import numpy as np\n"
            "from typing import Any, Dict\n"
            "import mujoco\n"
            "from molmo_spaces.tasks.task import BaseMujocoTask\n"
            "from molmo_spaces.env.env import BaseMujocoEnv, CPUMujocoEnv\n"
            "from molmo_spaces.env.data_views import MlSpacesObject\n"
            "from molmo_spaces.env.object_manager import ObjectManager\n"
            "from molmo_spaces.utils.mujoco_scene_utils import place_object_near\n\n"
        )

    def unseen_base_class_import(self) -> str:
        # MolmoSpaces articulation base class (Door subclasses it).
        return "from molmo_spaces.env.data_views import MlSpacesArticulationObject"

    def framework_imports(self) -> list:
        return [
            "from molmo_spaces.tasks.task import BaseMujocoTask",
            "from molmo_spaces.env.env import BaseMujocoEnv, CPUMujocoEnv",
            "from molmo_spaces.utils.mujoco_scene_utils import place_object_near",
        ]

    def base_class_decl(self) -> str:
        # No metric mixin: success is judge_success().
        return "BaseMujocoTask"

    def placement_setters(self) -> tuple:
        # Poses are mostly set by property assignment (body.position = ...), which
        # the literal-pose gate's call scan cannot see; only place_object_near is a call.
        return (_MOLMO_PLACE,)

    # --- IR vocabulary --------------------------------------------------
    def placement_style(self):
        # The harness owns placement: MolmoSpaces has no per-op placement verb, so
        # the compiler emits measured_prop_for + placement_ops, resolving bodies by
        # name. Without this, raw donors emit unparseable code.
        return "measured_raw"

    def placement_verbs(self):
        # No framework placement verbs: under measured_raw every op defaults to the
        # harness. Mapping ops to place_object_near would break that emit.
        return None

    def env_hooks(self):
        # Every key is required (else CompileError), so no framework silently
        # inherits RoboEval's engine calls. MolmoSpaces has no staged metrics.
        return {
            "metric_init": "",       # no metric init; SensorSuite is config-built
            "metric_step": "",       # no per-step metric accumulation
            "metric_stage": "",      # no staged success decomposition
            "metric_finalize": "",   # success is momentary judge_success(), not finalized
            "reset_super": "super().reset()",            # BaseMujocoTask.reset
            "preset_get": "self._env.object_managers[self._env.current_batch_index].get_objects_of_type([{cls}])[{index}]",  # per-batch managers: index by the current batch
            "mojo_handle": "self._env",                  # env bears mj_model/current_data
        }

    def gap_tokens(self):
        return None  # no symbolic gap vocabulary

    def direction_tokens(self):
        return None  # no symbolic direction vocabulary

    def predicate_vocabulary(self):
        return None  # no @measured_predicate marker DSL

    def surface_top_accessor(self):
        return None  # top z is computed; no named ".table_top" attribute

    def settle_exception_name(self):
        return None  # settle is a plain mj_step loop with no convergence exception

    def framework_api_block(self):
        # Prompt text for the model only. The "no robot handle" part matters: an
        # author reaching for one writes a check that silently passes.
        return (
            "<framework_api>\n"
            "TASK SHELL: `from molmo_spaces.tasks.task import BaseMujocoTask`; "
            "subclass it and implement reset(stage=None), judge_success(), "
            "get_task_description(), get_reward(), and "
            "_create_sensor_suite_from_config(). Native step does not call "
            "_on_step; it calls judge_success via get_and_cache_all_step_information "
            "after each policy action (also at reset). This is not physics-substep "
            "contact sampling. validate_task_draft appends "
            "the task-local RoboCommonsPredicateTaskConfig companion unless authored already. "
            "Keep its native task-specific fields when needed. The explicit export "
            "consumer loads it via task_config_cls; do not mutate host registries "
            "or register at module import. Declare _ROBOCOMMONS_SCENE or _ROBOCOMMONS_PRESET with "
            "_ROBOCOMMONS_SCENE_PROPS; reserve ROBOCOMMONS_CONFIG_NAME for an actual "
            "native experiment config.\n"
            "SCENE: build_preset_env_kwargs(preset, robot=, fixtures=, "
            "scene_props=, donor_sources=, donor_rest_quats=, prune_native_clutter=).\n"
            "COMPATIBILITY PREDICATES (robocommons.core.placement_ops, over MeasuredProp):\n"
            "  is_on(prop, support) · is_inside(prop, container) ·\n"
            "  is_beside(prop, ref, direction=None) · is_at_state(prop, state) ·\n"
            "  is_oriented(prop, target) · is_rotated(prop, degrees) ·\n"
            "  is_released(prop)\n"
            "Tool contact: tool.is_colliding(target).\n"
            "Each reads state at call time; a geometric relation is not proof of "
            "physical support, rest or interaction. Inspect the exact helper and "
            "its native caller before relying on that distinction. Native scene "
            "support/contact helpers live in molmo_spaces.utils.mujoco_scene_utils; "
            "inspect their argument types and measured result rather than "
            "reimplementing them from a name.\n"
            "ROBOT ACCESS: the task has no direct self.robot/holding API. Native\n"
            "tasks use task.env.current_robot.robot_view; raw scratch scenes\n"
            "expose MjModel/MjData, not the full CPUMujocoEnv interface. Inspect\n"
            "native RobotView/config/kinematics utilities and their callers when\n"
            "needed. is_released measures the actuated tree; missing attributes\n"
            "must never default a success condition to True.\n"
            "</framework_api>"
        )


    def utility_modules(self):
        return [
            "molmo_spaces.utils.mujoco_scene_utils",
            "molmo_spaces.utils.sampler_utils",
            "molmo_spaces.utils.articulation_utils",
            "molmo_spaces.utils.grasp_sample",
            "molmo_spaces.utils.grasps",
            "molmo_spaces.robots.robot_views.abstract",
            "molmo_spaces.kinematics.mujoco_kinematics",
        ]

    def project_namespaces(self):
        return ("molmo_spaces", "robocommons")

    def import_rewrites(self):
        return ()

    # --- asset / sandbox discovery --------------------------------------
    def prop_package(self):
        # Props are runtime MjData views, so return the data-view module if installed.
        try:
            import molmo_spaces.env.data_views as views
            return views
        except Exception:
            return None

    def _repo_root(self) -> Optional[Path]:
        from robocommons import _detect_pkg_root
        return _detect_pkg_root("molmo_spaces")

    def sandbox_pythonpath(self) -> Optional[Path]:
        return self._repo_root()

    def sandbox_writable_subtrees(self) -> list:
        return []

    @property
    def scene_disableflags(self) -> int:
        """``mjDSBL_NATIVECCD``, OR-ed into every composed task scene.

        With MuJoCo's native CCD, library objects that have a single convex
        collider rest on two contacts and sink into box counters; libccd rests
        them on the surface. Set per scene; the installed MolmoSpaces library
        is not changed."""
        import mujoco
        return int(getattr(mujoco.mjtDisableBit, "mjDSBL_NATIVECCD", 0))

    def install_asset(self, uid: str) -> dict:
        """Install one native object package and its grasps with MolmoSpaces'
        resource manager; returns ``{"uid", "xml_path"}``. Called from the MCP
        server process, because the sandbox that runs task code has no network."""
        from molmo_spaces.utils.lazy_loading_utils import install_uid
        return {"uid": uid, "xml_path": str(install_uid(uid))}

    def scene_asset_dir(self) -> Optional[str]:
        """Directory the native scene's relative asset paths resolve against.

        Set by :meth:`scene_for_preset` for a native house. The bundle writer
        copies assets from it so the exported ``scene.xml`` loads on its own.
        None until a native preset has been composed in this process."""
        d = getattr(self, "_scene_asset_dir", None)
        return str(d) if d else None


__all__ = ["MolmoSpacesDescriptor"]


# ── Native helpers the descriptor calls ──────────────────────────────────────


@lru_cache(maxsize=4)
def _native_floor_points(path: str, radius: float, modified_ns: int):
    """Free floor (x, y) points from a native scene map, dilated by ``radius`` metres.

    ``modified_ns`` is part of the cache key so an edited map is reloaded.
    """
    from molmo_spaces.utils.scene_maps import iTHORMap, ProcTHORMap

    cls = iTHORMap if "ithor" in Path(path).parts else ProcTHORMap
    return cls.load(path, agent_radius=radius).get_free_points()[:, :2]


def _camera_system():
    """The upstream DROID camera rig (left shoulder + wrist)."""
    from molmo_spaces.configs.camera_configs import FrankaDroidCameraSystem

    return FrankaDroidCameraSystem()
