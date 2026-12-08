"""The RoboEval framework descriptor, and the RoboEval API text the authoring model reads.

RoboEval is the framework used when none is selected. The descriptor
implements the contract in ``core/framework.py``;
docs/framework_onboarding.md covers automatic discovery and hand-written
descriptors. RoboEval is imported inside methods, so other
frameworks load without it. The checkout is found by ``_detect_pkg_root``,
which honors ``ROBOEVAL_REPO_ROOT``.

Sections, in order: the descriptor class; the API block for authoring and fix
prompts, which ``framework_api_block`` returns; the hand-written conventions
appended to that block.

The class's members, by job:
  Booting and stepping envs: ``is_target_env``, ``validate_robot``,
    ``instantiate_env``, ``runtime_python``, ``settle``, ``step_physics``,
    ``physics_handle``, ``capture_integration_state``,
    ``restore_integration_state``, ``repro_provenance``.
  Robot, reach and workspace: ``clear_robot_from_workspace``,
    ``robot_base_body_id``, ``ik_feasible``, ``_bind_single_workspace``.
  Probing and prop geometry: ``build_probe_env``, ``probe_provenance``,
    ``camera_geometry``, ``world_aabb``, ``measure_support_region``,
    ``frame_conventions``.
  Rendering: ``render_rig_rgb``, ``rig_camera``.
  Presets and assets: ``asset_root``, ``preset_root``, ``preset_asset_types``,
    ``task_library_root``, ``register_builtin_assets``, ``prop_package``.
  Task code the compiler emits: ``codegen_preamble``, ``framework_imports``,
    ``base_class_decl``, ``unseen_base_class_import``,
    ``invariant_task_methods``, ``env_hooks``.
  Placement and orientation hooks: ``placement_verbs`` (None: the compiler's
    defaults are RoboEval's), ``orientation_codegen``, ``placement_setters``,
    ``gap_tokens``, ``direction_tokens``, ``predicate_vocabulary``,
    ``surface_top_accessor``, ``settle_exception_name``.
  Prompts for the authoring model: ``framework_api_block``,
    ``utility_modules``, ``project_namespaces``, ``import_rewrites``.
  Sandbox: ``sandbox_pythonpath``, ``sandbox_writable_subtrees``.
"""
from __future__ import annotations

from contextlib import suppress
from pathlib import Path
from typing import Any, Dict, Optional


# ── The descriptor ───────────────────────────────────────────────────────────


class RoboEvalDescriptor:
    """Framework descriptor for RoboEval, the framework used when none is selected."""

    # No clone_native_subtree: registered recipes construct N instances natively.

    name = "roboeval"
    uri_scheme = "roboeval"

    # --- env identity + lifecycle ---------------------------------------
    def is_target_env(self, cls: type) -> bool:
        return any(c.__name__ == "RoboEvalEnv" for c in getattr(cls, "__mro__", ()))

    def invariant_task_methods(self) -> list[str]:
        """RoboEvalEnv.terminate already combines success with native _fail."""
        return ["def _fail(self):\n"
                "    return not self._check_constraints() or super()._fail()"]

    def validate_robot(self, robot):
        if robot not in (None, "", "SinglePanda", "panda", "SinglePandaDroid", "droid", "Droid"):
            raise ValueError(f"Unsupported RoboEval robot {robot!r}; choose SinglePanda or SinglePandaDroid")

    def instantiate_env(self, cls: type, *, resolution: tuple = (1200, 1200),
                        workspace: Optional[Any] = None,
                        seed: int = 0, render: bool = True,
                        robot: Optional[str] = None,
                        robot_pose: Optional[dict] = None) -> Any:
        from roboeval.action_modes import JointPositionActionMode
        from roboeval.robots.configs.panda import SinglePanda, SinglePandaDroid
        from roboeval.utils.observation_config import (
            CameraConfig, ObservationConfig,
        )

        from robocommons.core.env import genv as _genv_rig
        from robocommons.core.framework import task_attr
        # Explicit selection wins over task/config hints; native DROID is the default.
        _rig = str(robot or task_attr(cls, "_ROBOCOMMONS_ROBOT")
                   or _genv_rig("ROBOT_RIG", None) or "")
        self.validate_robot(_rig)
        _robot_cls = {"SinglePanda": SinglePanda, "panda": SinglePanda,
                      "SinglePandaDroid": SinglePandaDroid,
                      "droid": SinglePandaDroid,
                      "Droid": SinglePandaDroid}.get(_rig, SinglePandaDroid)

        obs_cfg = ObservationConfig(
            cameras=[
                CameraConfig(
                    name="external", rgb=True, depth=False,
                    resolution=resolution,
                ),
            ] if render else [],
            proprioception=False, privileged_information=False,
        )
        # start_seed sets the first reset's seed and the seed chain after it.
        env = cls(
            action_mode=JointPositionActionMode(
                floating_base=False, absolute=True,
                block_until_reached=False,
            ),
            observation_config=obs_cfg,
            start_seed=int(seed),
            robot_cls=_robot_cls,
        )
        if robot_pose is None:
            robot_pose = task_attr(cls, "_ROBOCOMMONS_ROBOT_POSE")
        if robot_pose is not None:
            import math
            import numpy as np
            from robocommons.domains.manifest.schema import RobotPoseSpec
            mount = RobotPoseSpec.model_validate(robot_pose)
            half_yaw = math.radians(mount.yaw_deg) / 2
            env.RESET_ROBOT_POS = np.asarray(mount.position, dtype=float)
            env.RESET_ROBOT_QUAT = np.array([math.cos(half_yaw), 0., 0., math.sin(half_yaw)])
            env._ROBOCOMMONS_ROBOT_POSE = mount.model_dump()
        # Bound placements to the manifest workspace; set before reset() so the
        # first _on_reset() already uses it.
        _bounds = None
        if workspace is not None:
            from robocommons.core.framework import resolve_workspace_bounds
            _bounds = resolve_workspace_bounds(workspace)
            if _bounds is not None and hasattr(env, "set_workspace_bounds"):
                env.set_workspace_bounds(_bounds)
        self._bind_single_workspace(env)
        # Fix the home pose and reachable workspace before the first reset, so the
        # first episode samples the same bounds as later ones. Touch only robot
        # state here: no task reset hooks, no random draws.
        if _bounds is not None and robot_pose is None:
            env._mojo.physics.reset()
            env.robot.set_pose(env.RESET_ROBOT_POS, env.RESET_ROBOT_QUAT)
            env.robot.reset_pose()
            env._mojo.physics.forward()
            self.clear_robot_from_workspace(env, _bounds)
        env.reset(seed=int(seed))
        return env

    # --- probe / discovery seams ----------------------------------------
    # Shared by build_probe_env and probe_provenance, so a rig change re-keys the probe cache.
    _PROBE_OBS_CAMERA = "external"

    def build_probe_env(self, prop_class: type) -> Any:
        # Scratch scene for unseen-asset discovery.
        from roboeval.action_modes import JointPositionActionMode
        from roboeval.const import PRESETS_PATH
        from roboeval.envs.props.tables import Table
        from roboeval.robots.configs.panda import SinglePanda
        from roboeval.roboeval_env import RoboEvalEnv
        from roboeval.utils.observation_config import (
            CameraConfig, ObservationConfig,
        )

        class _AssetProbeTask(RoboEvalEnv):
            # The probe needs a surface; bimanual_setup provides the framework Table.
            _PRESET_PATH = PRESETS_PATH / "bimanual_setup.yaml"
            USE_TEMPORAL_SUCCESS = False

            def _initialize_env(self):  # noqa: D401
                self.table = self._preset.get_props(Table)[0]
                self.probe_asset = prop_class(self._mojo, env=self)

            def _on_reset(self):
                # Props without place_on (zones, fixtures) keep their spawn pose.
                if hasattr(self.probe_asset, "place_on"):
                    self.probe_asset.place_on(self.table, settle=True)

            def _success(self) -> bool:
                return False

        obs_config = ObservationConfig(
            cameras=[CameraConfig(
                name=self._PROBE_OBS_CAMERA, rgb=True, depth=False, resolution=(64, 64),
            )],
            proprioception=False,
            privileged_information=False,
        )
        env = _AssetProbeTask(
            action_mode=JointPositionActionMode(
                floating_base=False, absolute=True, block_until_reached=False,
            ),
            observation_config=obs_config,
            start_seed=0,
            robot_cls=SinglePanda,
        )
        self._bind_single_workspace(env)
        env.reset()
        return env

    @staticmethod
    def _bind_single_workspace(env: Any) -> None:
        """Use the sole preset support surface when no workspace was chosen."""
        if getattr(env, "_workspace_binding", None):
            return
        with suppress(Exception):
            surfaces = [
                prop for prop in env._preset.get_props()
                if hasattr(type(prop), "surface_z")
            ]
            if len(surfaces) != 1:
                return
            surface = surfaces[0]
            body = str(surface.body.mjcf.full_identifier)
            if body:
                env._workspace_binding = {
                    "word": type(surface).__name__, "body": body, "kind": "top"
                }

    def camera_geometry(self) -> Optional[Any]:
        try:
            from roboeval.utils import camera_geometry
            return camera_geometry
        except Exception:
            return None

    def rig_camera(self) -> str:
        """Name of RoboEval's calibrated third-person observation camera."""
        return self._PROBE_OBS_CAMERA

    def render_rig_rgb(self, env: Any, *, size: tuple = (1200, 1200),
                       base_pose=None):
        """Native external camera at its calibrated aspect, without image resizing."""
        from roboeval.robots.configs.panda import EXTERNAL_CAMERA_RESOLUTION
        from robocommons.core.scene_assembly import _render_raw_rgb

        w = int(size[0])
        h = round(w * EXTERNAL_CAMERA_RESOLUTION[1] / EXTERNAL_CAMERA_RESOLUTION[0])
        model, data = env._mojo.model, env._mojo.data
        # Grow the offscreen buffer; clamping width or height alone would change the FOV.
        model.vis.global_.offwidth = max(model.vis.global_.offwidth, w)
        model.vis.global_.offheight = max(model.vis.global_.offheight, h)
        return _render_raw_rgb(model, data, camera=env._cameras_map["external"][0],
                               size=(w, h))

    def runtime_python(self) -> Optional[str]:
        """None: RoboEval runs in the current interpreter, so the sandbox uses
        ``sys.executable``. Onboarded frameworks return their own interpreter."""
        return None

    def probe_provenance(self) -> Optional[Dict[str, Any]]:
        """The probe env's robot and observation camera, for the probe-cache key.

        Changing either re-keys the cached ``camera_view`` prior. Reads the
        config module constant without booting the robot. Returns None if
        RoboEval cannot be imported."""
        try:
            # SinglePanda.config is a property returning this constant; read it without booting.
            from roboeval.robots.configs.panda import (
                SinglePanda, PANDA_CONFIG_WITH_PANDA_GRIPPER_SINGLE,
            )
            cams = getattr(PANDA_CONFIG_WITH_PANDA_GRIPPER_SINGLE, "cameras", None)
            obs = cams.get(self._PROBE_OBS_CAMERA) if isinstance(cams, dict) else None
            return {"robot": SinglePanda.__name__, "observation_camera": obs}
        except Exception:
            return None

    def settle(self, env: Any, *, max_steps: int = 0, strict: bool = False) -> dict:
        from roboeval.utils import settle_policy
        kwargs: Dict[str, Any] = {
            "max_steps": int(max_steps) or settle_policy.RUNTIME_MAX_STEPS,
            "past_n": settle_policy.snapshot_past_n(),
            "strict": bool(strict),
        }
        steps = env.settle_environment(**kwargs)
        return {
            "settle_steps": steps,
            "converged": steps < kwargs["max_steps"],
            "past_n": kwargs["past_n"],
        }

    def step_physics(self, env: Any, n_steps: int) -> None:
        for _ in range(int(n_steps)):
            env._mojo.physics.step()

    def capture_integration_state(self, env: Any):
        # Bit-exact mjSTATE_INTEGRATION capture.
        from roboeval.utils.keyframe import capture_integration_state
        return capture_integration_state(self.physics_handle(env))

    def restore_integration_state(self, env: Any, keyframe: Any) -> None:
        from roboeval.utils.keyframe import restore_integration_state
        restore_integration_state(self.physics_handle(env), keyframe)

    def world_aabb(self, prop: Any):
        # World AABB over a prop's geoms.
        from roboeval.utils.support import _world_aabb
        return _world_aabb(prop)

    def measure_support_region(self, prop: Any):
        # Measured top-surface region of a prop, world frame.
        from roboeval.utils.support import measure_support_region
        return measure_support_region(prop)

    def frame_conventions(self, class_name: str) -> Optional[Dict[str, Any]]:
        # FACE_GLYPH_CONVENTIONS from the class or its module; None if absent.
        with suppress(Exception):
            import sys
            from robocommons.assets.resolve import resolve_prop_class
            cls, _mod = resolve_prop_class(class_name)
            if cls is None:
                return None
            for holder in (cls, sys.modules.get(getattr(cls, "__module__", ""))):
                conv = getattr(holder, "FACE_GLYPH_CONVENTIONS", None)
                if isinstance(conv, dict) and conv:
                    return dict(conv)
        return None

    def repro_provenance(self) -> Dict[str, Any]:
        # Settle settings recorded in the run's repro block.
        try:
            from roboeval.utils import settle_policy
            return {"settle_policy": {
                "runtime_past_n": settle_policy.runtime_past_n(),
                "snapshot_past_n": settle_policy.snapshot_past_n(),
            }}
        except Exception:
            return {}

    # --- filesystem roots (lazy) ----------------------------------------
    def asset_root(self) -> Optional[Path]:
        try:
            from roboeval.const import ASSETS_PATH
            return Path(ASSETS_PATH)
        except Exception:
            return None

    def preset_root(self) -> Optional[Path]:
        try:
            from roboeval.const import PRESETS_PATH
            return Path(PRESETS_PATH)
        except Exception:
            return None

    def preset_asset_types(self, preset: str) -> tuple[type, ...]:
        """Read native preset order and class resolution without booting physics."""
        from yaml import safe_load
        import roboeval.envs.props as props_module
        from roboeval.roboeval_env import RoboEvalEnv
        from roboeval.utils.shared import find_class_in_module

        def prop_types(config):
            cls = find_class_in_module(props_module, config["type"])
            if cls is not None:
                yield cls
                for child in config.get("children", ()):
                    yield from prop_types(child)

        def read(path):
            with path.open() as stream:
                config = safe_load(stream)
            for include in config.get("include", ()):
                yield from read(path.parent / include)
            for prop in config.get("props", ()):
                yield from prop_types(prop)

        path = self.preset_root() / (preset if preset.endswith(".yaml") else preset + ".yaml")
        return tuple(read(RoboEvalEnv._resolve_preset_path(path)))

    def task_library_root(self) -> Optional[Path]:
        root = self._repo_root()
        if root:
            cand = root / "roboeval" / "envs" / "task_library"
            if cand.exists():
                return cand
        return None

    def framework_api_block(self) -> Optional[str]:
        """RoboEval API text for authoring and fix prompts; ``""`` on any error,
        so a failure here never blocks authoring."""
        try:
            return build_framework_api_block()
        except Exception:
            return ""


    def settle_exception_name(self) -> str:
        """Name of RoboEval's settle failure (``roboeval/envs/props/prop.py``).

        The validator looks for this name in sandbox error text, where only
        ``repr(exc)`` survives, to turn a reset failure into a placement fix."""
        return "SettleNonConvergent"

    def register_builtin_assets(self, registry) -> None:
        """Seed RoboEval's built-in asset catalog.

        Called by ``AssetRegistry.__init__`` when RoboEval is the active
        framework; core holds no framework asset data."""
        from robocommons.frameworks.roboeval.seed_assets import seed_roboeval_assets
        seed_roboeval_assets(registry, descriptor=self)

    # --- hydration / validation neutral seams ---------------------------
    def utility_modules(self) -> list[str]:
        """Native modules the Claude author may inspect on demand."""
        return [
            "roboeval.utils.env_utils",
            "roboeval.utils.physics_utils",
            "roboeval.utils.cube_factory",
        ]

    def project_namespaces(self) -> tuple:
        return ("roboeval", "robocommons")

    def import_rewrites(self) -> tuple:
        # Authors often write roboeval.<pkg>.roboeval_env; the module is roboeval.roboeval_env.
        import re as _re
        return (
            (_re.compile(r"\broboeval\.\w+\.roboeval_env\b"),
             "roboeval.roboeval_env"),
        )

    # --- codegen string surfaces ----------------------------------------
    def framework_imports(self) -> list[str]:
        """Framework-specific task-class imports for SceneCompiler emission."""
        return [
            "from roboeval.roboeval_env import RoboEvalEnv",
            "from roboeval.const import PRESETS_PATH",
            "from roboeval.utils.metric_rollout import MetricRolloutEval",
        ]

    def base_class_decl(self) -> str:
        """Class base tuple fragment used by emitted task classes."""
        return "RoboEvalEnv, MetricRolloutEval"

    def placement_setters(self) -> tuple:
        """World-pose setters that ``core.gates.spatial_analyzer`` scans for literal poses."""
        return ("set_pose", "place_at_pose", "set_position")

    def physics_handle(self, env: Any) -> Any:
        """The env's dm_control physics, which ``robocommons.core.stability``
        reads velocities and contacts from."""
        return env._mojo.physics

    def clear_robot_from_workspace(self, env: Any, workspace: Any = None) -> bool:
        """Turn the fixed robot base to face the workspace; clamp the workspace to reach.

        Optional member, read with ``getattr``. ``workspace`` is
        ``((x_lo, x_hi), (y_lo, y_hi))`` in world metres, with the robot on the
        ``x_lo`` side. The base is yawed with the robot's own ``set_pose`` (the
        call ``env.reset`` makes) and the pose is stored in
        ``RESET_ROBOT_POS``/``RESET_ROBOT_QUAT`` for later resets. The base is
        never translated: it is a fixed mount, and validation checks reach from
        where it actually is.

        If the arm's geoms extend past ``x_lo - 0.10`` and the far edge is
        beyond 0.9 x the FK-sampled reach (``measured_horizontal_reach``), the
        workspace is clamped with ``reach_clamped_rect``. Robot geoms are found
        by walking ``body_parentid`` up to the base body. No randomness.

        Does nothing if the env has a fixed ``_ROBOCOMMONS_ROBOT_POSE``. Returns True
        if the base was turned or the arm overlapped the near edge, False
        otherwise or on any error.
        """
        from robocommons.core.framework import task_attr
        if task_attr(env, "_ROBOCOMMONS_ROBOT_POSE") is not None:
            return False
        import numpy as np
        try:
            robot = getattr(env, "robot", None)
            if robot is None or not hasattr(robot, "set_pose") or not workspace:
                return False
            (wx0, wx), _wy = workspace  # wx0 is the near edge
            phys = self.physics_handle(env)
            m = getattr(phys.model, "ptr", phys.model)
            d = getattr(phys.data, "ptr", phys.data)
            base_id = int(phys.bind(robot.pelvis.mjcf).element_id)  # robot base body

            # Yaw the base to face the workspace centre before measuring reach.
            # Reach checks are rotation-symmetric, so they pass a robot facing
            # away; this runs even when the arm is already clear of the workspace.
            base = np.asarray(robot.pelvis.get_position(), dtype=float)
            quat = np.asarray(robot.pelvis.get_quaternion(), dtype=float)
            _yc = _wy if isinstance(_wy, (tuple, list)) else (_wy, _wy)
            _cx = (float(wx0) + float(wx)) / 2.0
            _cy = (float(_yc[0]) + float(_yc[-1])) / 2.0
            _yaw = float(np.arctan2(_cy - base[1], _cx - base[0]))
            _fq = np.array([np.cos(_yaw / 2.0), 0.0, 0.0, np.sin(_yaw / 2.0)])
            turned = abs(float(np.dot(quat, _fq))) < 0.9999  # ~1.6° tolerance
            if turned:
                robot.set_pose(base, _fq)
                phys.forward()
            quat = _fq

            def _robot_body(bid: int) -> bool:
                for _ in range(64):
                    if bid == base_id:
                        return True
                    if bid <= 0:
                        return False
                    bid = int(m.body_parentid[bid])
                return False

            max_x = None
            for g in range(int(m.ngeom)):
                if _robot_body(int(m.geom_bodyid[g])):
                    gx = float(d.geom_xpos[g][0]) + float(m.geom_rbound[g])
                    max_x = gx if max_x is None else max(max_x, gx)
            if max_x is None:
                return False
            # Fixed 0.10 m margin; use a measured prop half-footprint
            # if tall goal props still graze the arm.
            clearance = 0.10
            shift = (float(wx0) - clearance) - max_x
            # Already clear: keep the turn only.
            if shift >= 0.0:
                if turned:
                    with suppress(Exception):
                        env.RESET_ROBOT_POS = base
                        env.RESET_ROBOT_QUAT = _fq
                return bool(turned)
            # The base is a fixed mount and is not slid back; validation checks
            # reach from its actual pose.
            new_base = np.array(base, dtype=float)
            # If the far edge is beyond 0.9 x measured (FK-sampled) reach, clamp the
            # workspace to the reach square, or warn when it cannot be clamped.
            from robocommons.core.control import measured_horizontal_reach
            reach = measured_horizontal_reach(m, d, base_id)
            _yf = _wy if isinstance(_wy, (tuple, list)) else (_wy, _wy)
            y_far = max(abs(float(_yf[0])), abs(float(_yf[-1])))
            far = float(np.hypot(float(wx) - float(new_base[0]),
                                 y_far - float(new_base[1])))
            if reach > 0.0 and far > 0.9 * reach:
                import sys
                # Clamp all four edges, or a far corner could stay out of reach.
                from robocommons.core.control import reach_clamped_rect
                _decl = ((float(wx0), float(wx)),
                         (float(_yf[0]), float(_yf[-1])))
                _clamped = reach_clamped_rect(
                    _decl, (float(new_base[0]), float(new_base[1])), reach)
                _sw = getattr(env, "set_workspace_bounds", None)
                if callable(_sw) and _clamped is not None:
                    with suppress(Exception):
                        _sw(_clamped)
                        print(f"[reach] workspace clamped to measured reach "
                              f"square: x {_decl[0]}→"
                              f"({_clamped[0][0]:.2f},{_clamped[0][1]:.2f}) "
                              f"y {_decl[1]}→"
                              f"({_clamped[1][0]:.2f},{_clamped[1][1]:.2f}) m "
                              f"(reach {reach:.2f}m from the fixed base "
                              f"[{float(new_base[0]):+.2f},"
                              f"{float(new_base[1]):+.2f}])",
                              file=sys.stderr, flush=True)
                else:
                    print(f"[reach] workspace far edge {far:.2f}m > measured "
                          f"arm reach {reach:.2f}m; the fixed base overlaps the "
                          f"near edge by {-shift:.2f}m — task may be IK-infeasible",
                          file=sys.stderr, flush=True)
            robot.set_pose(new_base, quat)
            # env.reset() re-applies RESET_ROBOT_POS/QUAT, so store the base
            # there to keep it for every later reset.
            with suppress(Exception):
                env.RESET_ROBOT_POS = new_base
                env.RESET_ROBOT_QUAT = quat
            phys.forward()
            return True
        except Exception:
            return False

    def robot_base_body_id(self, env: Any) -> Optional[int]:
        """The robot's base (pelvis) body id in the live model.

        Optional member. Robot clearance, reach and ``mujoco_robot_state`` walk
        the robot's subtree from this body. Returns None on error, which makes
        robot-aware checks pass vacuously."""
        try:
            robot = getattr(env, "robot", None)
            if robot is None:
                return None
            phys = self.physics_handle(env)
            return int(phys.bind(robot.pelvis.mjcf).element_id)
        except Exception:
            return None

    def ik_feasible(self, env: Any, point: Any) -> Optional[bool]:
        """Whether an arm can reach world ``point``, position only, within 5e-3 m.

        Runs ``qpos_from_site_pose`` on each arm site of
        ``env.inverse_kinematics`` and returns True if any arm reaches. The
        solver is called directly because ``solve_arms_only`` hides its success
        flag. IK changes qpos, so the solver's state is restored afterwards.
        Returns None when there is no solver or on error; the reach gate does
        not count None as reachable."""
        try:
            import mujoco
            import numpy as np
            from dm_control.utils.inverse_kinematics import qpos_from_site_pose
            ik = getattr(env, "inverse_kinematics", None)
            sites = getattr(ik, "_arm_sites", None) or []
            physics = getattr(ik, "_physics", None)
            if not sites or physics is None:
                return None
            m = getattr(physics.model, "ptr", physics.model)
            d = getattr(physics.data, "ptr", physics.data)
            spec = mujoco.mjtState.mjSTATE_INTEGRATION
            snap = np.empty(mujoco.mj_stateSize(m, spec), dtype=np.float64)
            mujoco.mj_getState(m, d, snap, spec)
            root = physics.bind(ik._root_body)
            original_position, original_quaternion = root.pos.copy(), root.quat.copy()
            try:
                # The IK solver has its own Physics copy: sync base pose and arm
                # state into it. Root pos/quat are not in mjSTATE_INTEGRATION, so
                # they are restored separately.
                robot = env.robot
                root.pos = robot.pelvis.get_position()
                root.quat = robot.pelvis.get_quaternion()
                # Match arm joints by name; the copy may include passive gripper joints.
                live = self.physics_handle(env)
                live_data = getattr(live.data, "ptr", live.data)
                arm_qpos = np.concatenate([
                    live_data.joint(joint.name.replace("\\", "/")).qpos
                    for joint in ik._arm_joints
                ])
                joints = physics.bind(ik._arm_joints)
                joints.qpos = arm_qpos
                joints.qvel = np.zeros_like(arm_qpos)
                joints.qacc = np.zeros_like(arm_qpos)
                physics.forward()
                live_seed = np.empty_like(snap)
                mujoco.mj_getState(m, d, live_seed, spec)
                target = np.asarray(point, dtype=float).reshape(3)
                # Any arm reaching counts; restore state between solves.
                for _site in sites:
                    res = qpos_from_site_pose(
                        physics=physics, site_name=_site.name,
                        target_pos=target, target_quat=None,
                        tol=5e-3, max_steps=100, inplace=True)
                    ok = bool(getattr(res, "success", False))
                    mujoco.mj_setState(m, d, live_seed, spec)
                    mujoco.mj_forward(m, d)
                    if ok:
                        return True
                return False
            finally:
                root.pos, root.quat = original_position, original_quaternion
                mujoco.mj_setState(m, d, snap, spec)
                mujoco.mj_forward(m, d)
        except Exception:
            return None

    # --- IR vocabulary -------------------------------------------------------
    def orientation_codegen(self):
        """Native API bindings; reusable orientation semantics live in the compiler."""
        from robocommons.frameworks.roboeval.orientation import support_methods

        return {
            "helpers": support_methods(),
            "quaternion": "{prop}.body.get_quaternion()",
            "position": "{prop}.body.get_position()",
            "stable_poses": "{prop}.stable_orientations",
            "place": "{prop}.place_on({surface}, position={position}, quat={quat}, settle=False)",
            "settle": "self.settle_environment(max_steps=300, strict=True, recover_fallen=False)",
            "support": "self._orientation_native_support({prop}, {surface})",
            "height": "self._orientation_native_height({prop}, {quat})",
            "contact": "{prop}.is_colliding({surface})",
        }

    def placement_verbs(self):
        """None: the compiler's default op-to-method map
        (``scene_compiler._OP_PRIMITIVE_METHODS``) is RoboEval's."""
        return None

    def env_hooks(self):
        """Native lifecycle fragments, including fixed mounts in exported tasks."""
        from robocommons.core.compiler.compiler_tables import _ENV_HOOKS_DEFAULT
        return {**_ENV_HOOKS_DEFAULT, "robot_pose_init": (
            "import numpy as np\n"
            "self.RESET_ROBOT_POS = np.array({position!r}, dtype=float)\n"
            "self.RESET_ROBOT_QUAT = np.array({quaternion!r}, dtype=float)"
        )}

    def gap_tokens(self):
        """The framework's symbolic gap-token set (PlacementMixin.GAP_TOKENS).
        None → caller falls back to its mirrored literal."""
        try:
            from roboeval.envs.props.prop import PlacementMixin
            return frozenset(PlacementMixin.GAP_TOKENS)
        except Exception:
            return None

    def direction_tokens(self):
        """The framework's world and robot-view direction-token set."""
        try:
            from roboeval.utils.geometry_mixin import GeometryMixin
            return (
                frozenset(GeometryMixin._DIRECTION_VECTORS.keys())
                | frozenset(GeometryMixin._ROBOT_FRAME_TOKENS)
            )
        except Exception:
            return None

    def predicate_vocabulary(self):
        """Names of GeometryMixin's ``@measured_predicate`` methods.

        Same scan the API prompt block uses, so validator and prompt agree.
        None (scan failed or found nothing) skips predicate-name validation."""
        try:
            from robocommons.frameworks.onboarding.module_introspector import _marked_predicate_names
            names = _marked_predicate_names(
                "roboeval.utils.geometry_mixin.GeometryMixin"
            )
            return frozenset(names) if names else None
        except Exception:
            return None

    def surface_top_accessor(self) -> str:
        """``table_top``: the attribute holding a Table's top contact geom,
        which constraint checks render as ``<surface>.table_top``."""
        return "table_top"

    def codegen_preamble(self) -> str:
        return "from __future__ import annotations\n" + \
    "import numpy as np\n" + \
    "from typing import Dict\n" + \
    "import re\n" + \
    "from mojo.elements import Body, Geom\n" + \
    "from mojo.elements.consts import GeomType\n" + \
    "import string\n" + \
    "from pyquaternion import Quaternion\n" + \
    "from roboeval.roboeval_env import RoboEvalEnv\n" + \
    "from roboeval.const import PRESETS_PATH, HandSide\n" + \
    "from roboeval.envs.props.items import GoalPatch, ColoredCube\n" + \
    "from roboeval.envs.props.tables import Table\n" + \
    "from roboeval.utils.env_utils import get_random_points_on_plane\n" + \
    "from roboeval.utils.metric_rollout import MetricRolloutEval\n" + \
    "from roboeval.utils.physics_utils import distance\n" + \
    "from roboeval.utils.cube_factory import ensure_cubes\n" + \
    "from roboeval.envs.props.semantic_cube import SemanticCube\n\n"

    def unseen_base_class_import(self) -> str:
        return "from roboeval.envs.props.articulate import ModularArticulateObject"

    # --- asset / sandbox discovery (lazy) -------------------------------
    def prop_package(self):
        """The package scanned for prop classes (``roboeval.envs.props``), or
        None if it cannot be imported."""
        try:
            import roboeval.envs.props as props_pkg
            return props_pkg
        except Exception:
            return None

    def _repo_root(self) -> Optional[Path]:
        from robocommons import _detect_pkg_root
        return _detect_pkg_root("roboeval")

    def sandbox_pythonpath(self) -> Optional[Path]:
        """RoboEval checkout root, put on the sandbox PYTHONPATH so authored
        tasks can import ``roboeval``. Found by ``_detect_pkg_root``, which
        honors ``ROBOEVAL_REPO_ROOT``."""
        return self._repo_root()

    def sandbox_writable_subtrees(self) -> list:
        """Directories the macOS sandbox lets tasks write to: the folder where
        ``cube_factory`` generates letter cubes."""
        root = self._repo_root()
        if root is None:
            return []
        return [str(root / "roboeval" / "envs" / "xmls" / "props" / "cube" / "ordered_cubes")]


__all__ = ["RoboEvalDescriptor"]


# ── The API block for authoring and fix prompts ──────────────────────────────


# Reached only through framework_api_block(), so other frameworks never see this text.
from robocommons.frameworks.onboarding.module_introspector import (
    _marked_predicate_names,
    build_api_block,
)


def build_framework_api_block(
    *, max_chars: int = 6000, domain: Optional[str] = None,
) -> str:
    """RoboEval API reference for the authoring and fix prompts.

    A ``<framework_api>`` block with three sections, in order:

    1. ROBOEVAL_ENV_LIFECYCLE: the RoboEvalEnv hooks a task overrides.
    2. DISCOVERY_HELPERS: GeometryMixin predicates (``self.is_on``,
       ``self.fit_line``, ``self.centroid``, ...) to build success checks from.
    3. PLACEMENT_TOKENS: the gap and direction strings placement calls accept.

    Signatures are read from the installed classes, so the text follows
    RoboEval; a class that fails to import drops its section. ``max_chars``
    caps this block only; the default leaves room for all three sections. Then come a ``<construction_contract>`` block from
    :func:`build_framework_conventions_block` and any learned predicates for
    ``domain`` (see ``module_introspector.build_api_block``).
    """
    # Private lifecycle hooks must be listed explicitly; rarely overridden
    # ones (_fail, _reward, _on_step) are left out to save budget.
    LIFECYCLE_INCLUDES = {
        "_initialize_env", "_on_reset", "_set_goal_state", "_success",
        "_metric_init", "_metric_stage", "_metric_finalize",
        "settle_environment",
    }
    # Collected from @measured_predicate-tagged methods; the static set is
    # used when the class cannot be imported or has no tags.
    _STATIC_DISCOVERY_FALLBACK = {
        "centroid", "is_on", "is_supported", "fit_line", "fit_grid",
        "fit_circle", "cluster_z_levels", "infer_support_chain",
        "scatter_on", "place_in_grid", "place_in_line",
        "is_left_of", "is_right_of", "is_in_front_of", "is_behind",
        "is_between", "is_aligned",
    }
    DISCOVERY_INCLUDES = _marked_predicate_names(
        "roboeval.utils.geometry_mixin.GeometryMixin"
    ) or _STATIC_DISCOVERY_FALLBACK
    # Placement primitives are omitted: per-asset facts already list them.
    # Conventions go in extra_tail, which is added after truncation.
    return build_api_block(
        sections=[
            # 1. Lifecycle hooks
            {
                "title": "ROBOEVAL_ENV_LIFECYCLE (override these in your task class):",
                "cls_path": "roboeval.roboeval_env.RoboEvalEnv",
                "include": LIFECYCLE_INCLUDES,
            },
            # 2. Discovery helpers (GeometryMixin, inherited by RoboEvalEnv)
            {
                "title": "DISCOVERY_HELPERS (call as self.<helper>() — compose predicates):",
                "cls_path": "roboeval.utils.geometry_mixin.GeometryMixin",
                "include": DISCOVERY_INCLUDES,
                "banner_note": (
                    "  PREFER these in _success() over hand-writing position math "
                    "(e.g. `prop_a.x < prop_b.x`). They share the SAME frame as "
                    "place_beside, so 'behind'/'left' mean the same when you PLACE and "
                    "when you VERIFY — do not redefine a private _is_behind/_is_aligned.\n"
                ),
            },
            # 3. Placement tokens
            {
                "text": (
                    "PLACEMENT_TOKENS (string vocabularies for gap + direction kwargs):\n"
                    "  gap: 'touching' | 'gripper_clearance' | 'one_footprint' "
                    "| 'two_footprints' | 'safe'\n"
                    "    touching = r_self + r_other (centers separated by combined radii)\n"
                    "    gripper_clearance = touching + 0.02 (room for gripper fingers)\n"
                    "    one_footprint = 2 * touching ; two_footprints = 4 * touching\n"
                    "    safe = touching + 0.04 (one small-prop buffer; place_on default)\n"
                    "  direction: '+x' | '-x' | '+y' | '-y' | '+z' | '-z' | 'up' | 'down'\n"
                    "    robot-view aliases use the view from the robot base toward "
                    "the selected workspace: forward/back/behind go deeper into "
                    "the workspace; front points toward the robot; left/right are "
                    "from that same view"
                ),
            },
        ],
        extra_tail=build_framework_conventions_block(),
        max_chars=max_chars,
        domain=domain,
    ).replace("on the table", "on the base surface")


# ── Hand-written conventions appended to the API block ───────────────────────


def build_framework_conventions_block() -> str:
    """Hand-written RoboEval conventions that introspection cannot show.

    Import paths, base classes, the preset path, fetching preset-provided
    props, the pose API and task-owned episode state. Never truncated.
    """
    return (
        "FRAMEWORK CONVENTIONS (curated):\n"
        "  REQUIRED imports (use EXACTLY these module paths — do NOT guess\n"
        "  another, e.g. roboeval.envs.base does NOT exist):\n"
        "    from roboeval.roboeval_env import RoboEvalEnv\n"
        "    from roboeval.utils.metric_rollout import MetricRolloutEval\n"
        "    from roboeval.const import PRESETS_PATH\n"
        "  Class inheritance: class <Task>(RoboEvalEnv, MetricRolloutEval).\n"
        "    RoboEvalEnv inherits GeometryMixin — helpers (centroid, is_on,\n"
        "    fit_line, scatter_on, place_in_grid) are `self.<helper>`.\n"
        "    Base-surface support is `self.is_on(prop)`; do NOT pass a surface as\n"
        "    the second argument (that argument is only for another prop).\n"
        "  Preset: _PRESET_PATH = PRESETS_PATH / \"<preset>.yaml\", where <preset> is\n"
        "    the plan's metadata.preset (for example bimanual_setup or workbench).\n"
        "    (PRESETS_PATH imported from roboeval.const). XML scenes live\n"
        "    at roboeval/envs/xmls/; preset YAMLs at roboeval/envs/presets/.\n"
        "  PRESET-PROVIDED PROPS: any prop the PRESET already spawns (the\n"
        "    working surface, fixtures, robot rig — whatever <asset_facts> shows\n"
        "    with a `self._preset.get_props(...)` instantiation_pattern) must be\n"
        "    FETCHED, never constructed:  obj = self._preset.get_props(<Class>)[0]\n"
        "    Calling `<Class>(self._mojo)` spawns a SECOND, overlapping body —\n"
        "    forbidden. Follow each asset's declared instantiation_pattern; only\n"
        "    props whose pattern is a constructor are instantiated by the task.\n"
        "  Pose: use each asset's advertised pose API from <asset_facts>.\n"
        "  INSTANCE STATE: use documented native attributes; do not assume the host\n"
        "    initializes task-specific fields. Task-owned episode state is allowed\n"
        "    when initialized before use through the native episode lifecycle.\n"
        "    Preserve episode references and latched invariant violations through\n"
        "    goal staging; clear them only at a real new-episode reset. Derive\n"
        "    success from measured state and required history, not a goal-stage flag.\n"
    )
