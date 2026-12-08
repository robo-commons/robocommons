"""LIBERO adapter using native BDDL generation, lifecycle and MuJoCo handles.

Set LIBERO_REPO_ROOT and LIBERO_CONFIG_PATH for an external checkout. Imports
are lazy so registration does not require this framework in every interpreter.
"""
from __future__ import annotations

import os
import re
from contextlib import contextmanager, suppress
from pathlib import Path
from typing import Any, Dict, Optional


@contextmanager
def _native_placement():
    """Run LIBERO's object placement without its debugger stop.

    LIBERO's sampler calls pdb.set_trace() before raising RandomizationError,
    which breaks a headless reset. The error is re-raised as
    PlacementSamplingError; its message keeps the native name, which
    settle_exception_name matches.
    Swaps pdb.set_trace process-wide while placement runs; a
    threaded caller would need a per-thread guard."""
    import pdb
    from robosuite.utils.errors import RandomizationError
    from robocommons.core.errors import PlacementSamplingError
    set_trace, pdb.set_trace = pdb.set_trace, lambda *args, **kwargs: None
    try:
        yield
    except RandomizationError as exc:
        raise PlacementSamplingError(f"{type(exc).__name__}: {exc}") from exc
    finally:
        pdb.set_trace = set_trace


def _category_key(cls_name: str) -> str:
    """LIBERO's category key for a class name: split before capitals and digits.

    AkitaBlackBowl -> akita_black_bowl; Chefmate8Frypan -> chefmate_8_frypan."""
    return "_".join(re.sub(r"([A-Z0-9])", r" \1", cls_name).split()).lower()


class LiberoDescriptor:
    """Framework descriptor for LIBERO, which runs on robosuite."""

    name = "libero"
    uri_scheme = "libero"

    def _ensure_config(self) -> None:
        """Create native defaults without prompting; reject stale config paths."""
        import yaml
        cfg_dir = Path(os.environ.get("LIBERO_CONFIG_PATH") or Path.home() / ".libero").expanduser()
        cfg = cfg_dir / "config.yaml"
        if not cfg.is_file():
            root = self._repo_root()
            if root is None:
                return
            base = root / "libero" / "libero"
            cfg_dir.mkdir(parents=True, exist_ok=True)
            cfg.write_text(yaml.safe_dump({
                "assets": str(base / "assets"), "benchmark_root": str(base),
                "bddl_files": str(base / "bddl_files"),
                "datasets": str(root / "libero" / "datasets"),
                "init_states": str(base / "init_files"),
            }))
        values = yaml.safe_load(cfg.read_text())
        for key in ("assets", "bddl_files", "init_states"):
            value = values.get(key) if isinstance(values, dict) else None
            if not isinstance(value, str) or not Path(value).is_absolute() or not Path(value).is_dir():
                raise ValueError(
                    f"LIBERO config {cfg} has a missing or invalid {key} directory: {value!r}. "
                    "Update the native config or set LIBERO_CONFIG_PATH to a new local "
                    "directory for this checkout; existing files are preserved.")

    # --- env identity + lifecycle ---------------------------------------
    def _inner(self, env: Any) -> Any:
        """The BDDL env inside a ControlEnv/OffScreenRenderEnv wrapper, else ``env``."""
        inner = getattr(env, "env", None)
        return inner if inner is not None and hasattr(inner, "sim") else env

    def is_target_env(self, cls: type) -> bool:
        names = {c.__name__ for c in getattr(cls, "__mro__", ())}
        return bool(names & {"BDDLBaseDomain", "ControlEnv",
                             "OffScreenRenderEnv"})

    def instantiate_env(self, cls: type, *, resolution: tuple = (1200, 1200),
                        workspace: Optional[Any] = None, seed: int = 0,
                        render: bool = True) -> Any:
        """Construct the exported class itself with its declared native BDDL.

        Arena loaders, problem-name validation and language access belong to
        the authored native class. Never compose or rename a replacement class
        just to make validation succeed.
        """
        import inspect
        from robocommons.core.framework import task_attr

        bddl = task_attr(cls, "ROBOCOMMONS_BDDL_FILE")
        if not bddl:
            raise ValueError(
                "LIBERO task must declare ROBOCOMMONS_BDDL_FILE and deliver that file "
                "with ROBOCOMMONS_RUNTIME_FILES; subclass the matching native problem "
                "class and implement its problem-name/language contract.")
        bddl = Path(bddl)
        if not bddl.is_absolute():
            bddl = Path(inspect.getfile(cls)).resolve().parent / bddl
        if not bddl.is_file():
            raise FileNotFoundError(
                f"LIBERO task BDDL is missing: {bddl}. Declare its content in "
                "ROBOCOMMONS_RUNTIME_FILES and resolve it relative to task.py, "
                "not a generation scratch directory.")
        self._ensure_config()
        import robosuite

        with _native_placement():
            env = cls(
                str(bddl), robots=["Panda"],
                controller_configs=robosuite.load_controller_config(
                    default_controller="OSC_POSE"),
                initialization_noise=None, camera_names=["agentview"],
                camera_heights=int(resolution[1]),
                camera_widths=int(resolution[0]),
                has_renderer=False, has_offscreen_renderer=render,
                use_camera_obs=render)
        env = self._bridge_wrapper(env)
        env.seed(int(seed))
        env.reset()
        return env

    def build_from_config(self, config_name: str, *,
                          resolution: tuple = (1200, 1200),
                          workspace: Optional[Any] = None,
                          seed: int = 0, render: bool = True) -> Any:
        """Boot a headless LIBERO ``ControlEnv`` from a ``.bddl`` task file.

        ``config_name`` is an existing ``.bddl`` path, or ``<suite>/<task>``
        (with or without ``.bddl``) under the bddl root. Anything else,
        including the ``RoboCommons*Config`` name ``build_env_from_registry`` passes
        for a task class without ``ROBOCOMMONS_BDDL_FILE``, raises
        FileNotFoundError. ``workspace`` is ignored: LIBERO declares regions in
        the BDDL and has no ``set_workspace_bounds``."""
        self._ensure_config()
        from libero.libero.envs.env_wrapper import ControlEnv

        cand = Path(str(config_name))
        if not cand.is_file():
            root = self.task_library_root()
            probe = None
            if root is not None:
                probe = root / str(config_name)
                if not probe.is_file() and not str(probe).endswith(".bddl"):
                    probe = Path(str(probe) + ".bddl")
            if probe is not None and probe.is_file():
                cand = probe
            else:
                raise FileNotFoundError(
                    f"libero build_from_config({config_name!r}): not a .bddl "
                    f"path and not under the bddl root "
                    f"({root}). LIBERO's 'config' IS the bddl file — pin "
                    f"ROBOCOMMONS_BDDL_FILE on the task class or pass a path "
                    f"(generate one via generate_native_bddl)."
                )
        w, h = (int(resolution[0]), int(resolution[1])) if resolution else (128, 128)
        with _native_placement():
            env = ControlEnv(bddl_file_name=str(cand),
                             camera_heights=h, camera_widths=w,
                             has_renderer=False, has_offscreen_renderer=render,
                             use_camera_obs=render)
        env = self._bridge_wrapper(env)
        env.seed(int(seed))          # np.random.seed — placement reproducibility
        env.reset()
        return env

    def _bind_native_scene(self, env: Any) -> None:
        """Refresh native aliases before reset placement, including hard resets."""
        from robocommons.core.scene_assembly import AliasObjectManager
        inner = self._inner(env)
        aliases = {name: obj.root_body for name, obj in
                   {**inner.objects_dict, **inner.fixtures_dict}.items()}
        if inner._arena_type == "kitchen":
            aliases["kitchen_table"] = "table"
            inner._workspace_binding = {
                "word": "kitchen_table", "body": "table", "kind": "top"}
        inner.object_manager = AliasObjectManager(inner.sim.model._model, aliases)
        if inner is not env:
            env.object_manager = inner.object_manager
            if hasattr(inner, "_workspace_binding"):
                env._workspace_binding = inner._workspace_binding

    def _bridge_wrapper(self, env: Any) -> Any:
        """Make a ControlEnv wrapper expose what the harness calls on the inner env.

        ControlEnv forwards only a fixed list of attributes, so
        ``_check_success`` and friends are bound onto the wrapper and ``_env``
        points at the inner env. Also rebinds scene aliases after hard resets
        and runs reset placement under ``_native_placement``. Returns ``env``."""
        inner = self._inner(env)
        self._bind_native_scene(env)
        # ControlEnv owns a native task instance; keep both receivers bound to
        # the replacement model whenever robosuite performs a hard reset.
        native_setup = inner._setup_references
        def setup_references():
            native_setup()
            self._bind_native_scene(env)
        inner._setup_references = setup_references
        native_reset = inner._reset_internal
        def reset_internal():
            with _native_placement():
                native_reset()
        inner._reset_internal = reset_internal
        if inner is env:
            return env
        for name in ("_check_success", "_eval_predicate", "_post_process"):
            if not hasattr(env, name) and hasattr(inner, name):
                setattr(env, name, getattr(inner, name))
        if not hasattr(env, "_env"):
            env._env = inner
        return env

    def lifecycle_template(self) -> Dict[str, str]:
        """Task entry points: ``reset`` and ``_check_success``.

        robosuite's ``MujocoEnv.reset`` captures the first observation at its
        end, after ``_reset_internal`` placement, so an emitted ``reset`` lays
        out the scene first and ends with ``return super().reset()``
        (``reset_returns_super``). ``BDDLBaseDomain.step`` sets ``done`` from
        ``_check_success`` every step."""
        return {"reset_entrypoint": "reset",
                "success_entrypoint": "_check_success",
                "reset_returns_super": True}

    # --- native task authoring ------------------------------------------
    def generate_native_bddl(self, spec: dict, *, out_dir: Any) -> Path:
        """Write a ``.bddl`` task with LIBERO's own task-generation chain.

        Runs ``mu_utils.InitialSceneTemplates`` → ``register_task_info`` →
        ``generate_bddl_from_task_info``, so the task boots in
        ``OffScreenRenderEnv`` and is scored by LIBERO's own predicates.

        ``spec`` (every key but ``language`` is optional):
          language        str: task instruction; also names the file
          scene_name      str: unique snake_case scene key (default derived
                          from ``language``)
          workspace       str: kitchen_table|main_table|living_room_table|
                          study_table|coffee_table|floor (default
                          kitchen_table); picks the scene generator and the
                          BDDL problem class. Added to ``fixtures``.
          fixtures        {category: count}, e.g. {"flat_stove": 1}
          objects         {category: count}, e.g. {"moka_pot": 1}
          regions         {region_name: {"centroid_xy": [x, y],
                                          "half_len": 0.025,
                                          "yaw_rotation": (0.0, 0.0),
                                          "target": <default workspace>}}
                          Rectangles on a fixture; object affordance regions
                          come from the assets' own sites.
          init_states     [(Pred, obj, region), ...]; a region ref is
                          f"{target}_{region_name}"
          goal_states     [(Pred, ...), ...]; the generator wraps them in And
          objects_of_interest  [instance names]

        Returns the generated ``.bddl`` path. Raises RuntimeError when the
        generator lists the task in ``failures``; its bare ``except`` discards
        the cause."""
        self._ensure_config()
        from libero.libero.utils.bddl_generation_utils import (
            get_xy_region_kwargs_list_from_regions_info)
        from libero.libero.utils.mu_utils import (InitialSceneTemplates,
                                                  register_mu)
        from libero.libero.utils import task_generation_utils as tgu

        language = str(spec["language"])
        workspace = str(spec.get("workspace") or "kitchen_table")
        scene_name = str(spec.get("scene_name") or (
            "robocommons_" + re.sub(r"[^a-z0-9]+", "_", language.lower()).strip("_")[:48]))
        fixtures = dict(spec.get("fixtures") or {})
        # The workspace is a fixture category in the BDDL: "table" for
        # main_table (LIBERO's naming), otherwise the workspace's own name.
        fixtures.setdefault("table" if workspace == "main_table" else workspace, 1)
        objects = dict(spec.get("objects") or {})
        regions = dict(spec.get("regions") or {})
        init_states = [tuple(s) for s in (spec.get("init_states") or [])]
        goal_states = [tuple(s) for s in (spec.get("goal_states") or [])]

        # mu registration is keyed by class name and silently overwrites, so
        # each scene gets its own class name.
        camel = "".join(w.capitalize() for w in scene_name.split("_"))

        def _define_regions(self_):
            for rname, r in regions.items():
                self_.regions.update(self_.get_region_dict(
                    region_centroid_xy=list(r["centroid_xy"]),
                    region_name=str(rname),
                    target_name=str(r.get("target") or workspace),
                    region_half_len=float(r.get("half_len", 0.025)),
                    yaw_rotation=tuple(r.get("yaw_rotation") or (0.0, 0.0)),
                ))
            self_.xy_region_kwargs_list = \
                get_xy_region_kwargs_list_from_regions_info(self_.regions)

        scene_cls = type(camel, (InitialSceneTemplates,), {
            "__init__": (lambda self_: InitialSceneTemplates.__init__(
                self_, workspace_name=workspace,
                fixture_num_info=fixtures, object_num_info=objects)),
            "define_regions": _define_regions,
            "init_states": property(lambda self_: list(init_states)),
        })
        register_mu(scene_type="robocommons")(scene_cls)

        tgu.register_task_info(
            language, scene_name=scene_name,
            objects_of_interest=list(spec.get("objects_of_interest") or []),
            goal_states=goal_states)
        out = Path(out_dir)
        out.mkdir(parents=True, exist_ok=True)
        try:
            names, failures = tgu.generate_bddl_from_task_info(folder=str(out))
        finally:
            tgu.TASK_INFO.pop(scene_name, None)   # module-global accumulator
        if failures:
            raise RuntimeError(
                f"libero bddl generation failed for {failures} — the "
                f"generator's bare except swallowed the cause "
                f"(task_generation_utils.py:88); re-run the scene template "
                f"by hand to surface it.")
        for n in names:
            if scene_name.upper() in Path(n).name:
                return Path(n)
        return Path(names[-1])

    # --- probe / discovery seams ----------------------------------------
    _PROBE_BDDL = """(define (problem LIBERO_Kitchen_Tabletop_Manipulation)
  (:domain robosuite)
  (:language robocommons probe scene)
  (:regions
    (probe_region
        (:target kitchen_table)
        (:ranges (
            (-0.05 -0.05 0.05 0.05)
          )
        )
        (:yaw_rotation (
            (0.0 0.0)
          )
        )
    )
  )
  (:fixtures
    kitchen_table - kitchen_table
  )
  (:objects
    {instance} - {category}
  )
  (:obj_of_interest
    {instance}
  )
  (:init
    (On {instance} kitchen_table_probe_region)
  )
  (:goal
    (And (On {instance} kitchen_table_probe_region))
  )
)
"""

    def build_probe_env(self, prop_class: type) -> Any:
        """Scratch scene: the kitchen-table arena with one ``prop_class`` at its centre.

        Writes a small BDDL file directly. The mu-template chain is avoided
        because it computes affordance regions for every registered object."""
        import tempfile

        category = _category_key(prop_class.__name__)
        # Use the registry key when it differs from the derived one (Rack -> simple_rack).
        with suppress(Exception):
            self._ensure_config()
            from libero.libero.envs.base_object import OBJECTS_DICT
            if category not in OBJECTS_DICT:
                match = [k for k, v in OBJECTS_DICT.items() if v is prop_class]
                if match:
                    category = match[0]
        text = self._PROBE_BDDL.format(instance=f"{category}_1",
                                       category=category)
        d = Path(tempfile.mkdtemp(prefix="robocommons_libero_probe_"))
        bddl = d / f"probe_{category}.bddl"
        bddl.write_text(text)
        return self.build_from_config(str(bddl), resolution=(128, 128), seed=0)

    def camera_geometry(self) -> Optional[Any]:
        return None  # LIBERO has no camera-geometry module

    def probe_provenance(self) -> Optional[dict]:
        # The kitchen probe scene uses MountedPanda and the 'agentview' camera.
        return {"robot": "MountedPanda", "observation_camera": "agentview"}

    def rig_camera(self):
        return "agentview"

    def render_rig_rgb(self, env, *, size=(1200, 900), base_pose=None):
        """Render current physics with native visual/collision group settings.

        Robosuite's buffer is bottom-up; PNG consumers need top-down rows.
        Do not read cached observations after restoring a measured state.
        """
        sim = self._inner(env).sim
        context = getattr(sim, "_render_context_offscreen", None)
        if context is not None:
            # The shared overview renderer leaves its own OpenGL context current.
            context.gl_ctx.make_current()
        return sim.render(
            width=int(size[0]), height=int(size[1]),
            camera_name=self.rig_camera(), depth=False)[::-1].copy()

    def gripper_handles(self):
        # No RoboEval-specific code fragments; use measured contact probes.
        return None

    def robot_base_body_id(self, env):
        inner = self._inner(env)
        robots = getattr(inner, "robots", ())
        if not robots:
            return None
        return int(inner.sim.model.body_name2id(robots[0].robot_model.root_body))

    def asset_inventory(self, env):
        """Complete native runtime inventory; BDDL is not a Python constructor."""
        from collections import Counter
        inner = self._inner(env)
        counts = Counter()
        for obj in (*inner.objects_dict.values(), *inner.fixtures_dict.values()):
            if inner.sim.model.body_name2id(obj.root_body) >= 0:
                counts[type(obj).__name__] += 1
        # LIBERO's kitchen arena implements the BDDL kitchen_table fixture
        # as the model's table body, outside fixtures_dict.
        if (inner._arena_type == "kitchen"
                and inner.sim.model.body_name2id("table") >= 0):
            counts["kitchen_table"] = 1
        return dict(counts)

    def settle(self, env: Any, *, max_steps: int = 0,
               strict: bool = False) -> dict:
        """Native zero-action settling keeps the OSC controller active.

        Raw mj_step with zero controls drops the arm into the table. LIBERO
        evaluation warms up with no-op actions, not uncontrolled free fall.
        """
        import numpy as np
        inner = self._inner(env)
        steps_per_action = max(1, round(
            1.0 / (inner.control_freq * inner.sim.model.opt.timestep)))
        actions = min(5, max(1, int(max_steps) // steps_per_action)) if max_steps else 5
        for _ in range(actions):
            inner.step(np.zeros(inner.action_dim))
        return {"settle_steps": actions * steps_per_action}

    def step_physics(self, env: Any, n_steps: int) -> None:
        import mujoco
        inner = self._inner(env)
        mujoco.mj_step(inner.sim.model._model, inner.sim.data._data,
                       nstep=int(n_steps))

    def physics_handle(self, env: Any) -> Any:
        # Raw mujoco.MjData under robosuite's binding_utils wrapper — the
        # neutral stability service reads qvel/contacts through this.
        return self._inner(env).sim.data._data

    # Raw MuJoCo handles for measured_prop_for; the ControlEnv wrapper exposes none.
    def raw_model(self, env: Any) -> Any:
        return self._inner(env).sim.model._model

    def raw_data(self, env: Any) -> Any:
        return self._inner(env).sim.data._data

    def resolve_body_id(self, env: Any, obj) -> int:
        inner = self._inner(env)
        name = str(obj)
        ids = getattr(inner, "obj_body_id", None) or {}
        if name in ids:                      # BDDL instance name
            return int(ids[name])
        aliases = getattr(getattr(inner, "object_manager", None), "_aliases", {})
        return int(inner.sim.model.body_name2id(aliases.get(name, name)))

    def robot_init_qpos(self) -> Optional[list]:
        try:
            self._ensure_config()
            from libero.libero.envs.robots.mounted_panda import MountedPanda
            iq = getattr(MountedPanda, "init_qpos", None)
            return list(iq) if iq is not None else None
        except Exception:
            return None

    def runtime_python(self) -> Optional[str]:
        """``LIBERO_RUNTIME_PYTHON`` if it exists, else None (``sys.executable``).

        LIBERO usually runs in its own interpreter because its robosuite and
        MuJoCo versions are older than RoboEval's. The sandbox's own
        interpreter overrides take precedence over this."""
        p = os.environ.get("LIBERO_RUNTIME_PYTHON")
        return p if p and Path(p).exists() else None

    # --- filesystem roots (lazy, fail-open) -----------------------------
    def _libero_path(self, key: str) -> Optional[Path]:
        self._ensure_config()
        with suppress(Exception):
            from libero.libero import get_libero_path
            p = Path(get_libero_path(key))
            return p if p.is_dir() else None
        root = self._repo_root()
        if root is not None:
            cand = root / "libero" / "libero" / {
                "assets": "assets", "bddl_files": "bddl_files",
                "init_states": "init_files"}.get(key, key)
            if cand.is_dir():
                return cand
        return None

    def asset_root(self) -> Optional[Path]:
        return self._libero_path("assets")

    def preset_root(self) -> Optional[Path]:
        # Nearest analog to RoboEval presets: the six base-scene arena XMLs.
        root = self.asset_root()
        return (root / "scenes") if root and (root / "scenes").is_dir() else None

    def task_library_root(self) -> Optional[Path]:
        # The shipped benchmark bddl corpus (libero_10/90/goal/object/spatial).
        return self._libero_path("bddl_files")

    # --- codegen string surfaces ----------------------------------------
    def codegen_preamble(self) -> str:
        return (
            "from __future__ import annotations\n"
            "import numpy as np\n"
            "from typing import Any, Dict\n"
            "import mujoco\n"
            "from libero.libero.envs.bddl_base_domain import (BDDLBaseDomain,\n"
            "                                                 register_problem)\n"
            "from libero.libero.envs import OffScreenRenderEnv\n"
            "from libero.libero.envs.predicates import eval_predicate_fn\n\n"
        )

    def unseen_base_class_import(self) -> str:
        # LIBERO's articulated-object base (Microwave, FlatStove, ...).
        return ("from libero.libero.envs.objects.articulated_objects "
                "import ArticulatedObject")

    def framework_imports(self) -> list:
        return [
            "from libero.libero.envs.bddl_base_domain import BDDLBaseDomain",
            "from libero.libero.envs import OffScreenRenderEnv",
            "from libero.libero.envs.predicates import eval_predicate_fn",
        ]

    def base_class_decl(self) -> str:
        # LIBERO problems subclass BDDLBaseDomain alone; success is _check_success.
        return "BDDLBaseDomain"

    def placement_setters(self) -> tuple:
        # Literal-pose writes the static gates look for: joint-qpos writes (as in
        # LIBERO's reset) and flattened-state restores.
        return ("set_joint_qpos", "set_init_state")

    # --- IR vocabulary --------------------------------------------------
    def placement_style(self):
        # LIBERO places objects declaratively (BDDL regions) and has no placement
        # verb, so the harness places by body name through raw_model/raw_data.
        return "measured_raw"

    def placement_verbs(self):
        return None  # no placement verbs; placement_style places every op

    def env_hooks(self):
        # Every key is required (a partial dict is a CompileError). Metric
        # hooks are empty: success is the per-step _check_success conjunction.
        return {
            "metric_init": "",
            "metric_step": "",
            "metric_stage": "",
            "metric_finalize": "",
            "reset_super": "super().reset()",   # MujocoEnv.reset captures obs LAST
            "preset_get": ("[o for o in (list(self.objects) + list(self.fixtures)) "
                           "if type(o).__name__ == \"{cls}\"][{index}]"),
            "mojo_handle": "self.sim",          # robosuite MjSim on the env
        }

    def gap_tokens(self):
        return None  # no symbolic gap vocabulary

    def direction_tokens(self):
        return None  # no symbolic direction vocabulary

    def predicate_vocabulary(self):
        """The predicate names a BDDL ``:goal`` may use, read from LIBERO's
        ``VALIDATE_PREDICATE_FN_DICT``. None when LIBERO cannot be imported,
        which skips predicate-name validation."""
        try:
            self._ensure_config()
            from libero.libero.envs.predicates import VALIDATE_PREDICATE_FN_DICT
            return tuple(sorted(VALIDATE_PREDICATE_FN_DICT))
        except Exception:
            return None

    def surface_top_accessor(self):
        return None  # arenas have a 'table_top' site, the filler's default

    def settle_exception_name(self):
        # Placement exhaustion appears as RandomizationError in the text of
        # _native_placement's error; the validator treats it as a scene problem,
        # not a code defect.
        return "RandomizationError"

    def framework_api_block(self):
        return (
            "LIBERO env/prop API (robosuite-backed; task = native class + BDDL):\n"
            "- export the exact native task class. Subclass the matching problem "
            "implementation from TASK_MAPPING (e.g. key "
            "'libero_kitchen_tabletop_manipulation'; register_problem returns "
            "None, so importing the decorated symbol is not a class), not bare "
            "BDDLBaseDomain without its arena loaders. Validation does not add "
            "base classes or rename the class.\n"
            "- declare ROBOCOMMONS_BDDL_FILE relative to Path(__file__).parent and "
            "deliver that file using literal ROBOCOMMONS_RUNTIME_FILES. Scratch paths "
            "are not exported dependencies. Keep the BDDL problem token and "
            "native _assert_problem_name consistent (an explicit override may "
            "assert the chosen upstream arena token).\n"
            "- native parser provides parsed_problem['language_instruction']; "
            "an authored language_instruction property must return those tokens "
            "joined as a string. No adapter repairs language fields.\n"
            "- env boot: OffScreenRenderEnv(bddl_file_name=<path>, "
            "camera_heights=H, camera_widths=W); env.seed(k); env.reset()\n"
            "- raw physics: env.sim (robosuite MjSim) — raw handles "
            "env.sim.model._model / env.sim.data._data\n"
            "- portable measured helpers: pass the ENV itself to "
            "raw_scene_context(descriptor, env) and measured_prop_for; "
            "do not pass env.sim (the descriptor owns that unwrap)\n"
            "- instances: env.objects_dict (movable, free-jointed) / "
            "env.fixtures_dict (model-posed) / env.object_states_dict "
            "(measured state wrappers)\n"
            "- pose write (movable): env.sim.data.set_joint_qpos("
            "obj.joints[-1], np.concatenate([pos, quat_wxyz]))\n"
            "- pose write (fixture): env.sim.model.body_pos[body_id] = pos; "
            "env.sim.model.body_quat[body_id] = quat\n"
            "- success: _check_success() = conjunction of the BDDL :goal "
            "predicates via eval_predicate_fn(name, *object_states) — "
            "vocabulary on/in/up/open/close/turnon/turnoff (+true/false)\n"
            "- regions: BDDL-declared; workspace rects become TargetZone "
            "sites named f'{target}_{region_name}'; object affordance "
            "regions are the asset XML's own named sites\n"
            "- native authoring: descriptor.generate_native_bddl(spec, "
            "out_dir=...) drives LIBERO's mu-template → .bddl chain"
        )

    def utility_modules(self):
        return ["libero.libero.utils.mu_utils",
                "libero.libero.utils.task_generation_utils",
                "libero.libero.envs.predicates",
                "libero.libero.envs.object_states"]

    def project_namespaces(self):
        return ("libero", "robocommons")

    def import_rewrites(self):
        return ()

    # --- asset / sandbox discovery --------------------------------------
    def prop_package(self):
        """``libero.libero.envs.objects``: LIBERO's prop classes, registered
        under case-insensitive category keys in ``base_object.OBJECTS_DICT``."""
        try:
            self._ensure_config()
            import libero.libero.envs.objects as objects
            return objects
        except Exception:
            return None

    def _repo_root(self) -> Optional[Path]:
        from robocommons import _detect_pkg_root
        return _detect_pkg_root("libero")

    def sandbox_pythonpath(self) -> Optional[Path]:
        # The repo root is the importable anchor: `libero` is an implicit
        # namespace package (no top-level __init__.py), so the checkout dir
        # itself must be on sys.path.
        return self._repo_root()

    def sandbox_writable_subtrees(self) -> list:
        # Robosuite's native default logger opens this exact file during import.
        # No source directory or shared temporary directory needs write access.
        return [str(Path("/tmp/robosuite.log").resolve())]


__all__ = ["LiberoDescriptor"]
