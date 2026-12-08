"""The framework descriptor: how RoboCommons talks to a MuJoCo simulation framework.

RoboCommons runs over several MuJoCo frameworks (RoboEval, LIBERO,
MolmoSpaces, RoboCasa). Every framework-specific step (building and settling
an env, preset and asset roots, the import block of compiled task code,
sandbox paths, rendering) goes through a :class:`FrameworkDescriptor`.
Required members are on the Protocol; optional ones are listed in
``OPTIONAL_MEMBERS`` and read with getattr.

core/ imports no framework at module level. Built-in descriptors live in
``robocommons/frameworks/<name>/descriptor.py`` and import their framework
lazily.

Sections, in order:

- The descriptor contract: the Protocol, ``OPTIONAL_MEMBERS``, and
  ``validate_descriptor``, which checks a spec without booting a simulation.
- Choosing the active framework: ``active_framework``, ``set_framework``,
  ``set_framework_by_name`` and ``resolve_framework``. The active descriptor
  is held in a ContextVar and resolved on first use from:
    1. ``set_framework(...)`` (embedders, bootstrap).
    2. The ROBOCOMMONS_FRAMEWORK setting: a registered name or ``"module:Class"``.
    3. The ROBOCOMMONS_DEFAULT_FRAMEWORK setting, else ``_DEFAULT_FRAMEWORK``.
- Names and prompt text of the active framework: the MCP tool prefix, the
  cache prefix, the display name and ``rebrand``.
- Lifecycle names, gripper code and the rig camera: what compiled code and
  invariants take from the descriptor, with RoboEval's as defaults.
- Booting a task env: ``instantiate_env_seeded`` builds and resets a task
  class through the descriptor, or boots a composed scene itself as a
  ``RawSceneEnv`` with the robot attached; then the helpers it uses.
- Public names: ``__all__``.
"""
from __future__ import annotations

from robocommons.core.env import genv

from contextlib import suppress
import os
import sys
from contextvars import ContextVar
from pathlib import Path
from typing import Any, Optional, Protocol, runtime_checkable


# ── The descriptor contract ──────────────────────────────────────────────────


@runtime_checkable
class FrameworkDescriptor(Protocol):
    """What a framework adapter provides. Any class with these members conforms."""

    name: str            # e.g. "roboeval"
    uri_scheme: str      # e.g. "roboeval" (adapters/mcp resources/prompts)

    # --- env identity + lifecycle (in-process) --------------------------
    def is_target_env(self, cls: type) -> bool:
        """True if ``cls`` is one of this framework's task-env classes."""

    def instantiate_env(self, cls: type, *,
                        resolution: tuple = (1200, 1200),
                        workspace: Optional[Any] = None,
                        seed: int = 0) -> Any:
        """Build a task env from its class and reset it.

        ``workspace`` is the reachable bench region from the domain manifest:
        a ``WorkspaceSpec`` (``.x_range`` / ``.y_range``) or a
        ``((x_lo, x_hi), (y_lo, y_hi))`` tuple. When given, the descriptor
        bounds every placement to it before the first reset (RoboEval calls
        ``env.set_workspace_bounds``). ``None`` applies no bounds.

        ``seed`` is the reset seed, so the built scene is the same across
        calls. Callers go through :func:`instantiate_env_seeded`, which drops
        keyword arguments a descriptor does not accept."""

    def settle(self, env: Any, *, max_steps: int = 0,
               strict: bool = False) -> dict:
        """Step physics until it settles; return {settle_steps, converged, ...}."""

    def step_physics(self, env: Any, n_steps: int) -> None:
        """Advance physics by ``n_steps`` steps."""

    # ik_feasible(env, point) -> Optional[bool] is optional (see OPTIONAL_MEMBERS),
    # not a Protocol method, so descriptors without it still pass isinstance.
    # Position-only IK reach of a world point within 5e-3 m; None = unmeasured.
    # It does not prove collision-free motion.

    def physics_handle(self, env: Any) -> Any:
        """The env's raw dm_control/MuJoCo physics handle, for reading state
        such as qvel and contacts."""

    # --- probing and asset discovery -----------------------------------
    def build_probe_env(self, prop_class: type) -> Any:
        """A minimal scratch env with one support fixture and one instance of
        ``prop_class``, reset and ready to measure. Probing uses it to learn
        the properties of an asset the pipeline has not seen before."""

    def camera_geometry(self) -> Optional[Any]:
        """The framework's camera-geometry module (derive_camera_view,
        readable_face_dir, readable_dir_from_view, min_visible_separation),
        or None if it has none. Probe recipes and code-generation directives
        that use it are then skipped rather than failed."""

    def probe_provenance(self) -> Optional[dict]:
        """What the ``build_probe_env`` scene depends on apart from the asset:
        the robot and observation camera.

        A small JSON-serializable dict, computed without booting an env. Its
        hash joins the asset's ``surface_hash`` in the cache key of
        ``run_asset_probe`` results, so changing the robot or camera
        invalidates cached probes such as the ``camera_view`` prior. None keys
        the cache on the asset alone."""

    # --- filesystem roots ----------------------------------------------
    def asset_root(self) -> Optional[Path]: ...
    def preset_root(self) -> Optional[Path]: ...
    def task_library_root(self) -> Optional[Path]: ...

    # --- codegen string surfaces ---------------------------------------
    def codegen_preamble(self) -> str:
        """The import block authored task code must carry."""

    def unseen_base_class_import(self) -> str:
        """Source line for the unseen-asset wrapper base class."""

    def framework_imports(self) -> list:
        """Import lines for compiled task code (the env base class and
        preset/metric support). Required: compiling raises CompileError
        without it rather than use RoboEval's imports."""

    def base_class_decl(self) -> str:
        """The base classes compiled task classes inherit from, as source,
        e.g. ``"RoboEvalEnv, MetricRolloutEval"``. Required by
        ``scene_compiler.emit_class``."""

    def placement_setters(self) -> tuple:
        """Env/prop method names whose literal world-pose arguments the static
        checks in ``gates.spatial_analyzer`` inspect (poses outside the
        workspace, hardcoded Z, cavity placement without ``place_inside``).
        Without it those checks look only for RoboEval's setter names and
        miss another framework's."""

    # --- IR vocabulary (each may return None: the caller uses its default) ---
    def placement_verbs(self):
        """Map each IR op kind to the ``(receiver, method)`` compiled code
        calls to place it, in the framework's own placement API.

        Op kinds: on, stack, beside, inside, scatter, grid, line, cluster_by,
        set_state; receiver is ``"prop"``, ``"env"`` or ``"articulated"``.
        The map may be partial: op kinds it omits keep the default
        (``compiler_tables._OP_PRIMITIVE_METHODS``, RoboEval's methods). None
        keeps every default. A value that is not a pair of strings raises
        CompileError."""

    def env_hooks(self):
        """Code-fragment templates for the env, metric, preset and handle glue
        in compiled tasks.

        They are whole call expressions, not names, because the signatures
        differ by framework. Keys: metric_init, metric_step, metric_stage,
        metric_finalize, reset_super, preset_get, mojo_handle; format fields
        ``{idx}``, ``{cond}``, ``{success}``, ``{cls}``, ``{index}``. None uses
        ``compiler_tables._ENV_HOOKS_DEFAULT`` (RoboEval). An override must
        have every key: a partial dict is a CompileError, since the missing
        keys would put RoboEval's engine calls into another framework's class.
        Copy the fragments you keep; an empty string opts a hook out."""

    def gap_tokens(self):
        """Gap tokens (placement spacing) the IR validator accepts. None uses
        ``task_spec._GAP_TOKENS_FALLBACK``."""

    def direction_tokens(self):
        """Direction tokens (world and robot frame) the IR validator accepts.
        None uses ``task_spec._DIRECTION_TOKENS_FALLBACK``."""

    def predicate_vocabulary(self):
        """Names of the framework's measured predicates, found by scanning its
        classes rather than listed by hand. None adds no names."""

    def surface_top_accessor(self):
        """Attribute name of a base support surface's (a table's) top contact
        geom, substituted into the ``on_surface`` (``{surface_ref}``) and
        ``stacked_on`` (``{table_ref}``) checks. RoboEval: ``"table_top"``,
        which is also used when this is None or absent."""

    # --- asset / sandbox discovery -------------------------------------
    def prop_package(self): ...
    def sandbox_pythonpath(self) -> Optional[Path]: ...
    def sandbox_writable_subtrees(self) -> list: ...

    # --- authoring and validation ---------------------------------------
    def utility_modules(self):
        """Curated framework modules whose API the authoring agent may inspect.

        None/empty means the framework advertises no additional utilities.
        """

    def project_namespaces(self):
        """Top-level packages that are framework code, not third-party
        dependencies. A ModuleNotFoundError for a submodule of one is a code
        error to fix; for a third-party package it is an environment problem.
        ``robocommons`` always counts; None means only that."""

    def import_rewrites(self):
        """(compiled-regex, replacement) pairs that fix framework import paths
        that are unambiguously wrong (e.g. a base class imported from the
        wrong module). Empty or None: no rewriting."""

    def framework_api_block(self):
        """API reference text for this framework's env and prop methods,
        added to authoring and fix prompts. None or '' omits the block;
        another framework's text is never substituted."""


    def settle_exception_name(self):
        """Class name of the framework's settle-non-convergence exception.

        Only repr(exc) crosses the sandbox boundary, so the validator looks
        for this name in error text to classify a reset failure as a
        settling problem. None or absent: ``"SettleNonConvergent"``
        (RoboEval's)."""


# Optional members core probes with getattr; a missing one takes the stated
# fallback. Kept out of the Protocol so isinstance() checks required members only.
OPTIONAL_MEMBERS = {
    # Robot and reach
    "robot_base_body_id": "(env) -> int|None: robot base body; clearance, reach, robot state and export walk its subtree. Absent: robot-aware checks vacuous",
    "ik_feasible": "(env, point, *, diagnostics=None) -> bool|None: position-only IK reach of a world point. Absent: generic chain-tip IK",
    "attach_robot": "(spec, base_pos, base_quat, mount_top=None, *, robot_config=None) -> base_size: add the native robot to an MjSpec. Absent: robot-less scene",
    "validate_robot": "(robot) -> None: raise ValueError for an unsupported manifest robot. Absent: accepted only if instantiate_env/scene_for_preset take robot",
    "validate_robot_config": "(config) -> dict with base_size: normalize an explicit robot_config. Absent: any robot_config raises",
    "robot_config_limits": "attribute dict: supported robot_config limits, recorded as stance evidence. Absent: none recorded",
    "robot_init_qpos": "() -> list|None: arm+gripper joint targets held on the attached robot. Absent: compiled defaults",
    "robot_base_xy_candidates": "(env, center_xy, radius) -> [(x, y)]|None: native floor stances near an anchor. Absent: geometric ring only",
    "gripper_handles": "() -> {sides, pose, holding}|None: robot code fragments for invariants. Absent: RoboEval self.robot.* fragments",
    "rig_camera": "() -> str|None: MJCF name of the policy observation camera. Absent: no rig audit; egocentric tokens fail closed",
    "render_rig_rgb": "(env, *, size, base_pose=None) -> ndarray|None: RGB from the policy rig camera; may set _rig_fallback_reason on failure. Absent: observation/render fallbacks",
    # Scene, presets and assets
    "scene_for_preset": "(preset, *, robot=None, seed=0, fixtures=()) -> dict: native preset scene (base_xml|scene_xml|scene_xml_path, aliases). Absent: RoboEval preset YAML; IR declines",
    "clone_native_subtree": "(scene_xml, body_name, new_names, *, base_assets=None) -> str: presence alone permits N>1 copies of a scene-native body. Absent: clones rejected",
    "scene_disableflags": "attribute int: mjDSBL bits OR-ed into every composed/exported scene. Absent: 0",
    "export_scene_metadata": "(env, exported_model) -> dict: native scene identity merged into the episode export. Absent: scene_xml/qpos only",
    "asset_inventory": "(env) -> {class: count}: native runtime inventory for the asset-cardinality gate. Absent: AST constructor heuristics",
    "preset_asset_types": "(preset) -> tuple[type]: prop classes a preset contains, read without booting. Absent: ()",
    "register_builtin_assets": "(registry) -> None: seed the builtin asset catalog. Absent: manifest and unseen assets only",
    "install_asset": "(uid) -> {uid, xml_path}: run the native asset installer. Absent: install tool reports no installer",
    "frame_conventions": "(class_name) -> dict|None: per-class face-glyph conventions. Absent: none",
    "world_aabb": "(prop) -> (min_xyz, max_xyz)|None: prop geom AABB for rim/containability raycasts. Absent: rim unmeasured",
    "abstract_prop_names": "() -> iterable[str]|None: non-constructible prop bases the codegen guard flags. Absent: ('Prop',)",
    # Measured layer
    "raw_model": "(env) -> MjModel|None: explicit raw model accessor. Absent: env attribute conventions",
    "raw_data": "(env) -> MjData|None: explicit raw data accessor. Absent: env attribute conventions",
    "resolve_body_id": "(env, obj) -> int: prop name/alias to body id. Absent: object_manager / mj_name2id chain",
    "capture_integration_state": "(env) -> ndarray: bit-exact integration-state keyframe. Absent: no keyframe",
    "restore_integration_state": "(env, keyframe) -> None: restore a captured keyframe for renders and goal snapshots. Absent: cold re-settle",
    # Lifecycle and boot
    "lifecycle_template": "() -> dict: emitted entrypoint names (reset/success/step/init/items/task_info) + reset_returns_super. Absent: RoboEval names",
    "build_from_config": "(config_name, *, resolution, workspace, seed, render=True) -> env: boot from a native config when instantiate_env raises NotImplementedError",
    "runtime_python": "() -> str|None: interpreter for the framework runtime when SANDBOX/MCP_PYTHON are unset. Absent: sys.executable",
    "repro_provenance": "() -> dict: framework reproducibility knobs merged into the run repro block. Absent: nothing",
    # Codegen and export
    "placement_style": "() -> str|None: 'measured_raw' compiles layouts with harness raw placement instead of prop verbs. Absent: prop verbs",
    "orientation_codegen": "() -> dict|None: native templates for orient/rotate lowering. Absent: orient/rotate IR raises CompileError",
    "required_task_methods": "() -> list[str]: stub sources making a subclass of an abstract task base instantiable. Absent: []",
    "invariant_task_methods": "() -> list[str]: methods wiring _check_constraints into native termination. Absent: no termination hook",
    "emit_companions": "(task_class_name, **kw) -> str: native support source (e.g. a config class) beside the task. Absent: ''",
    "emit_episode_spec": "(*, task_cls, task_description, ...) -> dict: native benchmark episode spec; enables episode export. Absent: no episode_spec.json",
}


def optional_capabilities(fw: Any) -> dict:
    """Which OPTIONAL_MEMBERS a descriptor implements: informational, never a gate."""
    have = [m for m in OPTIONAL_MEMBERS if getattr(fw, m, None) is not None]
    return {"implemented": have, "missing": [m for m in OPTIONAL_MEMBERS if m not in have]}


def validate_descriptor(spec: Optional[str]) -> dict:
    """Check a framework spec at registration time, without booting a simulation.

    Resolves ``spec``, checks it against the FrameworkDescriptor Protocol,
    checks that the env-taking members exist and calls the env-free ones, so
    a broken registration shows up here instead of as a swallowed exception
    during validation. Error messages name the fix. Also warns when a
    ``placement_verbs()`` method is defined on no framework class.

    Returns {"ok": bool, "name": str|None, "errors": [str, ...],
    "warnings": [str, ...]}; there is no "warnings" key when ``spec`` does
    not resolve."""
    errors: list = []
    fw = resolve_framework(spec)
    if fw is None:
        return {"ok": False, "name": None, "errors": [
            f"framework spec {spec!r} did not resolve — use a registered "
            f"name {sorted(_NAMED_DESCRIPTORS)} or an importable "
            f"'module:Class' path"]}
    if not isinstance(fw, FrameworkDescriptor):
        errors.append(
            f"{type(fw).__name__} does not satisfy the FrameworkDescriptor "
            f"Protocol (missing members) — compare against "
            f"robocommons/core/framework.py and the framework-onboarding SKILL")
    # Call the env-free members; env-taking ones are checked for presence only.
    for member in ("is_target_env", "instantiate_env", "settle",
                   "step_physics", "physics_handle", "build_probe_env"):
        if not callable(getattr(fw, member, None)):
            errors.append(f"missing callable: {member}(...)")
    for member in ("framework_imports", "base_class_decl",
                   "placement_setters", "predicate_vocabulary",
                   "camera_geometry", "probe_provenance", "asset_root",
                   "preset_root", "task_library_root", "codegen_preamble",
                   "unseen_base_class_import", "gap_tokens",
                   "direction_tokens", "prop_package",
                   "sandbox_pythonpath", "sandbox_writable_subtrees"):
        fn = getattr(fw, member, None)
        if not callable(fn):
            errors.append(f"missing callable: {member}()")
            continue
        try:
            fn()
        except TypeError:
            pass  # needs args (e.g. predicate_vocabulary(env)) — presence is enough
        except Exception as exc:
            errors.append(f"{member}() raised {type(exc).__name__}: {exc}")
    # Warn (not fail) when a placement verb binds a method no framework class
    # defines; otherwise it would only fail mid-rollout.
    warnings: list = []
    with suppress(Exception):
        verbs_fn = getattr(fw, "placement_verbs", None)
        verbs = verbs_fn() if callable(verbs_fn) else None
        if verbs:
            classes = _framework_classes(fw)
            if not classes:
                # Not installed yet: the bindings cannot be checked, so say so.
                warnings.append(
                    "placement_verbs declared but the framework package is not "
                    "importable here — bindings UNVERIFIABLE (install the "
                    "framework deps and re-run validate_descriptor)")
            for op, pair in verbs.items():
                recv, method = tuple(pair)
                if classes and not any(
                        callable(getattr(c, method, None)) for c in classes):
                    warnings.append(
                        f"placement_verbs[{op!r}] binds {recv}.{method}() but no "
                        f"crawlable framework class defines it — the emitted "
                        f"call fails at rollout, not registration (check_specs: "
                        f"name the fix here)")
    return {"ok": not errors, "name": getattr(fw, "name", None),
            "errors": errors, "warnings": warnings}


def _framework_classes(fw: Any) -> list:
    """Classes a placement verb could bind to: ``prop_package()`` classes plus
    those named in ``framework_imports()``. Best effort; [] on failure."""
    import importlib
    import inspect as _inspect
    import re as _re
    out: list = []
    with suppress(Exception):
        pkg = fw.prop_package()
        if pkg:
            mod = importlib.import_module(str(pkg))
            out += [c for _n, c in _inspect.getmembers(mod, _inspect.isclass)]
    with suppress(Exception):
        for line in (fw.framework_imports() or ()):
            m = _re.match(r"from\s+(\S+)\s+import\s+(.+)", str(line))
            if not m:
                continue
            try:
                mod = importlib.import_module(m.group(1))
            except Exception:
                continue
            for nm in (s.strip() for s in m.group(2).split(",")):
                c = getattr(mod, nm, None)
                if isinstance(c, type):
                    out.append(c)
    return out


# ── Choosing the active framework ────────────────────────────────────────────


_ACTIVE: "ContextVar[Optional[FrameworkDescriptor]]" = ContextVar(
    "active_framework", default=None
)


# Registered names -> 'module:Class' specs; any other framework can pass its
# spec directly (e.g. ROBOCOMMONS_FRAMEWORK='pkg.module:Class').
_NAMED_DESCRIPTORS = {
    "libero": "robocommons.frameworks.libero.descriptor:LiberoDescriptor",
    "roboeval": "robocommons.frameworks.roboeval.descriptor:RoboEvalDescriptor",
    "molmospaces": "robocommons.frameworks.molmospaces.descriptor:MolmoSpacesDescriptor",
    # robocasa is not registered: auto_register generates its descriptor from a manifest.
}


#: Registry key of the framework used when nothing selects one (some manifests
#: name none); ROBOCOMMONS_DEFAULT_FRAMEWORK ('name' or 'module:Class') overrides it.
_DEFAULT_FRAMEWORK = "roboeval"


def active_framework() -> FrameworkDescriptor:
    """The active descriptor, resolved on first use.

    With none set, uses ROBOCOMMONS_FRAMEWORK, else the default framework (see
    ``_DEFAULT_FRAMEWORK``) with a notice on stderr. Raises ValueError if
    ROBOCOMMONS_FRAMEWORK does not resolve. Activation puts the framework's source
    checkout first on sys.path."""
    fw = _ACTIVE.get()
    if fw is None:
        fw = _load_from_env()
        if fw is None:
            print(
                f"[framework] no ROBOCOMMONS_FRAMEWORK set — defaulting to "
                f"{_DEFAULT_FRAMEWORK!r}. Set ROBOCOMMONS_FRAMEWORK=<name|module:Class> "
                f"to select explicitly.", file=sys.stderr, flush=True,
            )
            fw = _default_descriptor()
        _activate(fw)
    return fw


def set_framework(fw: Optional[FrameworkDescriptor]) -> None:
    """Set the active descriptor (embedders, bootstrap).

    None clears it, so the next active_framework() call resolves again."""
    _activate(fw)


def set_framework_by_name(spec: Optional[str]) -> bool:
    """Activate a framework spec from ``manifest.framework`` or the CLI.

    Returns True if a descriptor was activated, False if the spec did not
    resolve and the current one stays. Does not raise, so a bad spec cannot
    break domain loading.

    Sandbox children see the choice because
    ``sandbox.framework_runtime_environment`` sets ROBOCOMMONS_FRAMEWORK to the
    active descriptor's ``module:Class`` in each child's environment. It is
    not exported to os.environ, where it would go stale in later sandboxes
    after an in-process switch."""
    fw = resolve_framework(spec)
    if fw is not None:
        _activate(fw)
        return True
    return False


def resolve_framework(spec: Optional[str]) -> Optional[FrameworkDescriptor]:
    """Resolve a framework spec from a manifest or the CLI to a new descriptor.

    ``spec`` is a registered name (see ``_NAMED_DESCRIPTORS``) or a
    ``"module:Class"`` path; None means the default framework. On failure
    returns None and prints what failed to stderr, so a misregistered
    framework does not run silently as the default one."""
    if spec is None:
        spec = genv('DEFAULT_FRAMEWORK', environ=os.environ) or _DEFAULT_FRAMEWORK
    key = spec.strip()
    resolved = _NAMED_DESCRIPTORS.get(key.lower(), key)
    if ":" in resolved:
        mod_name, _, cls_name = resolved.partition(":")
        try:
            import importlib
            return getattr(importlib.import_module(mod_name), cls_name)()
        except Exception as exc:
            import sys
            print(
                f"[framework] spec {spec!r} (→ {resolved!r}) failed to "
                f"resolve ({type(exc).__name__}: {exc}) — caller keeps the "
                f"default descriptor. validate_descriptor(spec) names the fix.",
                file=sys.stderr, flush=True,
            )
            return None
    import sys
    print(
        f"[framework] unknown framework name {spec!r} (registered: "
        f"{sorted(_NAMED_DESCRIPTORS)}) — caller keeps the default descriptor.",
        file=sys.stderr, flush=True,
    )
    return None


def _default_descriptor():
    """The default framework's descriptor; None if it does not resolve."""
    return resolve_framework(
        genv('DEFAULT_FRAMEWORK', environ=os.environ) or _DEFAULT_FRAMEWORK)


def _load_from_env() -> Optional[FrameworkDescriptor]:
    """The descriptor ROBOCOMMONS_FRAMEWORK names ('pkg.module:Class' or a registered
    name); None if unset. Raises ValueError if it is set but does not resolve."""
    spec = genv('FRAMEWORK', environ=os.environ)
    if not spec:
        return None
    fw = resolve_framework(spec)
    if fw is None:
        raise ValueError(f"Cannot activate explicitly selected framework {spec!r}")
    return fw


def _activate(fw) -> None:
    prev = _ACTIVE.get()
    _ACTIVE.set(fw)
    if prev is not fw:
        if prev is not None:
            os.environ.pop("ROBOCOMMONS_FW_CONTENT_TOKEN", None)
        with suppress(Exception):
            from robocommons.assets.registry import invalidate_registry
            invalidate_registry()
    if fw is not None:
        _extend_syspath(fw)


def _extend_syspath(fw) -> None:
    """Put the selected framework's source checkout first on sys.path.

    Modules already imported stay loaded; switching checkouts needs a fresh process.
    """
    with suppress(Exception):
        fn = getattr(fw, "sandbox_pythonpath", None)
        path = fn() if callable(fn) else None
        if path:
            root = Path(path).expanduser().resolve()
            if root.is_dir():
                value = str(root)
                sys.path[:] = [value, *(entry for entry in sys.path if entry != value)]


# ── Names and prompt text of the active framework ────────────────────────────


def mcp_tool_prefix() -> str:
    """``mcp__<server>__``, the MCP tool-name prefix for the active framework.

    The server is ROBOCOMMONS_MCP_SERVER_NAME if set (ValueError unless it is an
    identifier of letters, digits, ``_`` and ``-``), else the active
    framework's name, else ``roboeval``. Prompts and transcript scans use it
    to name the server the session mounts."""
    import os
    server = genv('MCP_SERVER_NAME', "", environ=os.environ)
    if server:
        import re
        if not re.fullmatch(r"[A-Za-z0-9_-]+", server):
            raise ValueError("ROBOCOMMONS_MCP_SERVER_NAME must be a server identifier")
        return f"mcp__{server}__"
    try:
        from robocommons.core.framework import active_framework
        return f"mcp__{getattr(active_framework(), 'name', 'roboeval')}__"
    except Exception:
        return "mcp__roboeval__"


def framework_name() -> str:
    """Lowercase ``name`` of the active framework; ``"roboeval"`` on error.

    Used as a prefix for caches and session directories so frameworks do not
    share them. See also ``mcp_tool_prefix`` and ``fw_display_name``."""
    try:
        return str(getattr(active_framework(), "name", "roboeval")) or "roboeval"
    except Exception:
        return "roboeval"


def fw_display_name() -> str:
    """The active framework's title-cased name for prompts, e.g. ``RoboEval``.

    ``"the framework"`` on error, rather than a RoboEval default."""
    try:
        return str(getattr(active_framework(), "name", "the framework")).title().replace("Roboeval", "RoboEval")
    except Exception:
        return "the framework"


def framework_prompt_facts() -> tuple:
    """``(name, base_class, mcp_ref, task_library_root)`` of the active framework
    for authoring system prompts.

    ``base_class`` is the first class in ``base_class_decl()``. If the
    descriptor fails, the fields keep their defaults: ``"RoboEval"``, ``""``,
    ``"the roboeval MCP"``, ``""``."""
    # Empty base_class makes the prompt omit that sentence rather than name RoboEval.
    name, base_class, mcp, tl = "RoboEval", "", "the roboeval MCP", ""
    with suppress(Exception):
        fw = active_framework()
        name = str(getattr(fw, "name", "roboeval")).title().replace("Roboeval", "RoboEval")
        bd = fw.base_class_decl() if callable(getattr(fw, "base_class_decl", None)) else ""
        base_class = bd.split(",")[0].strip() if bd else ""
        with suppress(Exception):
            mcp = f"the {mcp_tool_prefix().rstrip('_').split('__')[-1]} MCP"
        tlr = fw.task_library_root() if callable(getattr(fw, "task_library_root", None)) else None
        tl = str(tlr) if tlr else ""
    return name, base_class, mcp, tl


def rebrand(text: str) -> str:
    """Replace ``RoboEval`` in a prompt or label with the active framework's name.

    Covers prose (``"You are the RoboEval ..."``) and CamelCase labels
    (``"RoboEvalProposer"`` → ``"<Name>Proposer"``). Returns ``text``
    unchanged on error."""
    try:
        name = framework_prompt_facts()[0]
    except Exception:
        return text
    # Prompts are written with the RoboEval brand; on RoboEval this is a no-op.
    return text.replace("RoboEval", name)


# ── Lifecycle names, gripper code and the rig camera ─────────────────────────


# Task lifecycle method names (RoboEval's) used by compiled code and the
# validation tools; a descriptor's lifecycle_template may override any of them.
_LIFECYCLE_DEFAULT = {
    "reset_entrypoint": "_on_reset",
    "success_entrypoint": "_success",
    "step_hook": "_on_step",
    "stage_check_prefix": "_check_",
    # The harness-owned _place_*_layout hooks are not overridable.
    "init_entrypoint": "_initialize_env",
    "items_entrypoint": "_items",
    "task_info_entrypoint": "_get_task_info",
}


# Legal lifecycle_template keys that are flags, not entrypoint names (no default).
_LIFECYCLE_FLAGS = {"reset_returns_super"}


def lifecycle_entrypoints() -> dict:
    """Lifecycle entrypoint names for the active descriptor, merged per key
    over the RoboEval defaults.

    A ``lifecycle_template()`` that raises propagates, and an unknown key
    raises ValueError (``_merged_lifecycle``): falling back to the default
    names would compile but never call the framework's hooks."""
    getter = getattr(active_framework(), "lifecycle_template", None)
    return _merged_lifecycle(getter() if callable(getter) else None)


def _merged_lifecycle(override: Optional[dict]) -> dict:
    """Merge a descriptor's ``lifecycle_template`` over the defaults.

    Raises ValueError on an unknown key, so a typo cannot compile and silently
    change nothing. ``compiler_render._lifecycle`` uses this too, so both
    accept the same keys.
    """
    if not override:
        return dict(_LIFECYCLE_DEFAULT)
    unknown = set(override) - set(_LIFECYCLE_DEFAULT) - _LIFECYCLE_FLAGS
    if unknown:
        raise ValueError(
            f"lifecycle_template() declares unknown key(s) {sorted(unknown)}. "
            f"Accepted: {sorted(set(_LIFECYCLE_DEFAULT) | _LIFECYCLE_FLAGS)}. "
            f"An unknown key used to merge silently and dispatch nothing, so "
            f"a typo compiled green and left the default name everywhere."
        )
    return {**_LIFECYCLE_DEFAULT, **override}


# RoboEval's robot ABI as code expressions for the invariant renderer
# (expressions, like env_hooks, because call signatures differ by framework).
_GRIPPER_FRAGMENTS_DEFAULT = {
    "sides": "self.robot.grippers",
    "pose": "self.robot.get_gripper_position(side)",
    "holding": "self.robot.is_gripper_holding_object_any(side)",
}


def gripper_fragments() -> "Optional[dict]":
    """Code expressions for the active framework's grippers, or None if it has
    no robot handle.

    Returns ``{"sides", "pose", "holding"}`` expressions (RoboEval's are in
    ``_GRIPPER_FRAGMENTS_DEFAULT``). ``manifest_expander._expand_invariants``
    renders robot-coupled invariants with them, so another framework's task
    schema does not get RoboEval's robot API, which the authoring model would
    then copy.

    A descriptor without ``gripper_handles()`` gets the RoboEval fragments.
    If it returns None or {}, this returns None and the expander refuses
    robot-coupled invariants. Raises ValueError unless the returned dict has
    exactly the three keys, since a partial map would mix RoboEval calls into
    another framework's class. Read with getattr, not a Protocol member, for
    the reason given in ``rig_camera_name``.
    """
    getter = getattr(active_framework(), "gripper_handles", None)
    if not callable(getter):
        return dict(_GRIPPER_FRAGMENTS_DEFAULT)
    override = getter()
    if not override:
        return None
    keys = set(_GRIPPER_FRAGMENTS_DEFAULT)
    if set(override) != keys:
        raise ValueError(
            f"gripper_handles() returned keys {sorted(override)}; expected "
            f"exactly {sorted(keys)}. Return all three (each a code "
            f"expression against this framework's robot handle), or return "
            f"None to declare that this framework has no robot handle."
        )
    return dict(override)


def rig_camera_name() -> "Optional[str]":
    """MJCF name of the camera the policy observes through, from the active
    descriptor's optional ``rig_camera()``; None if not declared or on error.

    Relative direction tokens (left, right, front, back, ...) are egocentric
    to this camera, so ``direction_semantics.rig_frame`` needs it at rollout.
    The ``_robocommons_rig_view`` stash that ``robot_attach._audit_rig_view``
    writes exists only after authoring-time scene composition. Without this
    name, a framework whose camera is not named ``external`` has no rig frame
    at rollout, and relative directions fail there after passing every
    authoring-time check. With None, relative directions fail closed.

    Read with getattr rather than declared on the Protocol: a new Protocol
    method would make every descriptor lacking it fail isinstance.
    """
    getter = getattr(active_framework(), "rig_camera", None)
    try:
        return getter() if callable(getter) else None
    except Exception:
        return None


# ── Booting a task env ───────────────────────────────────────────────────────


def task_attr(obj: Any, name: str, default: Any = None) -> Any:
    """Read ``name`` on ``obj``, returning ``default`` when ``obj`` or the attribute is ``None``."""
    if obj is None:
        return default
    val = getattr(obj, name, None)
    return default if val is None else val


def instantiate_env_seeded(cls: type, *, resolution: tuple = (1200, 1200),
                           workspace: Optional[Any] = None,
                           seed: int = 0,
                           preset: Optional[str] = None,
                           robot: Optional[str] = None,
                           robot_pose: Optional[Any] = None,
                           robot_config: Optional[dict] = None,
                           render: bool = True) -> Any:
    """Build and reset a task env through the active descriptor.

    ``preset``, ``robot``, ``robot_pose`` and ``robot_config`` default to the
    class's ``_ROBOCOMMONS_PRESET``, ``_ROBOCOMMONS_ROBOT``, ``_ROBOCOMMONS_ROBOT_POSE`` and
    ``_ROBOCOMMONS_ROBOT_CONFIG`` and are checked by :func:`validate_domain_options`.
    The domain manifest names the preset and robot; how a framework realizes
    them (RoboEval preset YAML, robosuite layout ids, a MolmoSpaces config) is
    up to its descriptor.

    Composed scene (the class's ``ROBOCOMMONS_ENV_KWARGS`` has ``scene_xml`` or
    ``scene_spec``): boots a ``RawSceneEnv``, wraps the task class around it,
    binds scene aliases, attaches the robot and runs the task's reset. If the
    reset raises MeasuredInfeasibilityError or PlacementSamplingError, the
    robot is re-attached at the next ranked base candidate and the reset
    retried, up to STANCE_RETRY_CAP (default 3) times unless ``robot_pose``
    fixes the base; then the error is re-raised.

    Otherwise calls the descriptor's ``instantiate_env``, passing
    ``workspace``, ``seed``, ``preset`` and ``robot`` only if its signature
    accepts them; a descriptor without ``seed`` uses its own reset seed. If it
    raises NotImplementedError and the descriptor has ``build_from_config``,
    boots through :func:`build_env_from_registry`.

    Raises ValueError for a robot_pose or robot_config the framework cannot
    apply, and NotImplementedError for ``render=False`` when it does not
    accept that."""
    import inspect

    fw = active_framework()
    fn = fw.instantiate_env
    # The compiled class carries preset/robot/scene hints; explicit kwargs win.
    if preset is None:
        preset = task_attr(cls, "_ROBOCOMMONS_PRESET")
    if robot is None:
        robot = task_attr(cls, "_ROBOCOMMONS_ROBOT")
    pose_hint = (robot_pose if robot_pose is not None
                 else task_attr(cls, "_ROBOCOMMONS_ROBOT_POSE"))
    config_hint = (robot_config if robot_config is not None
                   else task_attr(cls, "_ROBOCOMMONS_ROBOT_CONFIG"))
    validate_domain_options({"robot": robot, "robot_pose": pose_hint, "robot_config": config_hint})
    scene_fn = task_attr(cls, "_ROBOCOMMONS_SCENE")
    if callable(scene_fn) and task_attr(cls, "ROBOCOMMONS_ENV_KWARGS") is None:
        built = scene_fn()
        if built:
            cls.ROBOCOMMONS_ENV_KWARGS = built
    # Composed scene: framework ctors don't take scene_xml, so boot a
    # RawSceneEnv and wrap the task class around it (the task supplies the
    # lifecycle hooks). The task gets the raw env as ``_env`` plus mirrored raw
    # accessors, and is reset through the descriptor's reset entrypoint.
    _kw = task_attr(cls, "ROBOCOMMONS_ENV_KWARGS") or {}
    if isinstance(_kw, dict) and (_kw.get("scene_xml") or _kw.get("scene_spec") is not None):
        from robocommons.core.scene_assembly import RawSceneEnv
        # Scene-native props are the task's props too, so they join the census
        # scope; their words resolve only after the bind below.
        raw = RawSceneEnv(_kw.get("scene_xml"), scene_spec=_kw.get("scene_spec"),
                          aliases=_kw.get("aliases"),
                          donors=tuple(_kw.get("donors") or ())
                          + tuple(_kw.get("scene_props") or ()),
                          joint_qpos=_kw.get("joint_qpos"))
        raw._robocommons_native_scene_path = _kw.get("native_scene_path")
        # Pruned native bodies are exported as scene_modifications.removed_objects.
        if _kw.get("removed_objects"):
            raw._robocommons_removed_objects = [
                str(n) for n in _kw["removed_objects"]]
        # Re-samplers fall back to env.np_random; unset, they'd use numpy's global RNG.
        import numpy as _np_seed
        raw.np_random = _np_seed.random.default_rng(seed)
        # The emitted _robocommons_rng() records the episode seed from env.seed.
        raw.seed = int(seed)
        cls = _concretize_abstract_task(cls)
        try:
            _req = [p for p in inspect.signature(cls.__init__).parameters.values()
                    if p.name != "self"
                    and p.default is inspect.Parameter.empty
                    and p.kind in (inspect.Parameter.POSITIONAL_ONLY,
                                   inspect.Parameter.POSITIONAL_OR_KEYWORD)]
        except (TypeError, ValueError):
            _req = None
        task = None
        if _req is not None and len(_req) == 1:
            # One required arg may be the raw env, or something else entirely
            # (robocasa Kitchen's ``robots``), in which case fall through.
            try:
                task = cls(raw)
            except Exception:
                task = None
        if task is None:
            task = cls.__new__(cls)
        if getattr(task, "_env", None) is None:
            task._env = raw
        for _a in ("mj_model", "current_data", "object_manager", "donors",
                   "np_random", "seed"):
            if not hasattr(task, _a):
                setattr(task, _a, getattr(raw, _a))
        # Bind aliases to surfaces that hold the donors before the reset places
        # anything. Clear the previous boot's map first, or the bind is skipped.
        fw._resolved_aliases = {}
        # Stash first so the bind can pin a body a human chose; a word-only
        # binding is completed after the bind.
        _stash_workspace_binding(cls, raw)
        from robocommons.core.scene_assembly import bind_placeable_aliases
        bind_placeable_aliases(fw, raw, _kw.get("aliases"),
                               _kw.get("donors"),
                               scene_props=_kw.get("scene_props") or ())
        # Post-bind alias map for emit_episode_spec and resolve_body_id;
        # overwritten every boot so tasks never leak into each other.
        fw._resolved_aliases = dict(
            getattr(getattr(raw, "object_manager", None), "_aliases", None)
            or {})
        # No declared workspace binding (free-form tasks may omit it): use the
        # first bound non-prop alias. Otherwise the base is placed from the props'
        # staged positions, which lie off-scene until the layout re-seats them.
        _wb_seed = getattr(raw, "_workspace_binding", None) or {}
        if not _wb_seed.get("word"):
            _al = dict(getattr(getattr(raw, "object_manager", None),
                               "_aliases", None) or {})
            _propw = {str(x) for x in (getattr(raw, "donors", None) or ())}
            _surf = [str(w) for w in (_kw.get("aliases") or {})
                     if str(w) not in _propw and str(w) in _al]
            if _surf:
                raw._workspace_binding = {"word": _surf[0],
                                          "body": str(_al[_surf[0]]),
                                          "kind": "top"}
                print(f"[framework][boot] no _ROBOCOMMONS_WORKSPACE_BINDING — derived "
                      f"workspace from fixtures: {_surf[0]!r} -> "
                      f"{_al[_surf[0]]!r} (co-selection now anchors the base)",
                      file=sys.stderr, flush=True)
        # Stash before any census or reset so every base pose anchors to the
        # chosen fixture; a word-only binding is completed from the alias map.
        _stash_workspace_binding(cls, raw, resolved=fw._resolved_aliases)
        # The task copies the raw env's binding so the two cannot diverge.
        _rwb = getattr(raw, "_workspace_binding", None)
        if isinstance(_rwb, dict):
            task._workspace_binding = dict(_rwb)
        else:
            _stash_workspace_binding(cls, task, resolved=fw._resolved_aliases)
        # Scene props' boot orientations are settled poses: record them as the
        # tilt reference before the reset or the robot attach moves anything.
        _nrq = {}
        for _w in (_kw.get("scene_props") or ()):
            try:
                b = raw.object_manager.get_object_body_id(str(_w))
                _nrq[str(_w)] = tuple(
                    float(v) for v in raw.current_data.xquat[int(b)])
            except Exception as _e:
                print(f"[framework][boot] native rest-quat skipped for "
                      f"{_w!r}: {_e}", file=sys.stderr)
        raw._native_rest_quats = _nrq
        # The attach scorer targets the manifest workspace box, where the
        # layout seats donors; None means no box.
        raw._robocommons_workspace = workspace
        raw._robocommons_interaction_targets = tuple(
            task_attr(cls, "_ROBOCOMMONS_INTERACTION_TARGETS") or ())
        from robocommons.core.scene_assembly import attach_robot_into_env
        # Snapshot the robot-less scene: a base retry must restore it first or
        # it would attach a second robot.
        _pre_scene = (getattr(raw, "mj_model", None),
                      getattr(raw, "current_data", None),
                      getattr(raw, "object_manager", None),
                      getattr(raw, "_scene_spec", None),
                      getattr(raw, "_scene_spec_model", None))
        # Stored on the env so base retries attach with the same robot_config.
        if config_hint is not None:
            raw._robocommons_robot_config = fw.validate_robot_config(config_hint)
        fixed_pose = None
        if pose_hint is not None:
            import math
            from robocommons.domains.manifest.schema import RobotPoseSpec
            mount = RobotPoseSpec.model_validate(pose_hint)
            half_yaw = math.radians(mount.yaw_deg) / 2.0
            fixed_pose = list(mount.position) + [math.cos(half_yaw), 0.0, 0.0, math.sin(half_yaw)]
            existing_robot = getattr(fw, "robot_base_body_id", lambda env: None)(raw)
            if existing_robot is not None:
                from robocommons.core.robot_attach import _is_planar_mobile_base
                if not _is_planar_mobile_base(raw.mj_model, int(existing_robot)):
                    raise ValueError("Explicit robot_pose cannot replace a robot already attached by the native preset")
        # Attaching reloads the scene through MjSpec.to_xml(), which drops an
        # attached donor's own MJCF directory; attach would then fail open and
        # leave a robot-less scene. Fail here with the fix instead.
        _spec = getattr(raw, "_scene_spec", None)
        if (_spec is not None and callable(getattr(fw, "attach_robot", None))
                and getattr(fw, "robot_base_body_id", lambda env: None)(raw) is None):
            from robocommons.core.scene_assembly import unportable_asset_refs
            unportable = unportable_asset_refs(_spec)
            if unportable:
                raise ValueError(
                    "Donor asset files are relative to their own MJCF directory, which "
                    f"the robot-attach scene reload drops: {unportable[:5]}. Before attach_body, "
                    "make the donor's files absolute: for m in child.meshes: m.file = "
                    "os.path.join(child.modelfiledir, child.meshdir, m.file); likewise "
                    "textures with child.texturedir.")
        attached = attach_robot_into_env(raw, fw, **({"base_pose": fixed_pose} if fixed_pose else {}))
        if (fixed_pose is not None or config_hint is not None) and not attached:
            reason = (task_attr(raw, "_robocommons_stance_evidence") or {}).get("reason")
            raise ValueError("The specified fixed robot_pose/native robot_config could not be attached"
                             + (f": {reason}" if reason else ""))
        def _sync_after_attach():
            # Attach replaced model, data and object_manager; refresh the task's copies.
            for _a in ("mj_model", "current_data", "object_manager"):
                if _a in getattr(task, "__dict__", {}):
                    setattr(task, _a, getattr(raw, _a))
            # Attach may rebind the workspace surface; re-copy it or goal
            # predicates target the pre-attach body.
            rwb = getattr(raw, "_workspace_binding", None)
            if isinstance(rwb, dict):
                task._workspace_binding = dict(rwb)
            rwc = getattr(raw, "_workspace_candidates", None)
            if rwc is not None:
                task._workspace_candidates = rwc
            # Same for the alias map that resolve_body_id reads.
            fw._resolved_aliases = dict(
                getattr(getattr(raw, "object_manager", None), "_aliases", None)
                or {})
        if attached:
            _sync_after_attach()
        # _robocommons_* stashes are read through robocommons_stash, but emitted code
        # passes the task to measured_prop_for, so expose the rest quats there.
        if not hasattr(task, "_native_rest_quats"):
            task._native_rest_quats = _nrq
        _names = lifecycle_entrypoints()
        _reset = getattr(task, _names["reset_entrypoint"], None) \
            or getattr(task, "reset", None)
        if callable(_reset):
            def _do_reset():
                try:
                    if "stage" in inspect.signature(_reset).parameters:
                        _reset(stage="initial")
                    else:
                        _reset()
                except (TypeError, ValueError):
                    _reset()
            # If the layout is infeasible from this stance, re-attach at the next
            # ranked base candidate (the base is fixed per episode) and retry,
            # up to STANCE_RETRY_CAP; then re-raise.
            from robocommons.core.errors import (
                MeasuredInfeasibilityError, PlacementSamplingError,
            )
            try:
                from robocommons.core.env import genv as _genvR
                _cap = int(_genvR("STANCE_RETRY_CAP", "3") or "3")
            except Exception:
                _cap = 3
            _cands = ([] if fixed_pose is not None else
                      list(task_attr(raw, "_robocommons_base_candidates") or []))
            _tried = 0
            while True:
                try:
                    _do_reset()
                    break
                except (MeasuredInfeasibilityError, PlacementSamplingError):
                    while _tried < _cap and _tried < len(_cands):
                        _alt = _cands[_tried]
                        _tried += 1
                        # restore the robot-less scene, then attach at _alt
                        (raw.mj_model, raw.current_data, raw.object_manager,
                         raw._scene_spec, raw._scene_spec_model) = _pre_scene
                        if not attach_robot_into_env(raw, fw,
                                                     base_pose=_alt):
                            continue
                        print(f"[framework][boot] layout infeasible at the "
                              f"current stance — re-attached at ranked base "
                              f"candidate {_tried}/{min(_cap, len(_cands))} "
                              f"({float(_alt[0]):.2f},{float(_alt[1]):.2f}) "
                              f"and re-running the layout", file=sys.stderr,
                              flush=True)
                        _sync_after_attach()
                        break
                    else:
                        raise  # no base gives a feasible layout
        return task
    try:
        params = inspect.signature(fn).parameters
        accepts_kwargs = any(
            p.kind is inspect.Parameter.VAR_KEYWORD for p in params.values()
        )
    except (TypeError, ValueError):
        params, accepts_kwargs = {}, True  # builtin/odd callable — try full call
    kwargs: dict = {"resolution": resolution}
    if pose_hint is not None:
        if "robot_pose" not in params:
            raise ValueError("Explicit robot_pose requires native pose support or a composed scene with native robot attachment")
        kwargs["robot_pose"] = pose_hint
    if config_hint is not None:
        if "robot_config" not in params:
            raise ValueError("Explicit robot_config requires native constructor support or composed robot attachment")
        kwargs["robot_config"] = config_hint
    if not render:
        if not (accepts_kwargs or "render" in params):
            raise NotImplementedError(
                f"{fw.name} has not declared nonvisual task construction; "
                "use its native configuration or render=True")
        kwargs["render"] = False
    if accepts_kwargs or "workspace" in params:
        kwargs["workspace"] = workspace
    if accepts_kwargs or "seed" in params:
        kwargs["seed"] = seed
    if preset is not None and (accepts_kwargs or "preset" in params):
        kwargs["preset"] = preset
    if robot is not None and (accepts_kwargs or "robot" in params):
        kwargs["robot"] = robot
    try:
        env = fn(cls, **kwargs)
    except NotImplementedError:
        # Sampler-style frameworks (MolmoSpaces) boot from a config registry.
        # Without build_from_config the error may come from candidate code, so re-raise it.
        if not callable(getattr(fw, "build_from_config", None)):
            raise
        env = build_env_from_registry(fw, cls, resolution=resolution,
                                      workspace=workspace, seed=seed, render=render)
    _stash_workspace_binding(cls, env)
    return env


def validate_domain_options(metadata: dict) -> None:
    """Raise ValueError if the active framework cannot provide the robot,
    robot_pose or robot_config named in ``metadata``."""
    import inspect

    fw = active_framework()
    robot = metadata.get("robot")
    validate_robot = getattr(fw, "validate_robot", None)
    if robot and callable(validate_robot):
        validate_robot(robot)
    if robot and not callable(validate_robot):
        constructors = (getattr(fw, "instantiate_env", None), getattr(fw, "scene_for_preset", None))
        accepts_robot = any(callable(fn) and "robot" in inspect.signature(fn).parameters
                            for fn in constructors)
        if not accepts_robot:
            raise ValueError(f"{fw.name} does not declare robot selection; got {robot!r}")
    if metadata.get("robot_pose") is not None:
        from robocommons.domains.manifest.schema import RobotPoseSpec
        RobotPoseSpec.model_validate(metadata["robot_pose"])
        native = getattr(fw, "instantiate_env", None)
        native_pose = callable(native) and "robot_pose" in inspect.signature(native).parameters
        if not native_pose and not callable(getattr(fw, "attach_robot", None)):
            raise ValueError(f"{fw.name} does not support an explicit robot_pose in task authoring")
    config = metadata.get("robot_config")
    if config is not None:
        validate_config = getattr(fw, "validate_robot_config", None)
        if not callable(validate_config):
            raise ValueError(f"{fw.name} does not support explicit native robot_config")
        validate_config(config)


def _concretize_abstract_task(cls: type) -> type:
    """``cls``, or a subclass with no-op stubs for its abstract methods.

    Composed-scene tasks implement only the harness lifecycle; the framework's
    abstract RL methods (e.g. molmo ``get_reward``) are never called."""
    missing = getattr(cls, "__abstractmethods__", None)
    if not missing:
        return cls
    stubs = {name: (lambda self, *a, **k: None) for name in missing}
    return type(cls.__name__, (cls,), stubs)


def _stash_workspace_binding(cls, env, resolved=None) -> None:
    """Copy the class's ``_ROBOCOMMONS_WORKSPACE_BINDING`` onto ``env._workspace_binding``.

    A word-only binding is stashed as is; ``bind_placeable_aliases`` fills the
    body. ``resolved`` (word -> body) completes it only where that bind never
    ran. Never overwrites an existing body; never raises."""
    with suppress(Exception):
        existing = getattr(env, "_workspace_binding", None)
        wb = (dict(existing) if isinstance(existing, dict)
              else dict(task_attr(cls, "_ROBOCOMMONS_WORKSPACE_BINDING") or {}))
        if not wb.get("word") and not wb.get("body"):
            return
        if not wb.get("body") and resolved:
            body = resolved.get(str(wb.get("word", "")))
            if body:
                wb["body"] = str(body)
        env._workspace_binding = wb


def build_env_from_registry(fw: Any, cls: type, *,
                            resolution: tuple = (1200, 1200),
                            workspace: Optional[Any] = None,
                            seed: int = 0, render: bool = True) -> Any:
    """Boot an env from the framework's config registry instead of the task class.

    Some frameworks build their env inside a task sampler driven by named
    configs (MolmoSpaces registers them with ``@register_config``), so their
    ``instantiate_env(cls, ...)`` raises NotImplementedError. Such a
    descriptor provides the optional ``build_from_config(config_name, *,
    resolution, workspace, seed)``. The config name is the class's
    ``ROBOCOMMONS_CONFIG_NAME``, else ``RoboCommons{TaskClass}Config``, the name
    ``emit_companions`` generates. Raises NotImplementedError if the
    descriptor has no ``build_from_config``."""
    builder = getattr(fw, "build_from_config", None)
    if not callable(builder):
        raise NotImplementedError(
            f"{type(fw).__name__}.instantiate_env is not implemented and the "
            f"descriptor advertises no build_from_config(config_name, ...) "
            f"seam — add one (see molmospaces_descriptor.build_from_config)."
        )
    name = task_attr(cls, "ROBOCOMMONS_CONFIG_NAME") or f"RoboCommons{cls.__name__}Config"
    # A nonvisual request must never silently re-enable a fallback renderer.
    return builder(name, resolution=resolution, workspace=workspace, seed=seed,
                   **({"render": False} if not render else {}))


def resolve_workspace_bounds(workspace: Optional[Any]) -> Optional[tuple]:
    """Normalize a manifest workspace to ``((x_lo, x_hi), (y_lo, y_hi))``.

    That is the shape ``RoboEvalEnv.set_workspace_bounds`` takes. Accepts:

      - ``None`` → ``None`` (no workspace declared; placement stays unbounded).
      - a ``WorkspaceSpec``, or any object with two-element ``x_range`` /
        ``y_range`` sequences.
      - an already-shaped ``((x_lo, x_hi), (y_lo, y_hi))`` tuple or list.

    Returns ``None`` for malformed input rather than raising, so a bad
    declaration cannot break env construction. Only the shape is adapted;
    ordering and degenerate ranges are left to ``set_workspace_bounds``."""
    if workspace is None:
        return None
    # WorkspaceSpec (or duck-typed) — has x_range / y_range sequences.
    xr = getattr(workspace, "x_range", None)
    yr = getattr(workspace, "y_range", None)
    if xr is not None and yr is not None:
        try:
            return ((float(xr[0]), float(xr[1])), (float(yr[0]), float(yr[1])))
        except (TypeError, ValueError, IndexError):
            return None
    # Already a ((xlo, xhi), (ylo, yhi)) pair.
    try:
        (xa, xb), (ya, yb) = workspace
        return ((float(xa), float(xb)), (float(ya), float(yb)))
    except (TypeError, ValueError):
        return None


def robocommons_stash(env, name: str, default=None):
    """Read a ``_robocommons_*`` stash from a task or its raw env.

    The stashes (base pose and size, reach, rig view, removed objects, stage
    grasp) are written on the raw scene env during boot and layout, but many
    readers hold the task wrapper, whose raw env is ``task._env``. Reads
    ``env.<name>``, else ``env._env.<name>``, at call time, so later writes to
    the raw env are seen. Returns ``default`` if both are None."""
    v = task_attr(env, name, None)
    if v is None:
        v = task_attr(getattr(env, "_env", None), name, None)
    return default if v is None else v


# ── Public names ─────────────────────────────────────────────────────────────


__all__ = [
    "FrameworkDescriptor", "active_framework", "set_framework",
    "resolve_framework", "set_framework_by_name", "resolve_workspace_bounds",
    "instantiate_env_seeded", "mcp_tool_prefix", "framework_name", "fw_display_name",
    "framework_prompt_facts", "rebrand", "robocommons_stash", "task_attr",
]
