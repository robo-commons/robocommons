"""Render a crawled descriptor draft dictionary into ``robocommons_descriptor.py`` source.

High-level role:
  Final code-emission stage of framework onboarding: translates the
  ``{member: (value, evidence)}`` draft produced by ``crawl.draft`` into a
  self-contained Python class implementing ``FrameworkDescriptor`` (plus any
  verified optional capabilities).

Low-level layout:
  1. ``CRAWL_FORMAT`` version stamp checked by ``auto_register.crawl_outdated``.
  2. ``_emit_protostub``: fail-open defaults for zero-arg Protocol members and
     raising ``TODO(crawl)`` stubs for unresolved argument-taking Protocol members.
  3. ``_emit_field``: per-kind emitters (``instantiate_env`` with ``RawSceneEnv`` +
     ``attach_robot_into_env`` composed-scene boot, ``build_probe_env``,
     ``sandbox_pythonpath``, ``raw_model``/``raw_data``/``physics_handle`` seams,
     ``scene_for_preset``, ``settle``, ``step_physics``, ``env_hooks``).
  4. ``render_descriptor_draft``: orders class attributes and methods and appends
     ``probe_provenance``, ``runtime_python``, ``rig_camera``, and
     ``robot_base_body_id``.
"""
from __future__ import annotations

from typing import Optional

from robocommons.frameworks.onboarding.crawl.reflect import _EMIT

#: Version of the rendered descriptor, stamped into each one. Bump it when a
#: crawler change should reach existing descriptors: the onboarding gate reports
#: an older or missing stamp, and the CLI re-crawls before the onboarding skill.
CRAWL_FORMAT = 1


def _emit_protostub(member: str) -> list:
    """Source lines for a stub of an unresolved Protocol member.

    Members taking arguments raise NotImplementedError; no-argument members
    return (), [] or None according to their return type."""
    import inspect
    try:
        from robocommons.core.framework import FrameworkDescriptor
        sig = inspect.signature(getattr(FrameworkDescriptor, member))
        takes_args = any(p != "self" for p in sig.parameters)
        ret = str(sig.return_annotation).lower()
    except Exception:
        # Not on the Protocol (e.g. emit_companions): use the raising stub,
        # never a silent None.
        takes_args, ret = True, ""
    if takes_args:  # env/cls/prop taking → needs a real implementation body
        return [f"    def {member}(self, *args, **kwargs):",
                f"        raise NotImplementedError('TODO(crawl): implement "
                f"{member} for this framework')", ""]
    fo = "()" if "tuple" in ret else "[]" if "list" in ret else "None"
    return [f"    def {member}(self):",
            f"        return {fo}  # TODO(crawl): fail-open Protocol default "
            f"(implement only if the framework needs it)", ""]


def _emit_field(field: str, value, evidence) -> list:
    """One field → its descriptor source lines, dispatched on ``_EMIT`` kind."""
    if evidence == "protostub":
        return _emit_protostub(field)
    kind = _EMIT.get(field, "method0")

    # build_from_config: config-registry boot; build_env_from_registry uses it
    # when instantiate_env raises.
    if kind == "registry":
        r = value
        getter = r.get("getter") or "get_config_class"
        chain = (f"cfg.{r['sampler_field']}.{r['sampler_kwarg']}(cfg)"
                 if r.get("sampler_field")
                 else "cfg  # TODO(crawl): sampler chain not found in the example")
        return [
            "    def build_from_config(self, config_name, *, "
            "resolution=(1200, 1200), workspace=None, seed=0, render=True):",
            f"        # crawl: {evidence}",
            "        # TODO(crawl): VERIFY — getter + sampler chain read from "
            "the framework's example.",
            f"        from {r['registry_module']} import {getter}",
            f"        cfg = {getter}(config_name)()",
            "        try:",
            "            cfg.seed = int(seed)",
            "        except Exception:",
            "            pass",
            f"        sampler = {chain}",
        ] + (
            # Sampler methods come from its class; unknown ones raise, never a guess.
            [f"        sampler.{r['sampler_build']}()",
             f"        return sampler.{r['sampler_env_attr']}"]
            if r.get("sampler_build") and r.get("sampler_env_attr") else
            ["        raise NotImplementedError(",
             "            'TODO(crawl): sampler scene-build/env ABI not "
             "discovered — verify against the framework')"]
        ) + [""]

    # emit_companions: discovered names are baked in now; the setdefault line is
    # a plain string so {task_class_name} stays a field of the emitted f-string.
    if kind == "companions":
        r = value
        return [
            "    def emit_companions(self, task_class_name, **_ignored):",
            f"        # crawl: {evidence}",
            '        return f"""\\',
            f"from {r['config_base_module']} import {r['config_base']}",
            "",
            "",
            f"class RoboCommonsPredicateTaskConfig({r['config_base']}):",
            "    pass  # judge_success is the MEASURED predicate; no task-specific "
            "fields",
            "",
            "",
            "try:",
            f"    from {r['gate_module']} import {r['mapping_name']} as _ROBOCOMMONS_TCC",
            '    _ROBOCOMMONS_TCC.setdefault("{task_class_name}", RoboCommonsPredicateTaskConfig)',
            "except Exception as _exc:",
            "    import sys as _sys",
            '    print("[robocommons.companion] eval-dispatch registration deferred:",'
            " _exc, file=_sys.stderr)",
            '        """',
            "",
        ]

    # clone_native_subtree: delegates to the core; drafted only after a passing echo.
    if kind == "clone_native":
        return [
            "    def clone_native_subtree(self, scene_xml, body_name, "
            "new_names, *, base_assets=None):",
            f"        # crawl: {evidence}",
            "        from robocommons.core.scene_assembly import "
            "clone_native_subtree",
            "        return clone_native_subtree(scene_xml, body_name, "
            "new_names, base_assets=base_assets)",
            ""]

    # instantiate_env: composed-scene RawSceneEnv fast-path + native boot recipe.
    if kind == "instantiate":
        pose_fields = value.get("robot_pose_fields")
        lines = [
            "    def instantiate_env(self, cls, *, resolution=(1200, 1200), "
            "workspace=None, seed=0" + (", robot_pose=None" if pose_fields else "") + "):",
            f"        # crawl: {evidence}",
            "        _scene_fn = getattr(cls, '_ROBOCOMMONS_SCENE', None)",
            "        if callable(_scene_fn) and getattr(cls, 'ROBOCOMMONS_ENV_KWARGS', None) is None:",
            "            _built = _scene_fn()",
            "            if _built:",
            "                cls.ROBOCOMMONS_ENV_KWARGS = _built",
            "        _kw = getattr(cls, 'ROBOCOMMONS_ENV_KWARGS', None) or {}",
            "        if isinstance(_kw, dict) and (_kw.get('scene_xml') or _kw.get('scene_spec') is not None):",
            "            import inspect",
            "            import numpy as _np_seed",
            "            from robocommons.core.framework import (",
            "                _concretize_abstract_task, _stash_workspace_binding)",
            "            from robocommons.core.robot_attach import attach_robot_into_env",
            "            from robocommons.core.scene_assembly import RawSceneEnv, bind_placeable_aliases",
            "            _al = _kw.get('aliases')",
            "            _raw = RawSceneEnv(",
            "                _kw.get('scene_xml'), scene_spec=_kw.get('scene_spec'), aliases=_al,",
            "                donors=tuple(_kw.get('donors') or ()) + tuple(_kw.get('scene_props') or ()),",
            "                joint_qpos=_kw.get('joint_qpos'))",
            "            _raw.np_random = _np_seed.random.default_rng(seed)",
            "            _raw.seed = int(seed)",
            "            _raw._robocommons_workspace = workspace",
            "            self._resolved_aliases = {}",
            "            _stash_workspace_binding(cls, _raw)",
            "            bind_placeable_aliases(",
            "                self, _raw, _al, _kw.get('donors'),",
            "                scene_props=_kw.get('scene_props') or ())",
            "            self._resolved_aliases = dict(",
            "                getattr(getattr(_raw, 'object_manager', None), '_aliases', None) or {})",
            "            if not (getattr(_raw, '_workspace_binding', None) or {}).get('word'):",
            "                _propw = {str(x) for x in (getattr(_raw, 'donors', None) or ())}",
            "                _surf = [str(w) for w in (_al or {})",
            "                         if str(w) not in _propw and str(w) in self._resolved_aliases]",
            "                if _surf:",
            "                    _raw._workspace_binding = {",
            "                        'word': _surf[0], 'body': str(self._resolved_aliases[_surf[0]]), 'kind': 'top'}",
            "            _stash_workspace_binding(cls, _raw, resolved=self._resolved_aliases)",
            "            attach_robot_into_env(_raw, self)",
            "            self._resolved_aliases = dict(",
            "                getattr(getattr(_raw, 'object_manager', None), '_aliases', None) or {})",
            "            _cls = _concretize_abstract_task(cls)",
            "            _task = _cls.__new__(_cls)",
            "            _task._env = _raw",
            "            for _a in ('mj_model', 'current_data', 'object_manager', 'donors', 'np_random', 'seed'):",
            "                setattr(_task, _a, getattr(_raw, _a))",
            "            if isinstance(getattr(_raw, '_workspace_binding', None), dict):",
            "                _task._workspace_binding = dict(_raw._workspace_binding)",
            "            _reset_name = (self.lifecycle_template() or {}).get('reset_entrypoint') or 'reset'",
            "            _reset = getattr(_task, _reset_name, None) or getattr(_task, 'reset', None)",
            "            if callable(_reset):",
            "                try:",
            "                    if 'stage' in inspect.signature(_reset).parameters:",
            "                        _reset(stage='initial')",
            "                    else:",
            "                        _reset()",
            "                except (TypeError, ValueError):",
            "                    _reset()",
            "            return _task",
        ]
        for imp in value["imports"]:
            lines.append(f"        {imp}")
        for bl in value["body"].splitlines():
            if pose_fields and bl == "env.reset()":
                lines += [
                    "        if robot_pose is None:",
                    "            robot_pose = getattr(cls, '_ROBOCOMMONS_ROBOT_POSE', None)",
                    "        if robot_pose is not None:",
                    "            import math",
                    "            import numpy as np",
                    "            from robocommons.domains.manifest.schema import RobotPoseSpec",
                    "            mount = RobotPoseSpec.model_validate(robot_pose)",
                    "            half_yaw = math.radians(mount.yaw_deg) / 2",
                    f"            env.{pose_fields[0]} = np.asarray(mount.position, dtype=float)",
                    f"            env.{pose_fields[1]} = np.array([math.cos(half_yaw), 0., 0., math.sin(half_yaw)])",
                ]
            lines.append(f"        {bl}")
        lines.append("")
        return lines

    # build_probe_env: generic probe scene accepting xml str/bytes/Path or asset_mjcf().
    if kind == "probe_env":
        if value == "xml_only":
            err_msg = "'no native prop classes configured; pass xml_path'"
        elif value == "resolved":
            err_msg = "'asset_mjcf(prop_class) returned None; pass xml_path'"
        else:
            err_msg = (
                "'TODO(crawl): asset_mjcf(prop_class) is unfilled — the ONE '"
                "'per-framework data pointer build_probe_env needs'"
            )
        return [
            "    def build_probe_env(self, prop_class):",
            f"        # crawl: {evidence}",
            "        from pathlib import Path",
            "        from types import SimpleNamespace",
            "        from robocommons.core.measured_prop import build_raw_probe_scene, MeasuredProp",
            "        mjcf = prop_class if isinstance(prop_class, (str, bytes, Path)) else self.asset_mjcf(prop_class)",
            "        if mjcf is None:",
            f"            raise NotImplementedError({err_msg})",
            "        m, d, pid, sid = build_raw_probe_scene(mjcf)",
            "        return SimpleNamespace(",
            "            probe_asset=MeasuredProp(m, d, pid, support_body=sid),",
            "            table=MeasuredProp(m, d, sid), model=m, data=d)",
            ""]
    # asset_mjcf (below): a discovered class attribute renders as a getattr
    # read with a note to verify it; otherwise a TODO stub.
    if kind == "prop_pkg":
        if value is None:
            return [
                "    def prop_package(self):",
                f"        return None  # TODO(crawl): {evidence}",
                ""]
        return [
            "    def prop_package(self):",
            f"        # crawl: {evidence}",
            "        import importlib",
            "        try:",
            f"            return importlib.import_module({value!r})",
            "        except Exception:",
            "            return None  # fail-soft: discovery loop tolerates None",
            ""]

    if kind == "asset_ptr":
        if value is None:
            return [
                "    def asset_mjcf(self, prop_class):",
                f"        return None  # TODO(crawl): {evidence}",
                ""]
        return [
            "    def asset_mjcf(self, prop_class):",
            f"        # crawl: {evidence}",
            "        # TODO(crawl): VERIFY — a class-level attr may be a "
            "property or a path",
            "        # relative to the framework's asset root; confirm it "
            "yields a loadable MJCF.",
            f"        val = getattr(prop_class, {value!r}, None)",
            "        return val",
            ""]

    # framework_api_block: live signatures of the crawled classes; '' on failure
    # omits the block.
    if kind == "api_block":
        secs = ",\n".join(f"                {s!r}" for s in value)
        return [
            "    def framework_api_block(self):",
            f"        # crawl: {evidence}",
            "        try:",
            "            from robocommons.frameworks.onboarding.module_introspector import "
            "build_api_block",
            "            return build_api_block(sections=[",
            secs + ",",
            "            ])",
            "        except Exception:",
            "            return ''",
            ""]

    # camera_geometry: the camera module, imported lazily; None on failure.
    if kind == "camera_mod":
        return [
            "    def camera_geometry(self):",
            f"        # crawl: {evidence}",
            "        try:",
            "            import importlib",
            f"            return importlib.import_module({value!r})",
            "        except Exception:",
            "            return None",
            ""]

    if kind == "path_root":
        if isinstance(evidence, str) and evidence.startswith("const scan: "):
            target = evidence[len("const scan: "):].split()[0]
            if "." in target:
                mod_name, attr_name = target.rsplit(".", 1)
                return [
                    f"    def {field}(self):",
                    f"        # crawl: {evidence}",
                    "        import importlib",
                    "        from pathlib import Path",
                    "        try:",
                    f"            val = getattr(importlib.import_module({mod_name!r}), {attr_name!r}, None)",
                    "            return Path(val) if val else None",
                    "        except Exception:",
                    "            return None",
                    ""]
        return [
            f"    def {field}(self):",
            f"        # crawl: {evidence}",
            "        from pathlib import Path",
            f"        return Path({str(value)!r})",
            ""]

    if kind == "pkg_root":
        return [
            "    def sandbox_pythonpath(self):",
            f"        # crawl: {evidence}",
            "        import importlib.util",
            "        from pathlib import Path",
            f"        spec = importlib.util.find_spec({value!r})",
            "        if spec is None:",
            "            return None",
            "        locs = list(spec.submodule_search_locations or [])",
            "        if locs:",
            "            pkg_dir = Path(locs[0]).resolve()",
            "            if pkg_dir.parent.name in ('site-packages', 'dist-packages'):",
            "                return pkg_dir",
            "            return pkg_dir.parent",
            "        return Path(spec.origin).resolve().parent if spec.origin else None",
            ""]

    # settle: settle_raw over the raw handles, or (dict value) the env's own
    # settle method with the kwargs its signature accepts.
    if kind == "settle_raw":
        if value == "_seam":
            return [
                "    def settle(self, env, *, max_steps=0, strict=False):",
                f"        # crawl: {evidence}",
                "        from robocommons.core.control import settle_raw",
                "        from robocommons.core.measured_prop import _raw_model, _raw_data",
                "        return settle_raw(_raw_model(self, env), _raw_data(self, env), "
                "max_steps=max_steps or 500)",
                ""]
        if isinstance(value, dict):
            call_kw = []
            if "max_steps" in value["kwargs"]:
                call_kw.append("max_steps=_ms")
            if "strict" in value["kwargs"]:
                call_kw.append("strict=bool(strict)")
            return [
                "    def settle(self, env, *, max_steps=0, strict=False):",
                f"        # crawl: {evidence}",
                "        _ms = int(max_steps) or 500",
                f"        steps = int(env.{value['method']}({', '.join(call_kw)}))",
                '        return {"settle_steps": steps, "converged": steps < _ms}',
                ""]
        rm, rd = value
        return [
            "    def settle(self, env, *, max_steps=0, strict=False):",
            f"        # crawl: {evidence}",
            "        from robocommons.core.control import settle_raw",
            f"        return settle_raw(env.{rm}, env.{rd}, max_steps=max_steps or 500)",
            ""]

    # env_hooks: a complete dict (discovered fragments, opted-out metrics) or
    # None, which inherits the RoboEval default.
    if kind == "env_hooks":
        if value is None:
            return ["    def env_hooks(self):",
                    f"        return None  # TODO(crawl): {evidence}", ""]
        keys = "\n".join(f"            {k!r}: {v!r}," for k, v in value.items())
        return ["    def env_hooks(self):",
                f"        # crawl: {evidence}",
                "        return {", keys, "        }", ""]

    # resolve_body_id: convention comment / explicit method / TODO comment.
    if kind == "body_id":
        if value is None:
            tail = "" if evidence.endswith("no descriptor method needed") else " (TODO(crawl))"
            return [f"    # resolve_body_id: {evidence}{tail}", ""]
        if evidence.startswith("convention:"):
            return [f"    # resolve_body_id: {evidence} — no descriptor method needed", ""]
        meth = value.get("method") if isinstance(value, dict) else str(value)
        acc = value.get("accessor") if isinstance(value, dict) else None
        body = (f"        return {acc}.{meth}(obj)" if acc else
                f"        return env.object_manager.{meth}(obj)  "
                "# TODO(crawl): confirm the manager attribute "
                "(e.g. env.object_managers[idx])")
        return [
            "    def resolve_body_id(self, env, obj):",
            f"        # crawl: {evidence}",
            body,
            ""]

    # Unresolved → a TODO the skill points a human at (comment for the optional
    # raw-pointer seam, a fail-open stub otherwise).
    if value is None:
        if kind == "ptr_comment":
            tail = "" if evidence.endswith("no descriptor method needed") else " (TODO(crawl))"
            return [f"    # {field}: {evidence}{tail}", ""]
        if kind == "attr":
            return [f"    {field} = None  # TODO(crawl): {evidence}", ""]
        arg = {"is_target": "self, cls", "method_env": "self, env",
               "method_env_n": "self, env, n_steps"}.get(kind, "self")
        return [f"    def {field}({arg}):",
                f"        return None  # TODO(crawl): {evidence}", ""]

    if kind == "attr":
        return [f"    {field} = {value!r}  # crawl: {evidence}", ""]
    if kind == "ptr_comment":
        if isinstance(value, dict):
            seam = str(value.get("seam") or "")
            parts = tuple(p for p in seam.split(".") if p and p != "__direct__")
            is_model = field == "raw_model"
            raw_attr = "mj_model" if is_model else "current_data"
            leaf_attrs = ("mj_model", "model") if is_model else ("current_data", "mj_data", "data")
            unwrap_attr = "_model" if is_model else "_data"
            mj_cls = "MjModel" if is_model else "MjData"
            return [
                f"    def {field}(self, env):",
                f"        # crawl: {evidence}",
                "        import mujoco",
                f"        direct = getattr(env, {raw_attr!r}, None)",
                f"        if isinstance(direct, mujoco.{mj_cls}):",
                "            return direct",
                "        cur = env",
                f"        for _p in {parts!r}:",
                "            cur = getattr(cur, _p, None)",
                "            if cur is None:",
                "                return None",
                f"        for _a in {leaf_attrs!r}:",
                "            cand = getattr(cur, _a, None)",
                "            if cand is None:",
                "                continue",
                f"            for _u in ('ptr', {unwrap_attr!r}):",
                "                inner = getattr(cand, _u, None)",
                "                if inner is not None:",
                "                    cand = inner",
                f"            if isinstance(cand, mujoco.{mj_cls}):",
                "                return cand",
                "        return None",
                ""]
        return [f"    # {field}: {evidence} — no descriptor method needed", ""]
    if kind == "is_target":
        return [
            "    def is_target_env(self, cls):",
            f"        # crawl: {evidence}",
            '        names = {c.__name__ for c in getattr(cls, "__mro__", ())}',
            f"        return bool(names & {set(value)!r})", ""]
    if kind == "method_env":
        if value == "__direct__":
            expr = "getattr(env, 'current_data', None) or getattr(env, 'mj_data', None) or env.data"
        elif str(value).endswith(".__direct__"):
            prefix = str(value)[:-len(".__direct__")]
            expr = f"env.current_data if hasattr(env, 'current_data') else env.{prefix}.data"
        else:
            head = str(value).split(".", 1)[0]
            expr = f"env.current_data if hasattr(env, 'current_data') and not hasattr(env, {head!r}) else env.{value}"
        return [f"    def {field}(self, env):  # crawl: {evidence}",
                f"        return {expr}", ""]
    if kind == "method_env_n":
        if isinstance(value, dict):   # env.step takes actions: step the raw model instead
            # env.<handle> is absent on compiled raw-scene tasks; _raw_model/_raw_data
            # resolve it when present and the raw scene otherwise.
            return ["    def step_physics(self, env, n_steps):",
                    f"        # crawl: {evidence}",
                    "        import mujoco",
                    "        from robocommons.core.measured_prop import _raw_data, _raw_model",
                    "        mujoco.mj_step(_raw_model(self, env), _raw_data(self, env), nstep=int(n_steps))", ""]
        return ["    def step_physics(self, env, n_steps):",
                f"        # crawl: {evidence}",
                f"        env.{value}(int(n_steps))", ""]
    if kind == "scene_preset":
        if value is None:
            return [f"    # scene_for_preset: {evidence} (TODO(crawl))", ""]
        lines = ["    def scene_for_preset(self, preset=None, *, robot=None, "
                 "seed=0, fixtures=()):",
                 f"        # crawl: {evidence}",
                 "        from robocommons.core.measured_prop import _raw_data, _raw_model",
                 "        from robocommons.core.scene_assembly import (",
                 "            extract_scene_xml, parse_preset_spec,",
                 "            reset_joint_qpos, resolve_fixture_bodies)",
                 f"        _params = {value['scene_params']!r}",
                 "        _kw = parse_preset_spec(preset, _params)"]
        rp = value.get("robot_param")
        if rp:
            rdef = value.get("robot_default_src")
            if str(rdef or "").strip().startswith("["):
                lines.append(
                    f"        _kw[{rp!r}] = (([robot] if isinstance(robot, str) else list(robot)) "
                    f"if robot is not None else {rdef})")
            else:
                lines.append(
                    f"        _kw[{rp!r}] = (robot if robot is not None "
                    f"else {rdef})")
        if value.get("seed_param"):
            lines.append(f"        _kw[{value['seed_param']!r}] = int(seed)")
        for imp in value.get("imports") or []:
            lines.append(f"        {imp}")
        for bl in value["boot"].splitlines():
            lines.append(f"        {bl}")
        lines += [
            "        aliases = resolve_fixture_bodies("
            "env, _raw_model(self, env), fixtures)",
            "        xml = extract_scene_xml(env)",
            "        joint_qpos = reset_joint_qpos(_raw_model(self, env), _raw_data(self, env))",
            "        try:",
            "            env.close()",
            "        except Exception:",
            "            pass",
            "        return {'base_xml': xml, 'aliases': aliases, 'joint_qpos': joint_qpos}", ""]
        return lines
    if kind == "imports":
        body = ",\n".join(f"            {ln!r}" for ln in value)
        return [f"    def {field}(self):  # crawl: {evidence}",
                "        return [", body, "        ]", ""]
    if kind == "preamble":
        return [f"    def {field}(self):  # crawl: {evidence}",
                f"        return {value!r}", ""]
    # default: zero-arg method returning the value
    return [f"    def {field}(self):",
            f"        return {value!r}  # crawl: {evidence}", ""]


def render_descriptor_draft(draft: dict, *, class_name: str = "Descriptor",
                            runtime_python: str = "",
                            robot_base_body: Optional[dict] = None,
                            rig_camera: Optional[str] = None) -> str:
    """Render a draft as the source of a ``robocommons_descriptor.py`` module.

    Resolved fields are written with their crawl evidence as a comment;
    unresolved ones become ``# TODO(crawl):`` stubs for a human to fill, which
    raise NotImplementedError when the member takes arguments. Class
    attributes (``name``, ``uri_scheme``) come first, then methods, then
    ``probe_provenance``, ``runtime_python``, ``rig_camera``, and, when
    ``robot_base_body`` names a body, ``robot_base_body_id``."""
    lines = [
        '"""Auto-drafted FrameworkDescriptor (robocommons descriptor_crawl).',
        "",
        "Crawl-resolved fields are written; unresolved fields carry a",
        "`# TODO(crawl):` hint. Hand-verify, then gate with",
        "robocommons.core.framework.validate_descriptor before use.",
        '"""',
        "",
        f"CRAWL_FORMAT = {CRAWL_FORMAT}  # crawler output version; keep this line",
        "",
        f"class {class_name}:",
    ]
    # Class attrs first. probe_provenance is rendered below, so skip its stub.
    order = sorted(draft, key=lambda f: (_EMIT.get(f) != "attr", f))
    for field in order:
        if field == "probe_provenance":
            continue
        value, evidence = draft[field]
        lines += _emit_field(field, value, evidence)
    if rig_camera and "rig_camera" not in draft:
        lines += [
            "",
            "    def rig_camera(self):",
            f"        return {str(rig_camera)!r}",
        ]
    # probe_provenance is required (the probe cache keys on it); None by default.
    lines += [
        "",
        "    def probe_provenance(self):",
        "        return None  # opt-in: probe robot + obs-camera identity for the cache key",
    ]
    # None selects the current interpreter, keeping descriptors portable; only
    # an explicit metadata.runtime_python is written.
    lines += [
        "",
        "    def runtime_python(self):",
        f"        return {runtime_python or None!r}",
    ]
    # robot_base_body_id: only when the boot census found a robot (>=3 actuated
    # joints); the confirm comment lets a human re-point a wrong pick.
    if robot_base_body and robot_base_body.get("name"):
        _rb_name = str(robot_base_body["name"])
        _rb_n = int(robot_base_body.get("n_actuated") or 0)
        lines += [
            "",
            "    def robot_base_body_id(self, env):",
            f"        # confirm: crawl-discovered robot root ({_rb_n} "
            "actuated joints) — re-point if this is not the robot.",
            "        try:",
            "            import mujoco",
            "            from robocommons.core.measured_prop import _raw_model",
            "            bid = mujoco.mj_name2id(",
            "                _raw_model(self, env), mujoco.mjtObj.mjOBJ_BODY,",
            f"                {_rb_name!r})",
            "            return int(bid) if bid >= 0 else None",
            "        except Exception:",
            "            return None",
        ]
    return "\n".join(lines)
