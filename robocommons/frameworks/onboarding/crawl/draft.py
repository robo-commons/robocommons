"""Assemble a FrameworkDescriptor draft dictionary from static reflection and runtime seams.

High-level role:
  Combines static MRO/AST inspection (``crawl.reflect``), mined boot and
  dispatch recipes (``crawl.recipes``), and runtime verification probes
  (``crawl.verify``) into ``{member_name: (value, evidence)}`` entries ready for
  ``crawl.render.render_descriptor_draft``.

Low-level layout:
  1. Identity, MRO target check, imports, and prop-package discovery.
  2. Placement verbs, pose setters, predicate vocabulary, and surface accessors.
  3. Physics seam wiring (``physics_handle``, ``step_physics``, ``raw_model``,
     ``raw_data``, ``placement_style``, ``settle``, ``resolve_body_id``) across
     class properties, single/multi-hop handles, and ``env.unwrapped`` direct pairs.
  4. Probe scene, ``asset_mjcf`` (class attrs + ``__init__`` assignments),
     lifecycle entrypoints, ``env_hooks`` opt-out, and boot/preset recipes.
  5. Echo-verified optional capabilities (``clone_native_subtree``,
     ``emit_companions``), filesystem root constants, ``rig_camera``, and
     Protocol fallback stubs.
"""
from __future__ import annotations

from contextlib import suppress
from typing import Optional

from robocommons.core.compiler.scene_compiler import _OP_PRIMITIVE_METHODS
from robocommons.frameworks.onboarding.crawl.reflect import (
    _ASSET_PATH_ATTRS,
    _DATA_ATTRS,
    _HANDLE_ATTRS,
    _MGR_SINGULAR,
    _MODEL_ATTRS,
    _abstract_method_names,
    _callable_names,
    _current_index_attr,
    _fetch_method,
    _first_attr,
    _has,
    _import_line,
    _import_obj,
    _init_assigned_attrs,
    _manager_attr,
    _native_reset_pose_fields,
    _protocol_members,
    _reset_respawns,
    _returns_a_value,
    _stub_signature,
    _top,
    _trivial_return,
)
from robocommons.frameworks.onboarding.crawl.recipes import (
    _camera_module,
    _co_bases_from_examples,
    _common_imports_from_examples,
    _default_example_roots,
    _draft_scene_preset,
    _init_assigns_self_env,
    _mro_names_in_pkg,
    discover_construction_recipe,
    discover_eval_dispatch_recipe,
    discover_make_recipe,
    discover_registry_recipe,
)
from robocommons.frameworks.onboarding.crawl.verify import (
    _verify_eval_dispatch_echo,
    _verify_native_clone_echo,
)

_SUCCESS_CANDIDATES = (
    "judge_success",
    "check_success",
    "_check_success",
    "evaluate_state",
    "is_success",
    "evaluate",
    "compute_reward",
)


def discover_descriptor_draft(
    env_class_path: str,
    prop_class_paths=(),
    *,
    task_class_path: Optional[str] = None,
    surface_class_path: Optional[str] = None,
    object_manager_path: Optional[str] = None,
    framework_name: Optional[str] = None,
    example_roots=None,
    control_seam: Optional[str] = None,
    rig_camera: Optional[str] = None,
) -> dict:
    """Inspect a framework's classes and return ``{member: (value or None, evidence)}``.

    Class paths are ``'pkg.mod:Class'`` or ``'pkg.mod.Class'``.
    ``env_class_path`` is the class holding the raw MuJoCo handles (``mj_model``
    and so on). ``task_class_path`` is the class generated tasks subclass; it
    defaults to the env class, as in RoboEval. Pass it when tasks hold the env
    instead (MolmoSpaces), or ``base_class_decl`` and ``is_target_env`` miss the
    task base. ``surface_class_path`` is the base support class (a table),
    scanned for ``surface_top_accessor``. ``object_manager_path`` is the manager
    class that maps objects to body ids, from which ``resolve_body_id`` is
    drafted. ``framework_name``
    overrides the ``name``/``uri_scheme`` taken from the env's top package (the
    registered id ``'molmospaces'`` rather than the package ``'molmo_spaces'``).
    ``example_roots`` (a list of directories, or ``"auto"``) are scanned for
    boot recipes and reference tasks. ``control_seam`` is a physics-handle path
    found on a booted env (``research_control_seam``).
    Unresolved Protocol members get the evidence ``"protostub"``.
    """
    env_cls = _import_obj(env_class_path)
    task_cls = _import_obj(task_class_path) if task_class_path else env_cls
    prop_clses = [c for c in (_import_obj(p) for p in prop_class_paths) if c]
    surface = _import_obj(surface_class_path) if surface_class_path else None
    obj_mgr = _import_obj(object_manager_path) if object_manager_path else None

    surface_names: set = set()
    for cls in [env_cls, task_cls, *prop_clses]:
        if cls is not None:
            surface_names |= _callable_names(cls)

    draft: dict = {}
    pkg = _top(env_cls) if env_cls is not None else _top(task_cls)

    # name / uri_scheme: the framework's top package, unless overridden.
    name = framework_name or pkg
    draft["name"] = (
        name,
        (f"top package of {env_class_path!r} — OVERRIDE with framework_name= to "
         f"match the framework's registered id (e.g. 'molmospaces' vs "
         f"'molmo_spaces')" if pkg else "no env module → hand-set"))
    draft["uri_scheme"] = (name, "mirrors name")

    # base_class_decl: the class tasks subclass, which need not be the env.
    base_cls = task_cls if task_cls is not None else env_cls
    draft["base_class_decl"] = (
        (base_cls.__name__ if base_cls is not None else None),
        ((f"{task_class_path or env_class_path} — the class tasks subclass "
          f"(add ', <MetricMixin>' if the framework uses one)")
         if base_cls is not None
         else f"could not import {task_class_path or env_class_path!r}"))

    # is_target_env: in-package MRO names of the task base and the env; a
    # framework whose tasks hold the env needs both.
    names = sorted(_mro_names_in_pkg(task_cls, pkg) | _mro_names_in_pkg(env_cls, pkg))
    if names:
        srcs = task_class_path or env_class_path
        if task_class_path and task_class_path != env_class_path:
            srcs = f"{task_class_path} + {env_class_path}"
        draft["is_target_env"] = (names, f"union MRO of {srcs} in package {pkg!r}")
    else:
        draft["is_target_env"] = (None, f"could not import {env_class_path!r}")

    # framework_imports and codegen_preamble, from each class's own __module__.
    seen: set = set()
    imports: list = []
    for c in [task_cls, env_cls, *prop_clses]:
        ln = _import_line(c)
        if ln and ln not in seen:
            seen.add(ln)
            imports.append(ln)
    draft["framework_imports"] = (
        (imports or None),
        f"__module__ of task+env + {len(prop_clses)} prop class(es)")
    # prop_package: parent package of the prop classes. Without it, unseen-asset
    # synthesis will not write into the framework and skips manifest-only MJCF.
    _pkgs = []
    for _prop_cls in prop_clses:
        _mod = getattr(_prop_cls, "__module__", "") or ""
        _prop_pkg = _mod.rsplit(".", 1)[0] if "." in _mod else _mod
        if _prop_pkg and _prop_pkg not in _pkgs:
            _pkgs.append(_prop_pkg)
    draft["prop_package"] = (
        (_pkgs[0] if len(_pkgs) == 1 else None),
        (f"parent package of {len(prop_clses)} prop class __module__"
         if len(_pkgs) == 1 else
         f"ambiguous — {len(_pkgs)} prop packages {_pkgs}" if _pkgs
         else "no prop classes handed to the crawl"))

    draft["codegen_preamble"] = (
        (("from __future__ import annotations\nimport numpy as np\nimport mujoco\n"
          + "\n".join(imports) + "\n") if imports else None),
        "task/env/prop import block (hand-add task-body helper imports)")

    # unseen_base_class_import: the articulated prop class, if one was given.
    articul = next((c for c in prop_clses
                    if "articul" in getattr(c, "__name__", "").lower()), None)
    draft["unseen_base_class_import"] = (
        (_import_line(articul) if articul is not None else None),
        ("prop class matching 'articul'" if articul is not None
         else "no articulation prop class given → hand-set"))

    # placement_verbs: IR op methods found on the task/env/prop classes; a
    # missing op means the framework renamed it and needs an override.
    verbs: dict = {}
    for op, (recv, method) in _OP_PRIMITIVE_METHODS.items():
        if method in surface_names:
            verbs[op] = [recv, method]
    draft["placement_verbs"] = (
        (verbs or None),
        f"{len(verbs)}/{len(_OP_PRIMITIVE_METHODS)} op-kind methods resolved "
        f"on task+env+prop surface")

    # placement_setters: pose-setter names on the prop classes, which arm
    # the literal-pose static gates; none found leaves the gates disarmed.
    setters = tuple(
        n for n in ("set_pose", "set_position", "set_quaternion",
                    "set_orientation")
        if any(callable(getattr(c, n, None)) for c in prop_clses))
    if setters:
        owners = sorted({c.__name__ for c in prop_clses
                         if any(callable(getattr(c, n, None)) for n in setters)})
        draft["placement_setters"] = (
            setters,
            f"pose-setter name scan on prop classes {owners} — arms the "
            f"workspace, literal-Z and containment pre-gates")

    # predicate_vocabulary: @measured_predicate markers, else every is_*
    # method, flagged as unverified for a human to prune.
    from robocommons.frameworks.onboarding.module_introspector import _marked_predicate_names
    preds: set = set()
    for path in [p for p in (task_class_path, env_class_path, *prop_class_paths) if p]:
        with suppress(Exception):
            preds |= _marked_predicate_names(path.replace(":", "."))
    evidence = "@measured_predicate marker scan"
    if not preds:
        preds = {n for n in surface_names if n.startswith("is_")}
        evidence = ("UNVERIFIED heuristic: is_*-named methods (no @measured_predicate "
                    "markers) — prune stubs/lifecycle-flags/multi-arg by hand; if the "
                    "framework has no measured-predicate DSL, return None")
    draft["predicate_vocabulary"] = (sorted(preds) or None, evidence)

    # surface_top_accessor: the base surface's top contact-geom attribute.
    top_attr = None
    if surface is not None:
        cands = [n for n in dir(surface) if n.endswith("_top") or n == "top_surface"]
        top_attr = cands[0] if cands else None
    draft["surface_top_accessor"] = (
        top_attr, f"attr scan on {surface_class_path}" if surface is not None
        else "no surface class given → fail-open 'table_top'")

    # physics_handle and step_physics. A private instance handle (RoboEval's
    # env._mojo.physics) is invisible to the class scan; it arrives from runtime
    # research as ``control_seam``.
    handle = _first_attr(env_cls, _HANDLE_ATTRS) or control_seam
    _seam_label = (
        "env.(model, data)" if control_seam == "__direct__"
        else f"env.{control_seam[:-len('.__direct__')]}.(model, data)"
        if (control_seam or "").endswith(".__direct__")
        else f"env.{control_seam}"
    )
    draft["physics_handle"] = (
        handle,
        (f"env.{handle} (property on {getattr(env_cls, '__name__', '?')})"
         if handle and handle is not control_seam else
         f"RUNTIME-researched on a booted env instance "
         f"(validate_and_cache_construction → research_control_seam): "
         f"{_seam_label}" if handle
         else "no raw handle attr found → hand-set"))
    # Use env.step only when its first parameter is a step count: env.step(n)
    # on an action step would drive the robot. Otherwise loop the handle's step.
    step = None
    if _has(env_cls, "step"):
        import inspect as _isp
        try:
            _params = [n for n, p in
                       _isp.signature(env_cls.step).parameters.items()
                       if n != "self"
                       and p.kind not in (p.VAR_POSITIONAL, p.VAR_KEYWORD)]
        except (TypeError, ValueError):
            _params = ["<unknown>"]
        _first = _params[0] if _params else ""
        if not _params or _first in ("n", "n_steps", "nsteps", "steps",
                                     "num_steps", "count"):
            step = "step"
    if step:
        draft["step_physics"] = (step, "env.step(n) (zero-required-arg physics step)")
    elif handle:
        draft["step_physics"] = (
            {"handle": handle},
            f"env.step takes required args (an ACTION step, not physics) → "
            f"step raw MuJoCo behind {_seam_label if handle is control_seam else f'env.{handle}'}")
    else:
        draft["step_physics"] = (
            None, "env.step is an ACTION step and no physics handle resolved → "
                  "hand-set (e.g. a mj_step loop)")

    # raw_model / raw_data. Class-level attrs, direct instance (model, data),
    # and single-hop _NESTED_HANDLE_NAMES are resolved by measured_prop_for's
    # built-in fallback; multi-hop or unwrapped seams draft explicit methods.
    rm = _first_attr(env_cls, _MODEL_ATTRS)
    rd = _first_attr(env_cls, _DATA_ATTRS)
    from robocommons.core.measured_prop import _NESTED_HANDLE_NAMES as _MEAS_FALLBACK
    _has_seam = bool(control_seam)
    _seam_builtin = (
        _has_seam and (
            control_seam == "__direct__"
            or ("." not in (control_seam or "") and control_seam in _MEAS_FALLBACK)
        )
    )
    if rm:
        draft["raw_model"] = (
            rm,
            f"satisfied by convention: env.{rm} (class-level property, "
            f"measured_prop_for fallback)")
    elif _seam_builtin:
        draft["raw_model"] = (
            None,
            f"no mj_model/model class attr, but the harness resolves it via "
            f"{_seam_label} unwrapped to the native mujoco.MjModel "
            f"(measured_prop_for _raw_model) — no descriptor method needed")
    elif _has_seam:
        draft["raw_model"] = (
            {"seam": control_seam},
            f"explicit accessor unwrapping researched seam {_seam_label} "
            f"to native mujoco.MjModel")
    else:
        draft["raw_model"] = (
            None, "no mj_model/model class attr → add raw_model(env)->MjModel")

    if rd:
        draft["raw_data"] = (
            rd,
            f"satisfied by convention: env.{rd} (class-level property, "
            f"measured_prop_for fallback)")
    elif _seam_builtin:
        draft["raw_data"] = (
            None,
            f"no current_data/data class attr, but the harness resolves it via "
            f"{_seam_label} unwrapped to the native mujoco.MjData "
            f"(measured_prop_for _raw_data) — no descriptor method needed")
    elif _has_seam:
        draft["raw_data"] = (
            {"seam": control_seam},
            f"explicit accessor unwrapping researched seam {_seam_label} "
            f"to native mujoco.MjData")
    else:
        draft["raw_data"] = (
            None, "no current_data/data class attr → add raw_data(env)->MjData")

    # placement_style: raw handles but incomplete framework verbs means the
    # harness owns placement ('measured_raw').
    if ((rm and rd) or _has_seam) and set(verbs) != set(_OP_PRIMITIVE_METHODS):
        _raw_src = (f"env.{rm}/env.{rd}" if rm and rd
                    else f"researched seam {_seam_label}")
        draft["placement_style"] = (
            "measured_raw",
            f"raw handles ({_raw_src}) resolved but only "
            f"{len(verbs)}/{len(_OP_PRIMITIVE_METHODS)} framework placement "
            f"verbs did — the harness owns placement (measured_raw)")

    # settle: with raw handles, delegate to control.settle_raw. Otherwise use
    # the env's own settle method, passing only the kwargs it accepts.
    if rm and rd:
        draft["settle"] = (
            (rm, rd),
            f"generic raw whole-scene settle over env.{rm}/env.{rd} "
            f"(robocommons.core.control.settle_raw) — harness-owned, no framework method")
    else:
        import inspect as _inspect
        meth = next((n for n in ("settle_environment", "settle",
                                 "let_objects_settle", "settle_objects",
                                 "stabilize")
                     if callable(getattr(env_cls, n, None))), None)
        if meth:
            try:
                params = set(_inspect.signature(
                    getattr(env_cls, meth)).parameters)
            except (TypeError, ValueError):
                params = set()
            draft["settle"] = (
                {"method": meth,
                 "kwargs": sorted(params & {"max_steps", "strict"})},
                f"env-native settle METHOD discovered on the env MRO "
                f"(env.{meth}{'' if params else '()'}) — kwargs mapped from its "
                f"own signature, no policy hand-authored")
        elif _has_seam:
            # No settle method, but the researched seam reaches raw
            # model/data: settle_raw through _raw_model/_raw_data.
            draft["settle"] = (
                "_seam",
                f"generic raw whole-scene settle over researched seam "
                f"{_seam_label} (_raw_model/_raw_data -> "
                f"robocommons.core.control.settle_raw) — harness-owned, no framework method")

    # asset_mjcf: check class-level attrs/properties and __init__ self.<attr> assignments.
    _prop_attr_sets = {c: set(dir(c)) | _init_assigned_attrs(c) for c in prop_clses}
    asset_attr = next(
        (a for a in _ASSET_PATH_ATTRS
         if any(a in _prop_attr_sets[c] for c in prop_clses)), None)
    if asset_attr:
        owners = sorted({c.__name__ for c in prop_clses
                         if asset_attr in _prop_attr_sets[c]})
        draft["asset_mjcf"] = (
            asset_attr,
            f"path-ish attr {asset_attr!r} on {owners} (class dir + __init__ AST scan)")
    else:
        draft["asset_mjcf"] = (
            None, "DATA POINTER: return the prop's MJCF (xml str/bytes or path) — e.g. "
                  "prop_class.xml_path or the framework's asset registry")

    # build_probe_env: accepts MJCF paths directly; only demands asset_mjcf when
    # native framework_prop_classes were configured.
    _probe_mode = (
        "resolved" if asset_attr
        else "xml_only" if not (prop_clses or tuple(prop_class_paths or ()))
        else "todo_asset_mjcf"
    )
    draft["build_probe_env"] = (
        _probe_mode,
        "generic raw probe scene via measured_prop.build_raw_probe_scene "
        "(accepts xml str/bytes/Path directly or delegates to asset_mjcf)")

    # lifecycle_template: entrypoint names the compiler emits, when the task base
    # has a non-default success method; None keeps the RoboEval names.
    task_names = _callable_names(task_cls)
    # e.g. robosuite _check_success, metaworld evaluate_state, maniskill evaluate, gym compute_reward
    success_sig = next((s for s in _SUCCESS_CANDIDATES if s in task_names), None)
    if success_sig:
        lc = {"success_entrypoint": success_sig}
        if "reset" in task_names:
            lc["reset_entrypoint"] = "reset"
            # A gym-style reset returning (obs, info) must be returned so the
            # eval loop can unpack it, unless it re-spawns (that drops placement).
            _reset = getattr(task_cls, "reset", None)
            if _returns_a_value(_reset) and not _reset_respawns(_reset):
                lc["reset_returns_super"] = True
        if "step" in task_names:
            lc["step_hook"] = "step"
        draft["lifecycle_template"] = (
            lc, f"non-default lifecycle discovered on the task base "
                f"({success_sig}/reset/step) — the compiler emits THESE "
                f"entrypoint names, not RoboEval's _on_reset/_success")
    else:
        draft["lifecycle_template"] = (
            None, "task uses the default lifecycle names → None = byte-identical "
                  "RoboEval default; override if the task base renames its "
                  "reset/success/step entrypoints")

    # framework_api_block: live signatures of the discovered classes for the
    # author. Lifecycle names narrow the env/task sections; props list everything.
    _lc_names = sorted({v for v in (draft["lifecycle_template"][0] or {}).values()
                        if isinstance(v, str)}) or None
    _api_cands = [(env_class_path, env_cls,
                   "framework env — call as env.<method>()", _lc_names)]
    if task_class_path and task_class_path != env_class_path:
        _api_cands.append((task_class_path, task_cls,
                           "task base — override these", _lc_names))
    _api_cands += [(p, _import_obj(p),
                    "prop primitives — call as prop.<method>()", None)
                   for p in prop_class_paths]
    _api = [{"title": f"{c.__name__} ({what}):",
             "cls_path": path.replace(":", "."), "include": inc}
            for path, c, what, inc in _api_cands if c is not None]
    if _api:
        draft["framework_api_block"] = (
            _api,
            f"live signatures of {', '.join(s['cls_path'] for s in _api)} "
            f"(include = discovered lifecycle names "
            f"{_lc_names or 'ALL public defs'})")

    # required_task_methods: abstract methods (beyond the emitted lifecycle ones)
    # the subclass must stub to be instantiable; bodies follow return annotations.
    _covered = {success_sig, "reset", "step"}
    _stubs = []
    for _an in _abstract_method_names(task_cls):
        if _an in _covered:
            continue
        _fn = getattr(task_cls, _an, None)
        if _fn is None:
            continue
        _stubs.append(f"def {_an}{_stub_signature(_fn)}:\n    {_trivial_return(_fn)}")
    if _stubs:
        draft["required_task_methods"] = (
            _stubs, f"task base {getattr(task_cls, '__name__', '?')} declares "
                    f"@abstractmethods beyond the lifecycle entrypoint(s); trivial "
                    f"stubs (return inferred from annotations) make task_cls(env,cfg) "
                    f"instantiable")
    else:
        draft["required_task_methods"] = (
            None, "task base has no @abstractmethods beyond the lifecycle "
                  "entrypoints → nothing to stub (byte-identical RoboEval default)")

    if _has(obj_mgr, "get_object_body_id"):
        if _has(env_cls, _MGR_SINGULAR):
            # A class-level singular manager: convention holds.
            draft["resolve_body_id"] = (
                "get_object_body_id",
                f"convention: env.{_MGR_SINGULAR}.get_object_body_id "
                f"({object_manager_path})")
        else:
            # The manager is an instance attr (possibly plural, batched); draft
            # an explicit method using the accessor found in the env's source.
            _mgr = _manager_attr(env_cls)
            if _mgr and _mgr.endswith("s"):
                _cur = _current_index_attr(env_cls)
                _acc = f"env.{_mgr}[env.{_cur}]" if _cur else f"env.{_mgr}[0]"
            elif _mgr:
                _acc = f"env.{_mgr}"
            else:
                _acc = None
            draft["resolve_body_id"] = (
                {"method": "get_object_body_id", "accessor": _acc},
                f"explicit: {object_manager_path} has get_object_body_id, but the "
                f"env exposes no class-level '{_MGR_SINGULAR}' (measured_prop_for's "
                f"fallback) — a batched env uses 'object_managers' PLURAL; accessor "
                f"discovered from the env source: {_acc or 'NOT FOUND (verify)'}")
    else:
        if _has_seam or (rm and rd):
            _id_src = f"env.{rm}" if rm else f"researched seam {_seam_label}"
            draft["resolve_body_id"] = (
                None,
                f"no object-manager get_object_body_id, but the harness resolves it via "
                f"mujoco.mj_name2id on the raw model behind {_id_src} "
                f"(measured_prop_for _body_id last-resort) — no descriptor method needed")
        else:
            draft["resolve_body_id"] = (
                None, "no object-manager get_object_body_id → add resolve_body_id(env,obj)->int")

    # env_hooks: preset fetch, reset-super and handle come from the framework
    # source; metric_* hooks are opted out for non-RoboEval frameworks so
    # compiled tasks never inherit RoboEval's self._mojo / self._metric_init glue.
    mgr_attr = _manager_attr(env_cls)
    fetch = _fetch_method(obj_mgr)
    env_ref = "self.env" if _has(task_cls, "env") else "self._env"
    _is_roboeval = (name == "roboeval" or pkg == "roboeval")
    if mgr_attr and fetch:
        # Batched managers are indexed by the env's active batch.
        # Batch 0 when the env exposes no current-index accessor.
        if not mgr_attr.endswith("s"):
            idx = ""
        else:
            cur = _current_index_attr(env_cls)
            idx = f"[{env_ref}.{cur}]" if cur else "[0]"
        hooks = {
            "metric_init": "", "metric_step": "", "metric_stage": "",
            "metric_finalize": "",
            "reset_super": "super().reset()" if _has(task_cls, "reset") else "",
            "preset_get": f"{env_ref}.{mgr_attr}{idx}.{fetch}([{{cls}}])[{{index}}]",
            "mojo_handle": env_ref,
        }
        draft["env_hooks"] = (
            hooks,
            f"preset_get DISCOVERED from {env_ref}.{mgr_attr}{idx}.{fetch} "
            f"(env annotation '{mgr_attr}' + {object_manager_path}.{fetch}); "
            f"metric_* opted out — VERIFY if the framework has a staged-metric ABI")
    elif not _is_roboeval or success_sig:
        mojo = ("self._env" if _init_assigns_self_env(task_cls)
                else "self.env" if _has(task_cls, "env") else "")
        reset_sup = (
            "super().reset()"
            if (task_cls is None or _has(task_cls, "reset")) else ""
        )
        draft["env_hooks"] = (
            {"metric_init": "", "metric_step": "", "metric_stage": "",
             "metric_finalize": "",
             "reset_super": reset_sup,
             "preset_get": "None",
             "mojo_handle": mojo},
            f"OPT-OUT: non-RoboEval framework ({name or pkg or 'crawled'}"
            + (f", lifecycle={success_sig}" if success_sig else "")
            + ") + no object-manager accessor discovered → metric/preset ABI "
            "opted out so the emitted class never inherits RoboEval's glue")
    else:
        draft["env_hooks"] = (
            None,
            "RoboEval default: env_hooks=None inherits RoboEval's metric/preset glue")

    pose_fields = _native_reset_pose_fields(task_cls)
    if pose_fields:
        from robocommons.core.compiler.compiler_tables import _ENV_HOOKS_DEFAULT
        hooks = dict(draft["env_hooks"][0] or _ENV_HOOKS_DEFAULT)
        hooks["robot_pose_init"] = (
            "import numpy as np\n"
            f"self.{pose_fields[0]} = np.array({{position!r}}, dtype=float)\n"
            f"self.{pose_fields[1]} = np.array({{quaternion!r}}, dtype=float)")
        draft["env_hooks"] = (hooks, draft["env_hooks"][1] +
            f"; fixed pose fields {pose_fields!r} read from native reset set_pose")

    # project_namespaces: the framework's own top-level import namespace.
    draft["project_namespaces"] = (
        ((pkg, "robocommons") if pkg else None),
        f"top package of {env_class_path!r}" if pkg else "no env module")

    # instantiate_env: lifted from the framework's own examples when possible,
    # else a config-registry or gym-style make boot. Left unresolved, it gets a
    # stub that raises NotImplementedError.
    if example_roots == "auto":     # derive roots from the package
        example_roots = _default_example_roots(env_class_path)
    if example_roots:
        recipe = discover_construction_recipe(
            env_class_path, example_roots, task_class_path=task_class_path)
        if recipe:
            if pose_fields:
                recipe["robot_pose_fields"] = pose_fields
            draft["instantiate_env"] = (
                recipe,
                f"boot recipe AUTO-DERIVED from a {recipe['target']}(...) "
                f"instantiation in the framework's examples (line {recipe['line']}) "
                f"— reuses construction_recipe._collect_imports; no framework "
                f"knowledge hand-authored")
            sp = _draft_scene_preset(recipe)
            if sp:
                draft["scene_preset"] = sp
        else:
            # No liftable constructor: try a config-registry boot
            # (MolmoSpaces @register_config).
            reg = discover_registry_recipe(example_roots)
            if reg:
                draft["build_from_config"] = (
                    reg,
                    f"config-registry paradigm AUTO-DISCOVERED: "
                    f"@{reg['registry_decorator']}({reg['config_name']!r}) at "
                    f"{reg['module_file'].rsplit('/', 1)[-1]}:{reg['line']} — no "
                    f"standalone ctor (the sampler owns construction); boot via the registry")
            else:
                # Then a gym-style entrypoint registry.
                mk = discover_make_recipe(example_roots)
                if mk:
                    draft["instantiate_env"] = (
                        mk,
                        f"gym-style ENTRYPOINT registry discovered in the "
                        f"framework's examples "
                        f"({mk['module_file'].rsplit('/', 1)[-1]}:{mk['line']}) "
                        f"— boot via {mk['target']}(env_id); per-task override "
                        f"via ROBOCOMMONS_ENV_ID")
                    sp = _draft_scene_preset(mk)
                    if sp:
                        draft["scene_preset"] = sp

        # Example tasks show extra bases (e.g. a metric mixin) a base scan
        # misses; without the mixin the emitted class fails at first reset.
        base_name = draft.get("base_class_decl", (None,))[0]
        if base_name:
            co, co_mods = _co_bases_from_examples(example_roots, base_name)
            if co:
                draft["base_class_decl"] = (
                    ", ".join([base_name] + co),
                    f"full class-decl LEARNED from the framework's own reference "
                    f"tasks (co-bases {co}) — the metric/mixin provider a base "
                    f"scan can't see")
                fi, fi_ev = draft.get("framework_imports", (None, ""))
                extra = [f"from {co_mods[n]} import {n}" for n in co
                         if n in co_mods]
                if fi is not None and extra:
                    draft["framework_imports"] = (
                        list(fi) + [ln for ln in extra if ln not in fi],
                        f"{fi_ev} + co-base imports from reference tasks")

            # Append helper imports shared by >=60% of those example tasks.
            common, n_ex = _common_imports_from_examples(example_roots, base_name)
            pre = draft.get("codegen_preamble", (None, ""))[0]
            if pre is not None and common:
                have = set(pre.splitlines())
                new_lines = [ln for ln in common if ln not in have]
                if new_lines:
                    draft["codegen_preamble"] = (
                        pre + "\n".join(new_lines) + "\n",
                        f"task/env/prop import block + {len(new_lines)} helper "
                        f"import(s) shared by >=60% of {n_ex} reference tasks "
                        f"subclassing {base_name}")

    # clone_native_subtree: optional capability — emit ONLY when echo-verified;
    # omit on fixture-only scenes or errors so onboarding_gaps never flags a stub.
    if draft.get("scene_preset", (None,))[0] is not None:
        _boot_recipe = draft.get("instantiate_env", (None,))[0]
        _boot_recipe = (_boot_recipe if isinstance(_boot_recipe, dict)
                        and _boot_recipe.get("body") else None)
        _cd: dict = {}
        if _verify_native_clone_echo(
                _boot_recipe, env_cls, env_class_path=env_class_path,
                detail=_cd) == "ok":
            draft["clone_native_subtree"] = (
                True,
                f"NATIVE-BODY CLONE echo-verified: cloned free body "
                f"{_cd.get('body', '?')!r} -> {_cd.get('clone', '?')!r} in a "
                f"throwaway probe boot of the framework scene — both bodies "
                f"resolved on recompile (extract_body_mjcf + "
                f"compose_scene_mjcf; robot subtrees skipped by "
                f"actuator-reference, re-point the pick if it chose wrong)")

    # Eval-dispatch companion: optional capability — emit ONLY when echo-verified.
    ed = discover_eval_dispatch_recipe(task_class_path, env_class_path)
    if ed:
        _boot = draft.get("build_from_config", (None,))[0]
        if _boot:
            ed["boot"] = _boot
        _lc = draft.get("lifecycle_template", (None,))[0] or {}
        if _lc.get("success_entrypoint"):
            ed["success_entrypoint"] = _lc["success_entrypoint"]
        if _verify_eval_dispatch_echo(ed) == "ok":
            draft["emit_companions"] = (
                ed,
                f"eval-dispatch gate AUTO-DISCOVERED + ECHO-VERIFIED: "
                f"module-level mapping {ed['mapping_name']} (Config-valued, "
                f"subscripted by task identity) in {ed['gate_module']}:"
                f"{ed['line']} — emits the config-class registration companion "
                f"so the framework's own eval loop can dispatch the authored "
                f"task")

    # Emitted modules name the framework's preset/asset Path/str constants, so
    # import uppercase constants that exist on disk; also fills asset_root/preset_root.
    _pkg = _top(env_cls)
    if _pkg:
        import importlib as _il
        from pathlib import Path as _P
        _ROOT_LOWER_NAMES = {
            "assets_root", "asset_root", "assets_path", "asset_path",
            "presets_root", "preset_root", "presets_path", "preset_path",
        }
        for _modname in ("const", "constants", "settings", "macros", "models"):
            try:
                _mod = _il.import_module(f"{_pkg}.{_modname}")
            except Exception:
                continue
            for _att in sorted(dir(_mod)):
                if _att.startswith("_"):
                    continue
                if not (_att.isupper() or _att.lower() in _ROOT_LOWER_NAMES):
                    continue
                _val = getattr(_mod, _att, None)
                if isinstance(_val, _P):
                    if not _val.exists():
                        continue
                    _resolved_path = str(_val)
                elif isinstance(_val, str):
                    if not _val.strip() or not _P(_val).is_dir():
                        continue
                    _resolved_path = str(_P(_val).resolve())
                else:
                    continue
                _att_up = _att.upper()
                _field = ("preset_root" if "PRESET" in _att_up
                          else "asset_root" if "ASSET" in _att_up else None)
                if _field is None:
                    continue
                if draft.get(_field, (None,))[0] is None:
                    draft[_field] = (
                        _resolved_path,
                        f"const scan: {_pkg}.{_modname}.{_att} (exists on disk)")
                if _att.isupper():
                    _line = f"from {_pkg}.{_modname} import {_att}"
                    fi, fi_ev = draft.get("framework_imports", (None, ""))
                    if fi is not None and _line not in fi:
                        draft["framework_imports"] = (
                            list(fi) + [_line], f"{fi_ev} + const import ({_att})")

    # rig_camera: optional third-person/agent camera discovered at runtime boot.
    if rig_camera:
        draft["rig_camera"] = (
            str(rig_camera),
            f"RUNTIME-discovered third-person/agent camera on booted model: {rig_camera!r}")

    # camera_geometry: a 'camera' submodule; without one the stub returns None.
    cam = _camera_module(pkg)
    if cam:
        draft["camera_geometry"] = (
            cam, f"submodule {cam!r} (name contains 'camera') — return the "
                 f"imported module, fail-open None (production contract)")

    # sandbox_pythonpath: puts the framework on the sandbox PYTHONPATH and
    # source map; resolved at call time.
    if pkg:
        draft["sandbox_pythonpath"] = (
            pkg, f"import anchor of top package {pkg!r} (find_spec at call time)")

    # Stub every unresolved Protocol member so the descriptor validates.
    for m in _protocol_members():
        if m not in draft:
            draft[m] = (None, "protostub")

    return draft
