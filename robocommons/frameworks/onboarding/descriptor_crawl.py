"""Draft a FrameworkDescriptor by inspecting a MuJoCo framework's own classes.

Given import paths for a framework's task base, env and prop classes, the crawl
reads their modules, MROs and source, plus the compiler's op-kind table
(``scene_compiler._OP_PRIMITIVE_METHODS``) and the ``@measured_predicate``
markers (``module_introspector``), and drafts each descriptor member with a
line of evidence. :func:`render_descriptor_draft` turns the draft into source;
the ``framework-onboarding`` skill then checks it by hand and with
``validate_descriptor``.

Task and env are separate arguments because they can be different classes. In
RoboEval a task subclasses ``RoboEvalEnv``, so the task is the env. In
MolmoSpaces a task subclasses ``BaseMujocoTask`` and holds the env as
``self._env``. ``task_class_path`` names the class tasks subclass (used for
``base_class_decl`` and ``is_target_env``); ``env_class_path`` names the class
holding the raw MuJoCo handles, and the task defaults to it.

What the crawl drafts, among others:
  identity: name/uri_scheme, base_class_decl (the task base), is_target_env
    (the union of task and env MRO names in the framework package),
    framework_imports, codegen_preamble, unseen_base_class_import,
    project_namespaces.
  control: physics_handle and step_physics. raw_model/raw_data count as
    satisfied by convention only when the env class exposes ``mj_model``/
    ``current_data`` (or ``model``/``data``) at class level, which is what
    ``measured_prop_for`` falls back to. resolve_body_id is drafted as an
    explicit method when the object-manager class has ``get_object_body_id``
    but the env has no class-level ``object_manager``: the manager is usually
    an instance attribute, and a batched env has ``object_managers`` instead.
  IR vocabulary: placement_verbs, predicate_vocabulary, surface_top_accessor.
Anything the crawl cannot infer is left as a ``# TODO(crawl):`` hint.

Only onboarding imports this (via ``auto_register``); the compiler, adapters
and core do not.
"""
from __future__ import annotations

# Implementation lives in robocommons/frameworks/onboarding/crawl/*; this facade
# re-exports every top-level name so importers can use either path.
from robocommons.core.compiler.scene_compiler import _OP_PRIMITIVE_METHODS  # noqa: F401
from robocommons.frameworks.onboarding.crawl.reflect import (
    _DATA_ATTRS,
    _EMIT,
    _HANDLE_ATTRS,
    _MGR_SINGULAR,
    _MODEL_ATTRS,
    _abstract_method_names,
    _call_name,
    _callable_names,
    _current_index_attr,
    _empty_construction,
    _fetch_method,
    _find_ctor_call,
    _first_attr,
    _has,
    _import_line,
    _import_obj,
    _manager_attr,
    _mro_annotations,
    _protocol_members,
    _reset_respawns,
    _returns_a_value,
    _stub_signature,
    _top,
    _trivial_return,
)
from robocommons.frameworks.onboarding.crawl.recipes import (
    _ROBOT_PARAM_FRAGMENTS,
    _SCENE_PARAM_FRAGMENTS,
    _camera_module,
    _class_member_names_ast,
    _co_bases_from_examples,
    _common_imports_from_examples,
    _default_example_roots,
    _dict_value_config_base,
    _draft_scene_preset,
    _init_assigns_self_env,
    _mro_names_in_pkg,
    discover_construction_recipe,
    discover_eval_dispatch_recipe,
    discover_make_recipe,
    discover_registry_recipe,
)
from robocommons.frameworks.onboarding.crawl.draft import discover_descriptor_draft
from robocommons.frameworks.onboarding.crawl.verify import (
    _RECIPE_ERRORS,
    _boot_from_recipe,
    _exec_validates,
    _exec_validates_registry,
    _tier2_echo_episode,
    _verify_eval_dispatch_echo,
    _verify_native_clone_echo,
    research_control_seam,
    validate_and_cache_construction,
)
from robocommons.frameworks.onboarding.crawl.render import (
    _emit_field,
    _emit_protostub,
    render_descriptor_draft,
)


