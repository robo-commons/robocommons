"""Build a TaskSpec from a TaskPlan and compile it to task code without an LLM.

:func:`compile_plan_to_code` is the entry point. It runs
:func:`route_expressibility`, drops unused assets, assembles the IR with
:func:`build_spec` and compiles it with ``scene_compiler.emit_class``. It
returns ``None`` when the plan cannot be compiled, and the caller falls back
to the authoring model. The verdict goes into
``plan.metadata["ir_expressibility"]``.

:func:`build_spec` fills in the IR:

  * ``sources``: one :class:`SourceSpec` per asset, with the construction
    recipe read from the asset registry (:func:`build_sources`).
  * ``layout``: from ``derive_layout`` (:mod:`layout_solver`) unless the caller
    passes one.
  * ``stages``: left empty, so there is one per goal predicate.
  * ``preset`` and ``robot``: from the manifest, else ``plan.metadata``.

It then runs ``TaskSpec.validate``, so a malformed IR fails before any
simulation with a field-specific remedy.
"""
from __future__ import annotations

from contextlib import suppress
from typing import Any, List, Optional

from robocommons.core.compiler.task_spec import LayoutOp, SourceSpec, TaskSpec
from robocommons.core.compiler.task_plan import TaskPlan, canon_ref


# Re-exported from ir_layout for existing import paths.
from robocommons.core.compiler.layout_solver import (  # noqa: E402,F401
    SpecBuildError,
    _content_for_asset,
    _lower_oriented,
    _lower_reads,
    _lower_rotated,
    _order_support_first,
    _partition_props_role,
    _role_for_ref,
    _surface_role,
    derive_layout,
)

def _registry_info(cls_name: str):
    """The registry AssetInfo for a class, or None (best-effort)."""
    try:
        from robocommons.assets import get_registry
        return get_registry().get_all_assets().get(cls_name)
    except Exception:
        return None


import functools


@functools.lru_cache(maxsize=256)
def _cached_recipe_ok(import_path: str, class_name: str) -> tuple:
    """(recipe_dict, is_factory_constructed) for a class.

    Raises on failure so the cache never keeps a transient miss (e.g. an
    ImportError before the framework is on sys.path)."""
    import importlib
    _mod = importlib.import_module(import_path)
    _cls = getattr(_mod, class_name, None)
    if _cls is None:
        raise LookupError(f"{class_name} not in {import_path}")
    from robocommons.assets.construction_recipe import extract_construction_recipe
    _r = extract_construction_recipe(_cls)
    return (_r.to_dict(), bool(_r.is_factory_constructed))


def _cached_recipe(import_path: str, class_name: str) -> tuple:
    """``_cached_recipe_ok``, or ({}, False) uncached on failure; callers copy the dict before mutating."""
    try:
        return _cached_recipe_ok(import_path, class_name)
    except Exception:
        return ({}, False)


class _RegistryProfile:
    """The attributes ``SourceSpec.from_profile`` reads, from a registry AssetInfo.

    Also carries the construction recipe derived from the class source, so
    factory-built assets (e.g. SemanticCube) can be constructed."""

    def __init__(self, info: Any) -> None:
        self.class_name = getattr(info, "class_name", "")
        self.import_path = getattr(info, "import_path", "")
        api = getattr(info, "api", None)
        self.instantiation_pattern = getattr(api, "instantiation_pattern", "") if api else ""
        self.is_factory_coupled = bool(
            getattr(api, "is_factory_coupled", False) if api else False
        )
        # Memoized: build_sources runs several times per compile.
        _recipe, _factory = _cached_recipe(self.import_path, self.class_name)
        self.construction_recipe = dict(_recipe)
        self.is_factory_coupled = self.is_factory_coupled or _factory


def _native_scene_preset(plan: TaskPlan) -> bool:
    """True when the plan boots the active framework's own preset scene.

    That is, ``plan.metadata['preset']`` is set and the framework has a callable
    ``scene_for_preset``. An unregistered prop is then a scene fixture bound by name."""
    preset = ((getattr(plan, "metadata", None) or {}).get("preset")) or ""
    if not str(preset).strip():
        return False
    try:
        from robocommons.core.framework import active_framework
        return callable(getattr(active_framework(), "scene_for_preset", None))
    except Exception:
        return False


def build_sources(plan: TaskPlan, *, preset: Optional[str] = None) -> List[SourceSpec]:
    """One SourceSpec per plan asset, with the construction recipe read from
    the registry.

    Plans often reuse a role across assets (``role='prop'`` for both a
    ColoredCube collection and a lone SemanticCube), but layout ops look up
    sources by role, so roles must be unique. The second and later uses of a
    role get a suffix (``prop`` -> ``prop_2``). ``handle_name``, the emitted
    ``self.<attr>``, is unchanged.

    Assets in the selected native preset become ``preset`` sources; an
    unregistered asset is built from its ``xml_path``, bound by name as a
    surface or scene fixture, or built from the framework's own class.
    Raises ``SpecBuildError`` when none of these applies."""
    sources: List[SourceSpec] = []
    role_uses: dict = {}
    native_uses: dict = {}  # scene_native cls -> instances already bound
    from robocommons.assets.resolve import preset_asset_types, resolve_prop_class
    from robocommons.core.compiler.compiler_render import _hook
    preset_types = preset_asset_types(preset if preset is not None else
                                     str((plan.metadata or {}).get("preset") or ""))
    for a in plan.assets:
        info = _registry_info(a.cls)
        n = role_uses.get(a.role, 0)
        role = a.role if n == 0 else f"{a.role}_{n + 1}"
        role_uses[a.role] = n + 1
        preset_index = (getattr(a, "properties", None) or {}).get("preset_index", 0)
        if not isinstance(preset_index, int) or isinstance(preset_index, bool) or preset_index < 0:
            raise SpecBuildError(f"asset {a.handle_name!r} preset_index must be a non-negative integer")
        native_types = [cls for cls in preset_types if cls.__name__ == a.cls]
        if native_types:
            if preset_index >= len(native_types):
                raise SpecBuildError(
                    f"asset {a.cls!r} preset_index={preset_index} exceeds the selected "
                    f"native preset inventory ({len(native_types)} instances)")
            native_class = native_types[preset_index]
            sources.append(SourceSpec(
                role=role, handle_name=a.handle_name, cls=native_class.__name__,
                import_path=native_class.__module__, count=a.count, kind="preset",
                preset_index=preset_index,
                instantiation_pattern=_hook("preset_get", cls=a.cls, index=preset_index)))
            continue
        from robocommons.core.framework import active_framework
        xml_path = str(
            getattr(a, "xml_path", None)
            or (getattr(a, "properties", None) or {}).get("xml_path")
            or "")
        if xml_path and (
            info is None
            or _native_scene_preset(plan)
            or getattr(active_framework(), "placement_style", lambda: None)() == "measured_raw"
        ):
            sources.append(SourceSpec(
                role=role, handle_name=a.handle_name, cls=a.cls,
                import_path="", instantiation_pattern="", count=a.count,
                kind="construct", xml_path=xml_path,
                rest_quat=tuple((a.properties or {}).get("rest_quat") or ()),
                content=_content_for_asset(a)))
            continue
        if info is None:
            # An unregistered surface or scene-native prop can still be bound by name.
            if str(a.role or "").lower() in ("surface", "support_surface"):
                sources.append(SourceSpec(
                    role=role, handle_name=a.handle_name, cls=a.cls,
                    import_path="", instantiation_pattern="", count=1,
                    kind="preset"))
                continue
            if _native_scene_preset(plan):
                # The framework's scene has this prop: bind it by name. Later
                # same-class sources become clone aliases (<base>_<k>), numbered
                # by instance count to match compiler_tables._raw_names.
                base = str(a.cls).lower()
                k = native_uses.get(base, 0)
                native_uses[base] = k + int(a.count or 1)
                sources.append(SourceSpec(
                    role=role, handle_name=a.handle_name,
                    cls=base if k == 0 else f"{base}_{k}", import_path="",
                    instantiation_pattern="", count=int(a.count or 1),
                    kind="scene_native",
                    clone_of="" if k == 0 else base,
                    body=str((getattr(a, "properties", None) or {})
                             .get("body") or "")))
                continue
            # Fall back to the framework's own prop class if it can be built
            # from the env handle alone.
            native_class, module = resolve_prop_class(a.cls)
            if isinstance(native_class, type):
                import inspect
                from types import SimpleNamespace
                try:
                    inspect.signature(native_class).bind(object())
                except (TypeError, ValueError) as exc:
                    raise SpecBuildError(
                        f"native asset {a.cls!r} needs explicit construction inputs: {exc}") from exc
                info = SimpleNamespace(class_name=a.cls, import_path=module,
                    api=SimpleNamespace(instantiation_pattern=f"{a.cls}({_hook('mojo_handle')})"))
        if info is None:
            raise SpecBuildError(
                f"asset class {a.cls!r} (role {a.role!r}) is not registered — its "
                f"construction recipe cannot be read from the registry. Register the "
                f"asset (or wrap an unseen asset) before building the IR."
            )
        sources.append(
            SourceSpec.from_profile(role, a.handle_name, _RegistryProfile(info),
                                    count=a.count, preset_index=preset_index,
                                    content=_content_for_asset(a))
        )
    return sources


def build_raw_sources(asset_entries) -> List[SourceSpec]:
    """SourceSpecs for a framework with no asset registry (the
    ``measured_raw`` placement style).

    Each source binds by MJCF body name: ``SourceSpec.cls`` is the body name,
    which ``measured_prop_for`` resolves at reset; there is no import path,
    constructor pattern or registry read. Entries are manifest ``AssetSpec``
    objects or dicts with ``cls`` or ``class``, and optional ``role``
    (``surface`` or ``support_surface`` makes a ``'preset'`` source the
    scene already provides), ``count``, ``xml_path`` and ``rest_quat``.
    ``TaskSpec.validate`` skips the registry checks for these sources; pass
    ``validate=False`` to :func:`build_spec` only when the plan's handles
    differ from the body names on purpose."""
    def _get(e, key, default=None):
        if isinstance(e, dict):
            return e.get(key, default)
        return getattr(e, key, default)

    sources: List[SourceSpec] = []
    role_uses: dict = {}
    for e in asset_entries:
        cls = str(_get(e, "cls", None) or _get(e, "class", None) or "")
        if not cls:
            raise SpecBuildError(
                "raw source entry without a class/body name — a measured_raw "
                "source binds by MJCF body name, so 'class' is required")
        role = cls.lower()
        n = role_uses.get(role, 0)
        role_uses[role] = n + 1
        if n:
            role = f"{role}_{n + 1}"
        surface = str(_get(e, "role", "") or "").lower() in (
            "surface", "support_surface")
        xml_path = str(
            _get(e, "xml_path", None)
            or (_get(e, "properties", None) or {}).get("xml_path", "")
            or "")  # intake dataclass parks xml_path in .properties
        sources.append(SourceSpec(
            role=role, handle_name=role, cls=cls, import_path="",
            instantiation_pattern="", count=int(_get(e, "count", 1) or 1),
            kind="preset" if surface else "construct", xml_path=xml_path,
            rest_quat=tuple(_get(e, "rest_quat", None) or
                            (_get(e, "properties", None) or {}).get("rest_quat") or ())))
    return sources

def build_spec(
    plan: TaskPlan, manifest: Any = None, *, seed: int = 0,
    layout: Optional[List[LayoutOp]] = None, preset: Optional[str] = None,
    robot: Optional[str] = None, validate: bool = True,
) -> TaskSpec:
    """Assemble a TaskSpec from a plan, the manifest and the asset registry.

    ``layout`` replaces the layout ``derive_layout`` would produce; it is
    sorted so supports come first. ``preset`` and ``robot`` override the
    manifest's, which fall back to ``plan.metadata``. With ``validate`` the
    result has passed ``TaskSpec.validate``.
    """
    if preset is None:
        preset = (
            getattr(manifest, "preset", None)
            or (plan.metadata or {}).get("preset")
            or ""
        )
    sources = build_sources(plan, preset=preset)
    if layout is None:
        layout = derive_layout(plan, sources, seed=seed)
    if robot is None:
        robot = (
            getattr(manifest, "robot", None)
            or (plan.metadata or {}).get("robot")
            or ""
        )
    # Authored layouts can arrive out of support order (apple, plate, tray), so
    # sort every layout support-first; derived layouts are already in order.
    ir = TaskSpec(plan=plan, sources=sources,
                layout=_order_support_first(list(layout)), stages=[],
                preset=preset or "", seed=seed, robot=str(robot or ""))
    if validate:
        ir.validate()  # spawn-free oracle — a malformed assembly fails here
    return ir


# Random packing of mixed rects tops out well below this, so the gate fires only
# on clear infeasibility; tight but packable layouts are left to the sampler.
_CAPACITY_PACKING_FACTOR = 0.8


def _packing_factor(largest_ratio: float) -> float:
    """Usable fraction of a surface's area given the largest item's area share.

    Falls from 0.8 (many small items) to 0.5 as ``largest_ratio`` nears 1,
    since one dominating rect fragments the free space."""
    r = max(0.0, min(1.0, float(largest_ratio)))
    return max(0.5, _CAPACITY_PACKING_FACTOR - 0.3 * (r ** 0.5))


def _bench_capacity_gate(ir: TaskSpec) -> None:
    """Raise SpecBuildError when measured footprints headed for one surface exceed its capacity.

    Runs at build time, before any simulation; unmeasured props do not count."""
    try:
        from robocommons.assets.research.measured_affordances import measure_asset_affordances
    except Exception:
        return
    src_by_role = {s.role: s for s in ir.sources}

    def _half_xy(cls: str):
        rec = measure_asset_affordances(cls) or {}
        h = rec.get("aabb_half_extents_xy")
        if rec.get("measured") and h and len(h) == 2:
            return float(h[0]), float(h[1])
        return None

    demand: dict = {}  # target_role -> [summed_area, first_op_index]
    for i, op in enumerate(ir.layout):
        if op.op not in ("on", "scatter", "line", "grid", "cluster_by",
                         "orient"):
            continue
        if not op.target_role:
            continue
        src = src_by_role.get(op.prop_role)
        if src is None or getattr(src, "kind", "") == "preset":
            continue
        h = _half_xy(src.cls)
        if h is None:
            continue
        n = 1 if op.prop_index is not None else max(1, int(src.count))
        item_area = (2.0 * h[0]) * (2.0 * h[1])
        entry = demand.setdefault(op.target_role, [0.0, i, 0.0])
        entry[0] += n * item_area
        entry[2] = max(entry[2], item_area)

    for role, (need, first_i, largest) in demand.items():
        tsrc = src_by_role.get(role)
        if tsrc is None:
            continue
        th = _half_xy(tsrc.cls)
        if th is None:
            continue
        area = (2.0 * th[0]) * (2.0 * th[1])
        factor = _packing_factor(largest / area if area > 0 else 0.0)
        cap = area * factor
        if need > cap:
            raise SpecBuildError(
                f"layout[{first_i}].target_role: summed measured footprints "
                f"headed for {role!r} ({need:.3f} m^2) exceed its measured "
                f"capacity ({cap:.3f} m^2 = area x per-surface packing "
                f"factor {factor:.2f}). Reduce counts, use smaller props, "
                f"or target a larger surface."
            )


# Relation kinds -> (prop param, target param): the relation the goal layout must construct.
_RELATION_PARAMS = {
    "on_surface": ("props", "surface"),
    "stacked_on": ("top", "bottom"),
    "beside": ("prop", "reference"),
    "inside": ("prop", "container"),
}


def _relation_coverage_gate(ir: TaskSpec) -> None:
    """Require a goal-stage LayoutOp for each relation predicate's own (prop, target) pair.

    TaskSpec.validate only checks that some goal op exists, so a skipped op would
    compile a judge for a relation the layout never builds. rendered_code is no
    exemption: these kinds render from the template, which ignores it. Raises
    SpecBuildError ('relation_uncovered')."""
    pairs = {(o.prop_role, o.target_role) for o in ir.layout
             if o.stage == "goal" and o.prop_role and o.target_role}
    for p in ir.plan.predicates:
        kind = (getattr(p, "kind", "") or "").strip()
        spec = _RELATION_PARAMS.get(kind)
        if spec is None:
            continue
        params = p.params or {}
        raw_props = params.get(spec[0], "")
        prop_refs = (list(raw_props)
                     if isinstance(raw_props, (list, tuple)) else [raw_props])
        target_ref = params.get(spec[1], "")
        target_role = _role_for_ref(target_ref, ir.sources)
        if not target_role:
            raise SpecBuildError(
                f"relation_uncovered: predicate {p.name!r} ({kind}) reference "
                f"{target_ref!r} resolves to no source role — the judge would "
                f"check a relation the layout cannot construct")
        for ref in prop_refs:
            role = _role_for_ref(ref, ir.sources)
            if not role:
                raise SpecBuildError(
                    f"relation_uncovered: predicate {p.name!r} ({kind}) "
                    f"reference {ref!r} resolves to no source role")
            if role != target_role and (role, target_role) not in pairs:
                raise SpecBuildError(
                    f"relation_uncovered: predicate {p.name!r} ({kind}) checks "
                    f"{role!r}->{target_role!r} but NO goal-stage LayoutOp "
                    f"constructs that relation — the judge would check a "
                    f"relation the layout never builds")


def _mark_expressibility(plan: Any, expressible: bool,
                         reason: Optional[str]) -> None:
    """Record the expressibility verdict in ``plan.metadata['ir_expressibility']``.

    The metadata dict is shared by identity through ``dataclasses.replace`` and
    into the bundle, so the orchestrator sees it. Errors are ignored."""
    with suppress(Exception):
        meta = getattr(plan, "metadata", None)
        if isinstance(meta, dict):
            meta["ir_expressibility"] = {
                "expressible": bool(expressible), "reason": reason}


def _stamp_reads_contract(plan: Any) -> None:
    """Discover the target asset's label idioms and content for reads goals."""
    if not any((p.kind or "").strip() == "reads" for p in plan.predicates):
        return
    with suppress(Exception):
        from robocommons.assets.capability import idiom_roles
        from robocommons.assets.resolve import resolve_prop_class
        assets = list(getattr(plan, "assets", None) or [])
        sources = build_sources(plan)
        for pred in getattr(plan, "predicates", None) or []:
            if (getattr(pred, "kind", "") or "").strip() != "reads":
                continue
            params = pred.params or {}
            role = _role_for_ref(params.get("props", ""), sources)
            source = next((s for s in sources if s.role == role), None)
            target = next((a for a in assets if a.role == role or (
                source is not None and a.handle_name == source.handle_name)), None)
            if target is None:
                continue
            cls, _ = resolve_prop_class(target.cls)
            roles = idiom_roles(cls) if cls is not None else {}
            if "identity_check" in roles and "orientation" in roles:
                params.setdefault("verify", roles["identity_check"])
                params.setdefault("orient", roles["orientation"])
                if "identity" in roles:
                    params.setdefault("identity", roles["identity"])
            if not params.get("labels"):
                content = _content_for_asset(target)
                if content:
                    params["labels"] = [str(x) for x in content]


def _stamp_reads_face_dir(plan: Any) -> None:
    """Bind reads seating and checking to one declared observation direction."""
    with suppress(Exception):
        meta = getattr(plan, "metadata", None) or {}
        direction = meta.get("view_dir") or (meta.get("view") or {}).get(
            "primary_face_dir")
        if not direction:
            return
        vals = [float(x) for x in direction]
        axis = max(range(3), key=lambda i: abs(vals[i]))
        face = [0.0, 0.0, 0.0]
        face[axis] = 1.0 if vals[axis] >= 0 else -1.0
        for pred in getattr(plan, "predicates", None) or []:
            if (getattr(pred, "kind", "") or "").strip() == "reads":
                pred.params.setdefault("face_dir", face)


def route_expressibility(plan: TaskPlan) -> Optional[str]:
    """Decide, without compiling, whether the IR compiler can handle ``plan``.

    Returns ``None`` if it can. Otherwise returns the reason, after recording
    ``{"expressible": False, "reason": ...}`` in
    ``plan.metadata["ir_expressibility"]``; :func:`compile_plan_to_code`
    records the True verdict. A plan is declined for an unsupported or scoped
    invariant, a goal kind ``derive_layout`` cannot lower (the template's
    ``lowerable``; a ``"conditional"`` kind needs its resolver to succeed), or
    a preset the framework cannot resolve. Also stamps ``reads`` predicates
    with the target asset's label methods and view direction."""
    import sys as _sys_ir

    def _decline(reason: str) -> str:
        # Log the reason (grep '[task_spec] fallback') so gaps in the compiler are visible.
        print(
            f"[task_spec] fallback=free-form task={getattr(plan, 'task_name', '?')} "
            f"reason={reason}",
            file=_sys_ir.stderr, flush=True,
        )
        # Recorded so a free-form goal's score is not read as an intent match.
        _mark_expressibility(plan, False, reason)
        return reason

    from robocommons.core.compiler.invariant_templates import is_invariant_kind
    unsupported_invariants = [p.kind for p in plan.invariant_predicates
                              if not is_invariant_kind(p.kind)
                              or p.params.get("scope", "throughout") != "throughout"
                              or (p.kind == "workspace_bound" and "region" in p.params)
                              or (p.kind == "max_count_on" and "partition_by" in p.params)
                              or "return " not in p.rendered_code]
    if unsupported_invariants:
        return _decline(f"unsupported_invariants={unsupported_invariants}")

    # Decline the whole task if a goal predicate's kind cannot be lowered: it
    # emits no LayoutOp, and the per-op raw judge would silently drop it.
    from robocommons.core.compiler.constraint_templates import (
        always_lowerable_kinds, conditional_lowerable_kinds)
    # Lowerable kinds come from each ConstraintTemplate's ``lowerable``:
    # 'always' (including check-only 'released') or 'conditional' (per plan, below).
    _stamp_reads_contract(plan)
    _stamp_reads_face_dir(plan)
    _LOWERABLE_KINDS = always_lowerable_kinds()
    # A conditional kind is admitted only if its resolver says derive_layout
    # will emit the constructing op.
    _CONDITIONAL_RESOLVERS = {"oriented": _lower_oriented,
                              "reads": _lower_reads,
                              "rotated": _lower_rotated}
    for _ck in conditional_lowerable_kinds():
        if not any((p.kind or "").strip() == _ck for p in plan.predicates):
            continue
        _res = _CONDITIONAL_RESOLVERS.get(_ck)
        if _res is None:
            # no resolver: the kind stays diverted to free-form.
            if any((getattr(p, "kind", "") or "").strip() == _ck
                   for p in (getattr(plan, "predicates", []) or [])):
                print(f"[task_spec] {_ck} has no deterministic resolver — "
                      f"deferring to free-form self-authoring",
                      file=_sys_ir.stderr, flush=True)
            continue
        with suppress(Exception):  # sources unresolvable → the kind stays diverted to free-form
            if _res(plan, build_sources(plan))[1]:
                _LOWERABLE_KINDS.add(_ck)
    _unlowerable = sorted({
        k for k in ((getattr(p, "kind", "") or "").strip()
                    for p in (getattr(plan, "predicates", []) or []))
        if k and k not in _LOWERABLE_KINDS})
    if _unlowerable:
        return _decline(
            f"unlowerable_predicate_kinds={_unlowerable}: derive_layout "
            f"emits no LayoutOp for these — the emitted judge would "
            f"silently drop the intent")
    # A preset without scene_for_preset compiles to a template using PRESETS_PATH,
    # which only RoboEval's imports bind; elsewhere it would be a NameError.
    _preset = str(((getattr(plan, "metadata", None) or {}).get("preset"))
                  or "").strip()
    if _preset and not _native_scene_preset(plan):
        try:
            from robocommons.core.framework import active_framework
            _fi = "\n".join(active_framework().framework_imports() or [])
        except Exception:
            _fi = ""
        if "PRESETS_PATH" not in _fi:
            return _decline(
                "preset_unresolvable_by_framework: preset declared but the "
                "active framework has no scene_for_preset and its imports "
                "do not bind PRESETS_PATH — free-form lane owns the boot")
    return None


def compile_plan_to_code(
    plan: TaskPlan, manifest: Any = None, *, seed: int = 0,
    layout: Optional[List[LayoutOp]] = None,
) -> Optional[str]:
    """Compile ``plan`` to task-class source without an LLM, or return None.

    Runs :func:`route_expressibility`, drops unused assets (unless ``layout``
    is given), builds the IR with :func:`build_spec`, checks that each relation
    predicate has a goal op building it and that the props fit their
    surfaces, then compiles with ``scene_compiler.emit_class``. Returns
    ``None`` when a step declines, and the caller falls back to the authoring
    model. Raises ``InfeasibleTaskError`` when the domain's inventory cannot
    satisfy the task at all.
    """
    import sys as _sys_ir

    def _fallback(reason: str) -> None:
        # As route_expressibility's _decline, for compile-time failures.
        print(
            f"[task_spec] fallback=free-form task={getattr(plan, 'task_name', '?')} "
            f"reason={reason}",
            file=_sys_ir.stderr, flush=True,
        )
        _mark_expressibility(plan, False, reason)

    # Routing gates run only as part of compilation. The MCP tool transports
    # their verdict back to the orchestrator after the in-session call.
    if route_expressibility(plan) is not None:
        return None

    from robocommons.core.compiler.scene_compiler import emit_class, CompileError
    try:
        # Geometry may reject a realization, never rewrite containment into
        # support. The session owns semantic revisions against the user intent.
        if layout is None:
            plan = _minimize_plan_to_intent(plan, seed=seed)
        ir = build_spec(plan, manifest=manifest, seed=seed, layout=layout)
        # 'oriented' was admitted because derive_layout would emit its orient op;
        # if the built layout lacks it, divert rather than drop the intent.
        if (layout is None
                and any((getattr(p, "kind", "") or "").strip() == "oriented"
                        for p in ir.plan.predicates)
                and not any(o.op == "orient" for o in ir.layout)):
            _fallback("oriented_predicate_lost_its_orient_op "
                      "(gate/derive_layout emission mirror diverged)")
            return None
        _relation_coverage_gate(ir)
        # Fail clearly infeasible layouts here, not after runtime placement retries.
        _bench_capacity_gate(ir)
        # The goal is compiled from the intent, so a passing validator means it was met.
        _mark_expressibility(plan, True, None)
        return emit_class(ir).code
    except (SpecBuildError, CompileError, ValueError) as _e:
        from robocommons.core.compiler.task_spec import InfeasibleTaskError
        if isinstance(_e, InfeasibleTaskError):
            # No lane can satisfy an inventory-infeasible task; fail fast.
            raise
        # Not IR-expressible: None tells the caller to use the authoring model.
        _fallback(f"{type(_e).__name__}: {_e}")
        return None


def _minimize_plan_to_intent(plan: TaskPlan, seed: int = 0) -> TaskPlan:
    """Drop assets the compiled task would neither place nor check.

    Only single-count assets named by no layout op, predicate or initial
    arrangement are dropped; collections and preset surfaces stay, so a clean
    plan is returned unchanged. Extras could otherwise be unbuildable and sink
    an expressible task."""
    # Unregistered extras would make build_sources raise before minimization
    # runs, so drop those minimization would drop anyway first. A referenced
    # unregistered asset still raises there.
    def _referenced(a) -> bool:
        toks = {canon_ref(str(getattr(a, "handle_name", "") or "")),
                canon_ref(str(a.cls))}
        toks.discard("")

        def _match(ref) -> bool:
            c = canon_ref(str(ref))
            return c in toks or c.rstrip("s") in toks

        # An asset named only in the initial arrangement is still needed.
        from robocommons.core.compiler.task_plan import _init_decl_refs
        if any(_match(ref) for ref in _init_decl_refs(plan)):
            return True
        for p in list(plan.predicates) + list(plan.invariant_predicates):
            for ref in (getattr(p, "references", None) or []):
                if _match(ref):
                    return True
            # Params count too: many relations name a participant only there
            # (stacked_on bottom, inside container).
            for v in (getattr(p, "params", None) or {}).values():
                for ref in (v if isinstance(v, (list, tuple)) else [v]):
                    if isinstance(ref, str) and _match(ref):
                        return True
        return False

    # Assets with a manifest xml_path build as raw sources, so the
    # minimization below handles them instead.
    droppable = [
        a for a in plan.assets
        if _registry_info(a.cls) is None
        and not ((getattr(a, "properties", None) or {}).get("xml_path")
                 or getattr(a, "xml_path", None))
        and int(getattr(a, "count", 1) or 1) == 1
        and str(getattr(a, "role", "")).lower() not in ("surface",
                                                        "support_surface")
        and not _referenced(a)
    ]
    if droppable:
        from robocommons.core.compiler.task_plan import prune_assets
        drop = {id(a) for a in droppable}
        plan = prune_assets(plan, [a for a in plan.assets
                                   if id(a) not in drop])
    sources = build_sources(plan)
    derived = derive_layout(plan, sources, seed=seed)
    needed: set = set()
    for op in derived:
        needed.add(op.prop_role)
        if op.target_role:
            needed.add(op.target_role)
    from robocommons.core.compiler.constraint_templates import _SURFACE_ROLES
    for s in sources:
        if int(getattr(s, "count", 1) or 1) > 1:
            needed.add(s.role)                       # subject collections
        # Keep preset surfaces even when unnamed: they ground the movables and
        # host the initial scatter.
        if s.role in _SURFACE_ROLES and getattr(s, "kind", "") == "preset":
            needed.add(s.role)
    for p in list(plan.predicates) + list(plan.invariant_predicates):
        for ref in (getattr(p, "references", None) or []):
            r = _role_for_ref(ref, sources)
            if r:
                needed.add(r)
        # Params refs too: kinds derive_layout does not lower emit no op, so a
        # prop named only in params would be dropped and leave its relation dangling.
        for v in (getattr(p, "params", None) or {}).values():
            for ref in (v if isinstance(v, (list, tuple)) else [v]):
                if isinstance(ref, str):
                    r = _role_for_ref(ref, sources)
                    if r:
                        needed.add(r)
    # Likewise assets named only by the initial arrangement.
    from robocommons.core.compiler.task_plan import _init_decl_refs
    for ref in _init_decl_refs(plan):
        r = _role_for_ref(ref, sources)
        if r:
            needed.add(r)
    keep_idx = [i for i, s in enumerate(sources) if s.role in needed]
    from robocommons.core.compiler.task_plan import prune_assets
    return prune_assets(plan, [plan.assets[i] for i in keep_idx])


__all__ = [
    "build_spec", "build_sources", "derive_layout", "compile_plan_to_code",
    "SpecBuildError",
]
