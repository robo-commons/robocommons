"""The task specification: a declarative description of a task, which the scene
compiler turns into task code.

Instead of writing a task class freely, the author or :mod:`spec_builder`
produces a :class:`TaskSpec`, and :mod:`scene_compiler` lowers it to a class.
The compiler makes every construction decision, so the generated code never
guesses constructor signatures or stage-flag preconditions. The same spec and
seed compile to the same code. :meth:`TaskSpec.validate` checks a spec without
starting MuJoCo and names the field to fix.

Sections, in order:

- Errors: :class:`SpecValidationError` for a bad field, and
  :class:`InfeasibleTaskError` when the scene's inventory cannot supply the
  task.
- Layout op vocabulary: the op kinds the validator accepts, grouped by the
  arguments they take, and the gap and direction tokens. The tokens come
  from the active framework (:func:`gap_tokens`, :func:`direction_tokens`),
  with fallback sets when no framework is importable. Nothing is hard-coded
  per domain.
- The IR types: :class:`SourceSpec` says how one asset enters the scene,
  using the registry's ``instantiation_pattern`` verbatim.
  :class:`LayoutOp` is one relational placement that maps to one placement
  primitive; no coordinates are authored. :class:`StageSpec` is one success
  substage, compiled to a ``_metric_stage`` call. :class:`TaskSpec` wraps a
  :class:`TaskPlan` (re-exported here) with the sources, layout, stages,
  preset and seed, and holds ``validate``.
- Validation helpers: reading preset and construction patterns, and asking
  the active framework what it supports.
- Public names.
"""
from __future__ import annotations

import math

import ast
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

# Re-exported; the canonical definitions stay in task_plan.
from robocommons.core.compiler.task_plan import (  # noqa: F401 (re-exported)
    AssetDescriptor,
    GoalStateSpec,
    PredicateDescriptor,
    TaskPlan,
)
from robocommons.core.compiler.constraint_templates import SpatialClass  # noqa: F401 (re-exported)


# ── Errors ───────────────────────────────────────────────────────────────────


class InfeasibleTaskError(ValueError):
    """The domain's inventory cannot satisfy the task, e.g. it needs N
    instances of a scene-native asset the scene has one of. The authoring
    model cannot fix inventory either, so callers fail fast with the remedy
    instead of falling back to it."""


class SpecValidationError(ValueError):
    """A failed :meth:`TaskSpec.validate` check. Carries the offending ``field``
    and a ``remedy``, so the author can fix that one field instead of
    regenerating the task. A ``ValueError``, like the errors
    ``TaskPlan.validate`` raises."""

    def __init__(self, field: str, remedy: str) -> None:
        self.field = field
        self.remedy = remedy
        super().__init__(f"[{field}] {remedy}")


# ── Layout op vocabulary ─────────────────────────────────────────────────────


# Fallbacks for when the framework is not importable.
_GAP_TOKENS_FALLBACK = frozenset({
    "touching", "gripper_clearance", "one_footprint", "two_footprints", "safe",
})


_DIRECTION_TOKENS_FALLBACK = frozenset({
    "+x", "-x", "+y", "-y", "+z", "-z", "up", "down",
    "forward", "front", "back", "behind", "left", "right",
})


def _framework_vocab(member: str):
    """Call ``member`` on the active framework descriptor; None if absent or failing."""
    try:
        from robocommons.core.framework import active_framework
        fn = getattr(active_framework(), member, None)
        return fn() if callable(fn) else None
    except Exception:
        return None


def gap_tokens() -> frozenset:
    """Gap tokens the active framework accepts (RoboEval:
    ``PlacementMixin.GAP_TOKENS``), else the fallback set."""
    return _framework_vocab("gap_tokens") or _GAP_TOKENS_FALLBACK


def direction_tokens() -> frozenset:
    """Direction tokens the active framework accepts (RoboEval:
    ``GeometryMixin``'s world and robot-frame tokens), else the fallback
    set."""
    return _framework_vocab("direction_tokens") or _DIRECTION_TOKENS_FALLBACK


# Ops the validator accepts; compiler_render._render_op must lower each one.
LAYOUT_OPS = frozenset({
    "on", "stack", "beside", "inside", "scatter", "grid", "line", "cluster_by",
    "set_state", "orient", "rotate",
})


# Called on one prop instance. set_state has no target: it sets an articulated
# prop's normalized joint state ("open the microwave").
_PROP_LEVEL_OPS = frozenset({"on", "stack", "beside", "inside", "set_state",
                             "orient", "rotate"})


# Env-level batch ops: prop_role must resolve to a multi-instance list.
_BATCH_OPS = frozenset({"scatter", "grid", "line", "cluster_by"})


# The mover must be a single instance (a list prop_role needs prop_index),
# else every element is placed on the same base, including itself.
_PAIRWISE_OPS = frozenset({"stack", "beside"})


# Ops whose primitives take a gap token / a direction token.
_OPS_WITH_GAP = frozenset({"stack", "beside", "scatter", "grid", "line", "cluster_by"})


_OPS_WITH_DIRECTION = frozenset({"beside", "grid", "line"})


# Ops that need exactly one target object (surface, base, reference or
# container); a list-valued target role is rejected. grid/line have no target.
_OPS_NEEDING_TARGET = frozenset({"on", "stack", "beside", "inside", "scatter",
                                 "cluster_by", "orient", "rotate"})


_LAYOUT_STAGES = frozenset({"goal", "initial"})


# ── The IR types ─────────────────────────────────────────────────────────────


@dataclass(frozen=True)
class SourceSpec:
    """How one asset role enters the scene, read from the registry rather
    than guessed.

    ``kind`` is ``'construct'`` (emit ``instantiation_pattern`` verbatim, e.g.
    ``ColoredCube(self._mojo)``), ``'preset'`` (the preset already contains
    it; fetch it with ``self._preset.get_props(<Class>)[preset_index]``) or
    ``'scene_native'`` (bind by name to a body in the framework's own preset
    scene). :meth:`from_profile` decides construct or preset from the
    registry's pattern: a ``get_props`` pattern means preset.
    """

    role: str
    handle_name: str
    cls: str
    import_path: str
    """Module path without the class name; the class is
    ``getattr(import_module(import_path), cls)``."""
    instantiation_pattern: str
    """Source code ``emit_class`` emits verbatim. :meth:`TaskSpec.validate`
    checks that it calls ``cls``; nothing rewrites it."""
    count: int = 1
    kind: str = "construct"  # 'construct' | 'preset' | 'scene_native'
    preset_index: int = 0
    is_factory_coupled: bool = False
    """True for a factory-built asset such as SemanticCube, whose registry
    pattern references an undefined ``info[...]`` and cannot be emitted. Such
    a source compiles only with a discovered ``construction_recipe``."""
    construction_recipe: dict = field(default_factory=dict)
    """Construction recipe read from the class source
    (:mod:`robocommons.assets.construction_recipe`). For a factory asset it
    holds ``construction_call`` and ``driver_kwargs``, so the compiler can
    emit ``<cls>(self._mojo, <driver>=<content>)`` and the asset's own
    ``_parse_kwargs`` runs the factory. Empty for a plain constructor."""
    content: tuple = ()
    """Per-instance content for a factory asset's driver kwarg, e.g. the
    letters ``("D", "O", "G")`` for a word task. Comes from the plan asset's
    ``properties``; a factory source without it raises ``CompileError``."""
    xml_path: str = ""
    """Donor MJCF path declared in the manifest. A raw source loaded from
    disk carries it so the compiler can compose it into the scene
    (``build_preset_env_kwargs`` donor sources). Empty for registry
    sources."""
    rest_quat: tuple = ()
    """Measured donor root quaternion (wxyz); empty keeps the asset's pose."""
    clone_of: str = ""
    """For a ``scene_native`` source that is a renamed clone, the scene word
    it clones; ``cls`` is then the alias the composed scene gives the clone
    body. Empty otherwise."""
    body: str = ""
    """The scene body a ``scene_native`` word binds to (manifest
    ``properties.body``), for a body not named ``<word>_<hash>``
    (``'microwave'`` → ``'microwaveoven_37bc68…_1_0_0'``). Passed as
    ``aliases=`` to ``build_preset_env_kwargs``. Empty lets the boot resolve
    the word."""

    @classmethod
    def from_profile(
        cls, role: str, handle_name: str, profile: Any, *, count: int = 1,
        preset_index: int = 0, content: tuple = (),
    ) -> "SourceSpec":
        """Build a SourceSpec from a registry profile (any object with
        ``class_name``, ``import_path``, ``instantiation_pattern``,
        ``is_factory_coupled`` and ``construction_recipe``). The recipe is
        read off the profile, never synthesized."""
        pattern = (getattr(profile, "instantiation_pattern", "") or "").strip()
        return cls(
            role=role,
            handle_name=handle_name,
            cls=getattr(profile, "class_name", "") or "",
            import_path=getattr(profile, "import_path", "") or "",
            instantiation_pattern=pattern,
            count=count,
            kind="preset" if _is_preset_pattern(pattern) else "construct",
            preset_index=preset_index,
            is_factory_coupled=bool(getattr(profile, "is_factory_coupled", False)),
            construction_recipe=dict(getattr(profile, "construction_recipe", {}) or {}),
            content=tuple(content),
        )


@dataclass(frozen=True)
class LayoutOp:
    """One relational placement. The compiler emits one placement call per
    op; no coordinates are authored. Default primitives (a framework can
    rename them):

      on         -> prop.place_on(surface, settle=)
      stack      -> prop.stack_on(below, gap=, settle=)
      beside     -> prop.place_beside(reference, direction, gap=, settle=)
      inside     -> prop.place_inside(container, settle=)
      orient     -> seat the prop in ``params["orientation"]`` on its target
      rotate     -> yaw the prop ``params["degrees"]`` about world z
      set_state  -> prop.set_state(params["state"])   (articulated joints)
      scatter    -> env.scatter_on(surface, props, gap=, settle=)
      grid       -> env.place_in_grid(props, dims=, axis_u=, spacing=, settle=)
      line       -> env.place_in_line(props, direction=, spacing=, settle=)
      cluster_by -> env.arrange_clusters(surface, ...)

    ``stage`` is ``'goal'`` (the solved layout) or ``'initial'`` (the start);
    the compiler emits each op in the matching reset branch.
    """

    op: str
    prop_role: str
    target_role: str = ""   # surface / below / reference / container; "" if none
    direction: str = ""     # one of direction_tokens(); "" when n/a
    gap: str = ""           # one of gap_tokens(); "" -> the primitive's own default
    settle: bool = True
    stage: str = "goal"     # "goal" | "initial"
    prop_index: Optional[int] = None
    """For a multi-instance ``prop_role``, the element this op moves
    (``cubes[1]``). ``None`` on a list role means every element (a loop);
    :meth:`TaskSpec.validate` rejects that for the pairwise ops, stack and
    beside."""
    target_index: Optional[int] = None
    """For a multi-instance ``target_role``, the reference element
    (``cubes[0]``). Required then, since a prop primitive cannot take a list
    as its target."""
    params: Dict[str, Any] = field(default_factory=dict)
    subgoal_idx: Optional[int] = None
    """0-based index into ``plan.predicates`` of the goal predicate this op
    builds, set by ``derive_layout``. ``None`` for structural ops (grounding
    a floating surface, an articulated ``set_state``) that always run. The
    compiler reads it to place pre-satisfied subgoals at reset
    (``InitialStateSpec.subgoals_satisfied``); it is not emitted."""

    def __post_init__(self):
        # A bare axis ('x', 'y', 'z') means its positive direction; other tokens
        # are lowercased and unknown ones are left for validate() to reject.
        if self.direction:
            _canon = self.direction.strip().lower()
            _canon = {"x": "+x", "y": "+y", "z": "+z"}.get(_canon, _canon)
            if _canon != self.direction:
                object.__setattr__(self, "direction", _canon)


@dataclass(frozen=True)
class StageSpec:
    """One success substage. With RoboEval's hooks the compiler calls
    ``_metric_init`` in both the init and reset entrypoints, since it
    allocates ``self._stage_flags``, then emits one bare
    ``self._metric_stage(stage_idx, <cond>)`` per stage, where ``<cond>`` is
    the named goal predicate's check.

    With no stages, :meth:`TaskSpec.effective_stages` makes one per goal
    predicate, so authoring stages is optional."""

    stage_idx: int
    predicate_name: str
    """A goal predicate name from ``plan.predicates``. The compiler emits
    ``self._metric_stage(idx, self._check_<name>())``, so a bare measured
    predicate such as ``is_on`` has no method to call;
    :meth:`TaskSpec.validate` rejects it."""
    references: List[str] = field(default_factory=list)
    negate: bool = False


@dataclass(frozen=True)
class TaskSpec:
    """The complete declarative task: a :class:`TaskPlan` plus ``sources``,
    ``layout``, ``stages``, the ``preset`` and the ``seed``.
    ``scene_compiler.emit_class`` compiles it to a task class."""

    plan: TaskPlan
    sources: List[SourceSpec] = field(default_factory=list)
    layout: List[LayoutOp] = field(default_factory=list)
    stages: List[StageSpec] = field(default_factory=list)
    preset: str = ""        # authored preset name (manifest.preset), unresolved
    preset_path: str = ""   # resolved absolute path; the compiler fills it
    seed: int = 0
    robot: str = ""
    """Robot name in the target framework's vocabulary (manifest
    ``robot:``). Passed to the framework's boot only if its signature accepts
    it, like ``preset``."""

    # ── convenience ────────────────────────────────────────────────────────
    @property
    def task_name(self) -> str:
        return self.plan.task_name

    @property
    def roles(self) -> set:
        return {s.role for s in self.sources}

    def source_for(self, role: str) -> Optional[SourceSpec]:
        for s in self.sources:
            if s.role == role:
                return s
        return None

    def effective_stages(self) -> List[StageSpec]:
        """Authored stages, or one auto-derived stage per goal predicate when none
        were authored (1-indexed, in predicate order)."""
        if self.stages:
            return list(self.stages)
        return [
            StageSpec(stage_idx=i, predicate_name=p.name,
                      references=list(p.references))
            for i, p in enumerate(self.plan.predicates, start=1)
        ]

    # ── validation without simulation ──────────────────────────────────────
    def validate(self) -> None:
        """Run every check that needs no simulation. Raises
        ``SpecValidationError(field, remedy)`` at the first problem, so the
        author can fix that one field:

          1. ``TaskPlan.validate`` (shape, goal strategy, unique names and
             handles).
          2. Sources: each plan asset has exactly one source with a usable
             recipe, kinds agree with the registry, and preset or
             scene-native sources have a preset. Raises
             :class:`InfeasibleTaskError` when the scene cannot supply
             enough native bodies.
          3. Layout: known ops, roles and indices in range, gap and direction
             tokens from the framework's sets, and a goal-stage op when a
             goal depends on poses.
          4. Stages: indices 1..N without gaps, each naming a goal predicate.

        Whether a prop fits a ``place_inside`` cavity, and whether the scene
        settles, need measurement and are not checked here.
        """
        # 1) TaskPlan.validate, re-raised as an IR error on field "plan".
        try:
            self.plan.validate()
        except ValueError as exc:
            raise SpecValidationError("plan", str(exc)) from exc

        # 2) Source coherence.
        if not self.sources:
            raise SpecValidationError(
                "sources",
                "TaskSpec.sources is empty — every asset needs a deterministic "
                "construction recipe (SourceSpec). Derive them from the registry "
                "via SourceSpec.from_profile(role, handle, AssetProfile).",
            )
        seen_roles: set = set()
        from robocommons.assets.resolve import preset_asset_types
        native_preset_types = preset_asset_types(self.preset)
        for i, s in enumerate(self.sources):
            where = f"sources[{i}]"
            if not s.role:
                raise SpecValidationError(where + ".role", "source role is empty")
            if s.role in seen_roles:
                raise SpecValidationError(
                    where + ".role",
                    f"duplicate source role {s.role!r}; each role maps to one "
                    f"self.<handle> attribute",
                )
            seen_roles.add(s.role)
            if s.kind not in ("construct", "preset", "scene_native"):
                raise SpecValidationError(
                    where + ".kind",
                    f"kind={s.kind!r} must be 'construct', 'preset' or "
                    f"'scene_native'",
                )
            # scene_native binds by name to a body already in the framework's
            # preset scene: needs a native preset scene, an unregistered class,
            # and one body per alias unless the framework can clone.
            if s.kind == "scene_native":
                if _registry_pattern_for_class(s.cls) or (
                        s.clone_of and _registry_pattern_for_class(s.clone_of)):
                    raise SpecValidationError(
                        where + ".kind",
                        f"source {s.role!r} ({s.cls}"
                        f"{f' clone_of {s.clone_of}' if s.clone_of else ''}) is "
                        f"kind='scene_native' but the class IS registered — use "
                        f"its registry recipe (construct/preset), never a scene "
                        f"bind/clone.",
                    )
                if s.clone_of and not _framework_clone_capable():
                    raise InfeasibleTaskError(
                        f"[{where}.clone_of] source {s.role!r} ({s.cls}) clones "
                        f"native body {s.clone_of!r} but the active framework "
                        f"does not advertise clone_native_subtree. Remedy: "
                        f"declare a donor asset (class + xml_path) in the "
                        f"domain manifest for it, or change the request.",
                    )
                if s.count > 1 and not _framework_clone_capable():
                    # The scene has one such body and this framework cannot clone more.
                    raise InfeasibleTaskError(
                        f"[{where}.count] task needs {s.count} x {s.cls!r} but "
                        f"the framework scene provides ONE body per native "
                        f"prop alias and this framework does not advertise "
                        f"clone_native_subtree. Remedy: declare a donor asset "
                        f"(class + xml_path) in the domain manifest for the "
                        f"extra instances, run on a clone-capable framework, "
                        f"or change the request.",
                    )
                if not (self.preset or "").strip():
                    raise SpecValidationError(
                        "preset",
                        f"source {s.role!r} is kind='scene_native' (binds to the "
                        f"framework's own preset scene) but no preset is "
                        f"declared — there is no scene to bind into. Set the "
                        f"manifest's preset field.",
                    )
                if _framework_resolves_presets_natively() is False:
                    raise SpecValidationError(
                        where + ".kind",
                        f"source {s.role!r} is kind='scene_native' but the "
                        f"ACTIVE framework does not resolve presets natively "
                        f"(no callable scene_for_preset) — there is no framework "
                        f"scene to bind {s.cls!r} into. Construct the asset or "
                        f"supply a manifest xml_path.",
                    )
            # Raw sources (xml_path donors, fixtures bound by name) have no
            # registry recipe, so they skip only the registry-shaped checks.
            raw = bool(s.xml_path) or (
                not s.import_path and not s.instantiation_pattern
            )
            if not raw and not s.instantiation_pattern:
                raise SpecValidationError(
                    where + ".instantiation_pattern",
                    f"empty instantiation_pattern for role {s.role!r}; read it "
                    f"verbatim off AssetProfile.instantiation_pattern (the field "
                    f"that replaces _make_asset signature guessing)",
                )
            # A factory-coupled asset is buildable only through a discovered recipe.
            if not raw and s.is_factory_coupled and not (
                s.construction_recipe or {}
            ).get("is_factory_constructed"):
                raise SpecValidationError(
                    where + ".is_factory_coupled",
                    f"role {s.role!r} ({s.cls}) is factory-coupled but NO construction "
                    f"recipe was discovered — its instantiation_pattern references "
                    f"undefined info[...] and is not directly emittable. (Recipe "
                    f"discovery: robocommons.assets.construction_recipe.)",
                )
            if not raw and s.kind == "construct" and not s.import_path:
                raise SpecValidationError(
                    where + ".import_path",
                    f"construct source {s.role!r} needs a bare module import_path "
                    f"so the class is imported from its CANONICAL module (the "
                    f"registered_asset_wrong_module_import guard).",
                )
            # A preset fetch returns one prop; a list handle would mis-lower to <handle>[j].
            if s.kind == "preset" and s.count > 1:
                raise SpecValidationError(
                    where + ".count",
                    f"preset source {s.role!r} has count={s.count}; a preset fetch "
                    f"returns ONE prop. Use count=1 (and distinct preset_index per "
                    f"role for multiple preset props of the same class).",
                )
            # Constructing a preset-fetch pattern would spawn a duplicate preset body.
            if (not raw and s.kind == "construct"
                    and _is_preset_pattern(s.instantiation_pattern)):
                raise SpecValidationError(
                    where + ".kind",
                    f"source {s.role!r} is kind='construct' but its "
                    f"instantiation_pattern fetches from the preset "
                    f"({s.instantiation_pattern!r}) — constructing it would spawn a "
                    f"DUPLICATE preset-baked body. Set kind='preset'.",
                )
            # The pattern ships verbatim, so it must be exactly <cls>(...).
            if not raw and s.kind == "construct":
                target = _construct_target_name(s.instantiation_pattern)
                if target != s.cls:
                    raise SpecValidationError(
                        where + ".instantiation_pattern",
                        f"construct pattern {s.instantiation_pattern!r} is not a "
                        f"constructor call to {s.cls!r} (callee={target!r}) — a "
                        f"wrong-signature / guessing-helper / garbage pattern. It "
                        f"must be exactly {s.cls}(...); read it verbatim off "
                        f"AssetProfile.instantiation_pattern.",
                    )
            # A registered class's kind must match the registry's construct-vs-preset
            # pattern; unregistered classes are not checked.
            reg_pattern = _registry_pattern_for_class(s.cls)
            native_matches = [cls for cls in native_preset_types
                              if cls.__name__ == s.cls and cls.__module__ == s.import_path]
            if native_matches:
                if s.kind != "preset":
                    raise SpecValidationError(where + ".kind",
                        f"{s.cls} already exists in the selected native preset; fetch that instance")
                if (not isinstance(s.preset_index, int) or isinstance(s.preset_index, bool)
                        or not 0 <= s.preset_index < len(native_matches)):
                    raise SpecValidationError(where + ".preset_index",
                        f"index {s.preset_index!r} is outside the native {s.cls} inventory")
                reg_pattern = None  # Selected native scene overrides global spawn defaults.
            if reg_pattern:
                reg_is_preset = _is_preset_pattern(reg_pattern)
                if reg_is_preset != (s.kind == "preset"):
                    raise SpecValidationError(
                        where + ".kind",
                        f"source {s.role!r} ({s.cls}) is kind={s.kind!r} but the "
                        f"asset registry declares it as "
                        f"{'preset-fetched' if reg_is_preset else 'constructed'} "
                        f"({reg_pattern!r}). Match the registry — authoring a "
                        f"preset-baked prop as 'construct' spawns a duplicate body; "
                        f"authoring a constructed prop as 'preset' fails to "
                        f"find it.",
                    )

        # Every plan asset needs a source. Match by handle, not role:
        # build_sources suffixes duplicate roles (prop, prop_2, ...).
        plan_handles = {a.handle_name for a in self.plan.assets}
        src_handles = {s.handle_name for s in self.sources}
        missing = plan_handles - src_handles
        if missing:
            raise SpecValidationError(
                "sources",
                f"plan declares assets with handles {sorted(missing)} but no "
                f"SourceSpec builds them — the compiler cannot construct them. "
                f"Add a SourceSpec per plan asset.",
            )
        orphan = src_handles - plan_handles
        if orphan:
            raise SpecValidationError(
                "sources",
                f"SourceSpec handles {sorted(orphan)} have no matching plan asset — "
                f"unknown handle. Sources and plan.assets must reference the same "
                f"asset set.",
            )

        # Same-class preset sources need distinct indices, else both alias one prop.
        preset_by_cls: Dict[str, set] = {}
        for s in self.sources:
            if s.kind != "preset":
                continue
            seen_idx = preset_by_cls.setdefault(s.cls, set())
            if s.preset_index in seen_idx:
                raise SpecValidationError(
                    "sources",
                    f"two preset sources of class {s.cls!r} both fetch "
                    f"preset_index={s.preset_index} — they would alias the SAME "
                    f"prop object. Give each a distinct preset_index.",
                )
            seen_idx.add(s.preset_index)

        # Two same-class scene_native sources would bind the same scene body.
        seen_native: set = set()
        for s in self.sources:
            if s.kind != "scene_native":
                continue
            key = s.cls.lower()
            if key in seen_native:
                raise InfeasibleTaskError(
                    f"[sources] task needs two {s.cls!r} instances but both "
                    f"would bind the SAME scene body by name. Remedy: declare "
                    f"a donor asset (class + xml_path) for the second "
                    f"instance, or change the request.",
                )
            seen_native.add(key)

        # A preset fetch needs a declared preset or get_props finds nothing.
        # Raw preset sources bind by name and never fetch.
        if any(
            s.kind == "preset" and s.instantiation_pattern
            for s in self.sources
        ) and not (
            (self.preset or "").strip() or (self.preset_path or "").strip()
        ):
            raise SpecValidationError(
                "preset",
                "a source fetches from the preset "
                f"({sorted(s.role for s in self.sources if s.kind == 'preset')}) but "
                "no preset is declared — _PRESET_PATH would be None and "
                "get_props(...) would find nothing. Set the manifest's preset field.",
            )

        # 3) Layout vocabulary.
        gaps = gap_tokens()
        directions = direction_tokens()
        all_roles = self.roles  # suffixed source roles, which layout ops use
        for i, op in enumerate(self.layout):
            where = f"layout[{i}]"
            if op.op not in LAYOUT_OPS:
                raise SpecValidationError(
                    where + ".op",
                    f"unknown layout op {op.op!r}; expected one of "
                    f"{sorted(LAYOUT_OPS)}",
                )
            if op.prop_role not in all_roles:
                raise SpecValidationError(
                    where + ".prop_role",
                    f"op references unknown prop_role {op.prop_role!r}; known "
                    f"roles: {sorted(all_roles)}",
                )
            if op.op in _OPS_NEEDING_TARGET:
                if not op.target_role:
                    raise SpecValidationError(
                        where + ".target_role",
                        f"op {op.op!r} requires a target_role "
                        f"(surface/below/reference/container)",
                    )
                if op.target_role not in all_roles:
                    raise SpecValidationError(
                        where + ".target_role",
                        f"op references unknown target_role "
                        f"{op.target_role!r}; known roles: {sorted(all_roles)}",
                    )

            if op.op == "set_state":
                _st = (op.params or {}).get("state", 1.0)
                _ok_scalar = (
                    isinstance(_st, (int, float)) and not isinstance(_st, bool)
                )
                _ok_dict = isinstance(_st, dict) and all(
                    isinstance(v, (int, float)) and not isinstance(v, bool)
                    for v in _st.values()
                )
                if not (_ok_scalar or _ok_dict):
                    raise SpecValidationError(
                        where + ".params.state",
                        "set_state expects params['state'] as a normalized "
                        "float (0.0=closed .. 1.0=open) or a "
                        "{joint_name: float} dict",
                    )

            if op.op == "orient":
                _o = (op.params or {}).get("orientation")
                _ok_quat = (
                    isinstance(_o, (list, tuple)) and len(_o) == 4
                    and all(isinstance(v, (int, float)) and math.isfinite(v)
                            and not isinstance(v, bool) for v in _o)
                    and any(v != 0 for v in _o)
                )
                _ok_token = False
                if isinstance(_o, str) and _o.strip():
                    from robocommons.core.placement_ops import (
                        ORIENTATION_TOKENS, _norm_orientation_token,
                    )
                    _ok_token = (_norm_orientation_token(_o)
                                 in ORIENTATION_TOKENS)
                if not (_ok_token or _ok_quat):
                    from robocommons.core.placement_ops import ORIENTATION_TOKENS
                    raise SpecValidationError(
                        where + ".params.orientation",
                        f"orient expects params['orientation'] as a semantic "
                        f"token ({sorted(ORIENTATION_TOKENS)}) or a 4-element "
                        f"wxyz selector quat, got {_o!r}",
                    )

            if op.op == "rotate":
                _d = (op.params or {}).get("degrees")
                if not (isinstance(_d, (int, float))
                        and not isinstance(_d, bool) and math.isfinite(_d)):
                    raise SpecValidationError(
                        where + ".params.degrees",
                        f"rotate expects params['degrees'] as a number "
                        f"(world-z yaw from spawn), got {_d!r}",
                    )

            # Index coherence: a prop primitive cannot take a list as its target.
            prop_src = self.source_for(op.prop_role)
            if op.prop_index is not None and prop_src is not None:
                if not (0 <= op.prop_index < prop_src.count):
                    raise SpecValidationError(
                        where + ".prop_index",
                        f"prop_index {op.prop_index} out of range for role "
                        f"{op.prop_role!r} (count={prop_src.count})",
                    )
            prop_is_list = bool(
                prop_src and prop_src.count > 1 and op.prop_index is None
            )
            if op.op in _BATCH_OPS:
                if not prop_is_list:
                    raise SpecValidationError(
                        where + ".prop_role",
                        f"batch op {op.op!r} needs a multi-instance prop_role "
                        f"(count>1, no prop_index) — its env primitive takes a "
                        f"Sequence. role {op.prop_role!r} resolves to a single "
                        f"prop; use a per-prop op (on/stack/beside/inside).",
                    )
            if op.op in _PAIRWISE_OPS and prop_is_list:
                raise SpecValidationError(
                    where + ".prop_index",
                    f"pairwise op {op.op!r} needs a single mover but prop_role "
                    f"{op.prop_role!r} is a list (count={prop_src.count}) with no "
                    f"prop_index — it would place every element onto the same "
                    f"reference (and an element onto itself). Add prop_index.",
                )
            # A prop placed relative to itself is degenerate.
            if (
                op.op in _OPS_NEEDING_TARGET
                and op.prop_role == op.target_role
                and op.prop_index is not None
                and op.prop_index == op.target_index
            ):
                raise SpecValidationError(
                    where + ".target_index",
                    f"op {op.op!r} places {op.prop_role!r}[{op.prop_index}] "
                    f"relative to itself — pick a different target_index.",
                )
            if op.target_role:
                target_src = self.source_for(op.target_role)
                if target_src is not None:
                    if op.target_index is not None and not (
                        0 <= op.target_index < target_src.count
                    ):
                        raise SpecValidationError(
                            where + ".target_index",
                            f"target_index {op.target_index} out of range for "
                            f"role {op.target_role!r} (count={target_src.count})",
                        )
                    # A per-prop primitive needs a single reference instance.
                    if (
                        op.op in _OPS_NEEDING_TARGET
                        and target_src.count > 1
                        and op.target_index is None
                    ):
                        raise SpecValidationError(
                            where + ".target_index",
                            f"op {op.op!r} targets multi-instance role "
                            f"{op.target_role!r} (count={target_src.count}) but no "
                            f"target_index — a prop primitive cannot take a list as "
                            f"its surface/below/reference. Add target_index, or use "
                            f"a batch op (scatter/line/grid).",
                        )
            if op.gap:
                if op.op not in _OPS_WITH_GAP:
                    raise SpecValidationError(
                        where + ".gap",
                        f"op {op.op!r} does not consume a gap token (it would be "
                        f"silently ignored); drop the gap or use an op in "
                        f"{sorted(_OPS_WITH_GAP)}",
                    )
                if op.gap not in gaps:
                    raise SpecValidationError(
                        where + ".gap",
                        f"gap token {op.gap!r} is not one of {sorted(gaps)} "
                        f"(PlacementMixin._resolve_gap would raise at runtime)",
                    )
            if op.direction:
                if op.op not in _OPS_WITH_DIRECTION:
                    raise SpecValidationError(
                        where + ".direction",
                        f"op {op.op!r} does not consume a direction token; drop "
                        f"it or use an op in {sorted(_OPS_WITH_DIRECTION)}",
                    )
                if op.direction not in directions:
                    raise SpecValidationError(
                        where + ".direction",
                        f"direction token {op.direction!r} is not one of "
                        f"{sorted(directions)} (GeometryMixin._resolve_direction "
                        f"would raise at runtime)",
                    )
            elif op.op in _OPS_WITH_DIRECTION:
                raise SpecValidationError(
                    where + ".direction",
                    f"op {op.op!r} requires a direction token",
                )
            if op.stage not in _LAYOUT_STAGES:
                raise SpecValidationError(
                    where + ".stage",
                    f"stage {op.stage!r} must be 'goal' or 'initial'",
                )

        # A spatial goal needs a goal-stage op, else _place_goal_layout() does
        # nothing and an unsolvable task passes validation.
        has_spatial = any(
            p.spatial_class != SpatialClass.NONE for p in self.plan.predicates
        )
        if has_spatial and self.plan.goal_state.strategy != "none":
            if not any(op.stage == "goal" for op in self.layout):
                raise SpecValidationError(
                    "layout",
                    "the plan has a spatial goal predicate but NO stage='goal' "
                    "LayoutOp — _place_goal_layout() would do nothing and the goal "
                    "scene would never satisfy the predicate (an unsolvable task "
                    "that silently passes). Add at least one goal-stage placement.",
                )

        # 4) Staging. Each stage must name a plan predicate, which owns the
        # _check_<name>() body the compiler wires.
        stages = self.effective_stages()
        known_predicates = {p.name for p in self.plan.predicates}
        seen_idx: set = set()
        for i, st in enumerate(stages):
            where = f"stages[{i}]"
            if st.stage_idx in seen_idx:
                raise SpecValidationError(
                    where + ".stage_idx",
                    f"duplicate stage_idx {st.stage_idx}; each substage flag is "
                    f"distinct",
                )
            seen_idx.add(st.stage_idx)
            if st.predicate_name not in known_predicates:
                raise SpecValidationError(
                    where + ".predicate_name",
                    f"stage names {st.predicate_name!r} which is not a goal "
                    f"predicate ({sorted(known_predicates)}) — it maps to no "
                    f"_check_<name> method the compiler can wire.",
                )
        # Contiguous 1..N, matching the reset loop's range(1, N+1).
        if seen_idx:
            expected = set(range(1, len(seen_idx) + 1))
            if seen_idx != expected:
                raise SpecValidationError(
                    "stages.stage_idx",
                    f"stage indices must be contiguous 1..{len(seen_idx)} (the "
                    f"_on_reset reset range); got {sorted(seen_idx)}",
                )


# ── Validation helpers ───────────────────────────────────────────────────────


def _is_preset_pattern(pattern: str) -> bool:
    """True if the pattern fetches from the preset (``get_props`` or ``self._preset.``)."""
    p = (pattern or "").strip()
    return "get_props" in p or p.startswith("self._preset")


def _construct_target_name(pattern: str) -> Optional[str]:
    """The callee name of the pattern's top-level call, or None if it is not a call.

    ``ColoredCube(self._mojo)`` -> ``"ColoredCube"``; ``mod.Cls(...)`` -> ``"Cls"``.
    """
    try:
        node = ast.parse((pattern or "").strip(), mode="eval").body
    except SyntaxError:
        return None
    if not isinstance(node, ast.Call):
        return None
    f = node.func
    if isinstance(f, ast.Name):
        return f.id
    if isinstance(f, ast.Attribute):
        return f.attr
    return None


def _registry_pattern_for_class(cls_name: str) -> Optional[str]:
    """The registry's instantiation_pattern for a class, or None if unavailable.

    Lets the validator check construct-vs-preset without trusting the IR's own kind.
    """
    try:
        from robocommons.assets import get_registry
        info = get_registry().get_all_assets().get(cls_name)
        if info is None:
            return None
        api = getattr(info, "api", None)
        return getattr(api, "instantiation_pattern", None) if api else None
    except Exception:
        return None


def _framework_resolves_presets_natively():
    """Whether the active framework has ``scene_for_preset``; None if no framework resolves."""
    try:
        from robocommons.core.framework import active_framework
        return callable(getattr(active_framework(), "scene_for_preset", None))
    except Exception:
        return None


def _framework_clone_capable() -> bool:
    """Whether the active framework has a callable ``clone_native_subtree``."""
    try:
        from robocommons.core.framework import active_framework
        return callable(getattr(active_framework(),
                                "clone_native_subtree", None))
    except Exception:
        return False


# ── Public names ─────────────────────────────────────────────────────────────

__all__ = [
    # re-exported from task_plan
    "TaskPlan",
    "PredicateDescriptor",
    "GoalStateSpec",
    "AssetDescriptor",
    "SpatialClass",
    # Spec types
    "SourceSpec",
    "LayoutOp",
    "StageSpec",
    "TaskSpec",
    "SpecValidationError",
    "InfeasibleTaskError",
    # vocabularies
    "gap_tokens",
    "direction_tokens",
    "LAYOUT_OPS",
]
