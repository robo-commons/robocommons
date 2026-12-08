"""Expand a domain manifest and a task request into a TaskPlan.

:class:`ManifestExpander` maps the manifest's assets and the request's goal,
initial-state and invariant declarations onto plan descriptors through the
registered templates, without an LLM. An unknown goal kind becomes a
placeholder predicate for the authoring model to implement. An unknown
invariant kind raises ``ValueError`` unless its params set ``novel: true``.

When the manifest sets no ``goal_state_strategy``, the plan uses
``"on_reset_stage"`` if any goal needs a goal scene, else ``"none"``.

Usage::

    from robocommons.core.intake.manifest_input import DeveloperManifest
    from robocommons.core.intake.manifest_expander import ManifestExpander

    manifest = DeveloperManifest.from_yaml(Path("pile_sorting.yaml"))
    expander = ManifestExpander()
    plan = expander.expand(manifest)
    plan.validate()      # expand already validates a plan with goals

Asset provisioning is in :mod:`expander_provisioning` and goal rendering in
:mod:`expander_constraints`; both are mixins of :class:`ManifestExpander`.
"""
from __future__ import annotations

from contextlib import suppress
import re
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Set

from robocommons.core.intake.manifest_input import (
    AssetSpec,
    DeveloperManifest,
)
from robocommons.core.compiler.task_plan import (
    AssetDescriptor,
    InitialStateSpec,
    PredicateDescriptor,
    TaskPlan,
)


# ─── Helpers ────────────────────────────────────────────────────────────────


_CAMEL_PARTS_RE = re.compile(r"[A-Z][a-z0-9]*|[a-z0-9]+")


def _intent_to_task_name(intent: str, domain: str) -> str:
    """A PascalCase task name from the first 6 non-stopwords of the intent, ending in 'Task'.

    Examples:
        "Sort cubes into color-separated bunches" → "SortCubesColorSeparatedBunchesTask"
        "Stack red on blue"                       → "StackRedBlueTask"
    """
    stopwords = {
        "a", "an", "the", "of", "to", "in", "on", "into",
        "and", "or", "with", "for", "by",
    }
    words = re.findall(r"[A-Za-z]+", intent.lower())
    filtered = [w for w in words if w not in stopwords][:6]
    if not filtered:
        filtered = [domain.replace("_", "")]
    pascal = "".join(w.capitalize() for w in filtered)
    if not pascal.endswith("Task"):
        pascal += "Task"
    return pascal


def _intent_to_language_instruction(intent: str) -> str:
    """The policy instruction: an explicit quoted "policy instruction: ..." if present,
    else the intent without its trailing period."""
    text = intent.strip().rstrip(".")
    explicit = re.search(
        r'\bpolicy instruction(?:\s+(?:must be exactly|is))?\s*:\s*["“]([^"”]+)["”]',
        text, re.IGNORECASE,
    )
    if explicit:
        return explicit.group(1).strip().rstrip(".")
    # The intent is used as-is. Splitting on ':' or '—' would drop real
    # instructions; strip a known directive emitter explicitly (as
    # intent_ledger.strip_replan_noise does), never by punctuation.
    return text


# Markers the orchestrator adds to a steered intent; never a word to spell.
_INTENT_MARKER_WORDS = frozenset({"MODIFICATION", "REVISION"})


def _target_sequence_from_intent(intent: str) -> Optional[str]:
    """The word a labelled-asset task spells, taken literally from the intent, or None.

    Tries, in order: the longest run of 2+ capitals ("spell the word CAT" ->
    "CAT"), the word after spell/write/show, then "letter X" mentions.
    """
    if not intent:
        return None
    runs = re.findall(r"[A-Z]{2,}", str(intent))
    # Drop system markers like "MODIFICATION:", which would outrank the real word.
    runs = [r for r in runs if r not in _INTENT_MARKER_WORDS]
    if runs:
        return max(runs, key=len)
    # Lowercase request ("spell robot"): take the word after spell/write/show.
    m = re.search(
        r"\b(?:spell|write|show)\b(?:\s+(?:out|the|word|a|an))*\s+([A-Za-z]{2,})",
        str(intent), re.I,
    )
    if m:
        return m.group(1)
    # "the letter E": a single-glyph target the 2+ capitals rule skips; without
    # it a reads task has no labels and fails at constraint render.
    letters = re.findall(
        r"\bletter(?:\s+is)?\s+([A-Za-z])\b", str(intent), re.I,
    )
    return "".join(dict.fromkeys(x.upper() for x in letters)) or None


def _handle_name_for(asset: AssetSpec, *, full: bool = False) -> str:
    """The ``self.<handle>`` name for an asset.

    The last CamelCase word, lowercased; pluralized when count > 1
    (``"Table"`` -> ``"table"``, ``"ColoredCube"`` x3 -> ``"cubes"``).
    ``full=True`` uses the whole class name in snake_case (``"semantic_cube"``),
    for when two classes share a last word.
    """
    parts = _CAMEL_PARTS_RE.findall(asset.cls or "Asset")
    if full and parts:
        base = "_".join(w.lower() for w in parts)
    else:
        base = parts[-1].lower() if parts else asset.cls.lower()
    if not base.isidentifier() or base[0].isdigit():
        # e.g. scene-native 'oven_5' gives '5'; use the sanitized full name instead.
        base = re.sub(r"\W+", "_", str(asset.cls or "asset")).strip("_").lower() or "asset"
        if base[0].isdigit():
            base = "a_" + base
    if asset.count == 1:
        return base
    # Naive pluralization: +s, or +es after a final s.
    return base + ("s" if not base.endswith("s") else "es")


def _resolve_props_reference(
    ref: Any,
    asset_descriptors: List[AssetDescriptor],
) -> str:
    """The ``self.<handle>`` expression for a manifest props/surface reference.

    Accepts ``"all_<handle>"``, a handle, a role, or a loosely spelled asset
    name (e.g. "breakfasttray"). Raises ValueError for non-strings (index lists
    are not allowed) and for unmatched references.
    """
    if not isinstance(ref, str):
        raise ValueError(
            f"manifest constraint reference must be a string handle, got "
            f"{type(ref).__name__}: {ref!r}. Indexed lists are not supported — "
            f"reference assets by handle, not by position."
        )
    s = ref.strip()
    if s.startswith("all_"):
        handle = s[4:]
        for a in asset_descriptors:
            if a.handle_name == handle:
                return f"self.{handle}"
        raise ValueError(
            f"manifest constraint references 'all_{handle}' but no asset "
            f"with handle_name={handle!r} is declared. "
            f"Available handles: {[a.handle_name for a in asset_descriptors]}"
        )
    for a in asset_descriptors:
        if a.handle_name == s:
            return f"self.{s}"
    for a in asset_descriptors:
        if a.role == s:
            return f"self.{a.handle_name}"
    # A reference may be spelled differently from the handle ("breakfasttray" vs
    # "breakfast_tray"). Uses the same matcher as resolve_handle_reference and
    # _role_for_ref so the resolvers agree.
    from robocommons.core.compiler.constraint_templates import match_asset_instance
    a, index = match_asset_instance(s, asset_descriptors)
    if a is not None:
        suffix = f"[{index}]" if index is not None else ""
        return f"self.{a.handle_name}{suffix}"
    raise ValueError(
        f"manifest constraint reference {ref!r} doesn't match any asset "
        f"handle or role. Available: handles="
        f"{[a.handle_name for a in asset_descriptors]}, roles="
        f"{[a.role for a in asset_descriptors if a.role]}"
    )


# ─── TaskRequest ────────────────────────────────────────────────────────────



# Mixins imported after the helpers above, which they use.
from robocommons.core.intake.expander_constraints import (  # noqa: E402
    _ConstraintExpansionMixin,
)
from robocommons.core.intake.expander_provisioning import (  # noqa: E402
    _ProvisioningMixin,
)

@dataclass(frozen=True)
class TaskRequest:
    """A user's task request: the text and the declarations parsed from it.

    The interpreter model parses the text against the domain manifest into
    goal, initial-state and invariant declarations and passes them to
    ``_compile_task_ir_handler`` in :mod:`robocommons.tools.task_tools`,
    which builds this. With no ``goal_decls``, :meth:`ManifestExpander.expand`
    returns a domain-only plan: assets and invariants, no goals.
    """

    natural_language: str
    """The user's task description."""

    goal_decls: tuple = ()
    """Goal :class:`ConstraintDecl`s parsed from the text. Empty means the
    text is not interpreted yet."""

    init_decls: tuple = ()
    """Declarations for the starting arrangement, the "given that" or
    "starting from" part of the text. Same shape as ``goal_decls``. They
    only build the initial scene (``stage="initial"`` layout ops) and are
    never checked."""

    invariant_decls: tuple = ()
    """Conditions the request says must hold throughout the episode. Kept
    apart from ``goal_decls`` so "keep" and "never" are checked every step,
    not only at the end."""

    user_id: Optional[str] = None
    """Optional user identifier."""

    metadata: Dict[str, Any] = field(default_factory=dict)
    """Free-form metadata, such as ``init_decls_parse_error``, which
    ``expand`` copies into the plan."""


# ─── Expander ────────────────────────────────────────────────────────────────


class ManifestExpander(_ProvisioningMixin, _ConstraintExpansionMixin):
    """Turns a DomainManifest and a TaskRequest into a TaskPlan. Holds no
    state."""

    def expand(
        self,
        manifest: DeveloperManifest,
        *,
        task_request: Optional["TaskRequest"] = None,
    ) -> TaskPlan:
        """Build the TaskPlan for ``manifest`` and ``task_request``.

        Goals are ``task_request.goal_decls`` plus any goal kinds listed
        under the manifest's ``constraints``. Without ``task_request`` the
        manifest's ``intent`` (else its description) is the request text.
        Steps:

          1. Expand assets into descriptors with handle names.
          2. Split manifest constraints into goals and invariants.
          3. Provision assets the declarations name (instance suffixes,
             property assignments, scene fixtures, labelled sequences),
             then render goal and invariant predicates.
          4. Size assets for grouping and ``count`` params.
          5. Pick the goal-state strategy, the task name and the language
             instruction.

        A plan with goals is checked with :meth:`TaskPlan.validate`. A plan
        without goals is a domain-only preview and is not checked.

        Raises:
            ValueError: an unknown invariant kind, a missing required field,
                an unresolvable reference, a duplicate asset handle, or a
                spatial goal with strategy ``"none"``.
        """
        if task_request is None:
            task_request = TaskRequest(
                natural_language=str(manifest.metadata.get(
                    "legacy_intent", manifest.description or "Task in {}".format(manifest.domain),
                )),
                goal_decls=(),
            )

        # ── 1. Asset descriptors ──────────────────────────────────────────
        asset_descs = self._expand_assets(manifest.assets)

        # ── 2. Invariants (from DomainManifest.constraints) ───────────────
        # Goal kinds listed under constraints go to the goals.
        goal_decls_from_legacy, invariant_decls = self._route_decls(
            goals=(),
            constraints=manifest.constraints,
        )
        task_invariant_decls = tuple(
            getattr(task_request, "invariant_decls", ()) or ())

        # ── 3. Goal predicates (from TaskRequest) ─────────────────────────
        all_goal_decls = tuple(task_request.goal_decls) + tuple(goal_decls_from_legacy)
        init_decls = tuple(getattr(task_request, "init_decls", ()) or ())
        # Provision referenced assets before rendering constraints. Instance
        # suffixes ('<handle>_k') go first, or the scene-fixture provisioner
        # would bind them to preset bodies that do not exist.
        self._provision_for_instance_suffixes(
            asset_descs, tuple(all_goal_decls) + init_decls
            + task_invariant_decls)
        self._provision_for_property_assignments(
            asset_descs, tuple(all_goal_decls) + init_decls
            + task_invariant_decls)
        self._provision_for_scene_fixtures(
            asset_descs, tuple(all_goal_decls) + init_decls
            + task_invariant_decls, manifest)
        # Must run before _expand_constraints: the reads check renders from the
        # labels this stamps onto the decls.
        self._provision_for_labeled_sequence(
            asset_descs, task_request.natural_language,
            tuple(all_goal_decls) + tuple(invariant_decls)
            + task_invariant_decls,
        )
        goal_predicates = self._expand_constraints(all_goal_decls, asset_descs)
        invariant_predicates = self._expand_invariants(
            tuple(invariant_decls) + task_invariant_decls, asset_descs,
        )

        # ── 3.5 Intent-driven provisioning ────────────────────────────────
        # A grouping task needs several instances per group value, or one
        # object per value is not a pile.
        self._provision_for_grouping(
            asset_descs, tuple(goal_predicates) + tuple(invariant_predicates),
        )
        # params.count ("two eggs") sizes the asset, in goal and init decls alike.
        self._provision_for_cardinality(
            asset_descs, tuple(all_goal_decls) + init_decls
            + task_invariant_decls)

        # A goal relation also stated as a premise is an already-satisfied subgoal.
        def _decl_key(d):
            params = {
                k: v for k, v in (getattr(d, "params", None) or {}).items()
                if k != "novel"
            }
            return getattr(d, "kind", ""), params

        init_keys = [_decl_key(d) for d in init_decls]
        subgoals_satisfied = [
            i for i, d in enumerate(all_goal_decls)
            if _decl_key(d) in init_keys
        ]

        # ── 4. Goal-state strategy (from goal predicates only) ────────────
        goal_spec = self._resolve_goal_state(
            goal_predicates,
            override=manifest.goal_state_strategy,
            manifest_intent=task_request.natural_language,
        )

        # ── 5. Task name + language instruction ───────────────────────────
        intent_for_naming = task_request.natural_language or manifest.description
        language_instr = _intent_to_language_instruction(intent_for_naming)
        task_name = _intent_to_task_name(language_instr, manifest.domain)

        plan = TaskPlan(
            schema_version="2",
            task_name=task_name,
            domain=manifest.domain,
            intent=intent_for_naming,
            language_instruction=language_instr,
            assets=asset_descs,
            predicates=goal_predicates,
            invariant_predicates=invariant_predicates,
            goal_state=goal_spec,
            initial_state=InitialStateSpec(
                subgoals_satisfied=subgoals_satisfied),
            metadata={**dict(manifest.metadata), "task_request": {
                "natural_language": task_request.natural_language,
                "goal_decls_count": len(task_request.goal_decls),
            }, **({"init_decls_parse_error": (
                (getattr(task_request, "metadata", None) or {})
                .get("init_decls_parse_error"))}
                if (getattr(task_request, "metadata", None) or {})
                .get("init_decls_parse_error") else {}),
            **({"init_decls": tuple(
                {"kind": str(getattr(d, "kind", "") or ""),
                 "params": dict(getattr(d, "params", None) or {})}
                for d in init_decls)} if init_decls else {})},
        )
        # A domain-only preview (no goals yet) is validated after interpretation.
        if goal_predicates:
            plan.validate()
        return plan

    def _route_decls(
        self,
        *,
        goals: tuple,
        constraints: tuple,
    ) -> tuple:
        """Split declarations into (goal_decls, invariant_decls).

        ``goals`` entries stay goals; an invariant kind there raises ValueError.
        ``constraints`` entries split by vocabulary; unknown kinds go to the
        invariants, whose lookup raises later.
        """
        from robocommons.core.compiler.constraint_templates import list_kinds as list_goal_kinds
        from robocommons.core.compiler.invariant_templates import is_invariant_kind

        goal_kinds = set(list_goal_kinds())
        goal_out: List = []
        invariant_out: List = []

        for decl in goals:
            if decl.kind in goal_kinds:
                goal_out.append(decl)
            elif is_invariant_kind(decl.kind):
                raise ValueError(
                    f"manifest.goals[{decl.kind!r}] is registered as an "
                    f"INVARIANT, not a goal predicate. Move it under "
                    f"``constraints:`` (invariants checked each step)."
                )
            else:
                # The vocabulary lookup raises later with a better message.
                goal_out.append(decl)

        for decl in constraints:
            if is_invariant_kind(decl.kind):
                invariant_out.append(decl)
            elif decl.kind in goal_kinds:
                goal_out.append(decl)  # manifests may list goals here
            else:
                # An unknown kind in a hand-written manifest is a typo; let the
                # invariant lookup raise.
                invariant_out.append(decl)

        return tuple(goal_out), tuple(invariant_out)

    def _expand_invariants(
        self,
        decls: tuple,
        asset_descs: List[AssetDescriptor],
    ) -> List[PredicateDescriptor]:
        """Render invariant declarations as PredicateDescriptors (``inv_<kind>``).

        Unknown kinds marked ``novel`` and scoped invariants are left for the
        author to implement. Raises ValueError for missing fields or a template
        need (support surface, robot handle) the scene cannot meet.
        """
        import string

        from robocommons.core.framework import gripper_fragments
        from robocommons.core.compiler.constraint_templates import SpatialClass
        from robocommons.core.compiler.invariant_templates import (
            get_invariant_template, list_invariant_kinds)

        out: List[PredicateDescriptor] = []
        for decl in decls:
            try:
                template = get_invariant_template(decl.kind)
            except ValueError:
                if (decl.params or {}).get("novel") is not True:
                    raise
                template = None
            # An always-on template would strengthen a scoped constraint; leave it to the author.
            if template is None or decl.params.get("scope", "throughout") != "throughout":
                out.append(PredicateDescriptor(
                    name=f"inv_{decl.kind}",
                    kind=decl.kind,
                    spatial_class=SpatialClass.NONE,
                    references=[v for k, v in decl.params.items()
                                if isinstance(v, str) and k != "scope"],
                    rendered_code=(
                        f"    # NOVEL episode invariant {decl.kind!r}. The "
                        f"author must measure it within its declared scope "
                        f"and latch violations only while active.\n"
                        f"    # intent params: {dict(decl.params)!r}\n"
                    ),
                    goal_invariant=(f"{decl.params.get('scope', 'throughout')}: "
                                    f"{decl.kind}({dict(decl.params)!r})"),
                    params=dict(decl.params),
                ))
                continue

            missing = [
                f for f in template.required_fields if f not in decl.params
            ]
            if missing:
                raise ValueError(
                    f"manifest invariant {decl.kind!r} missing required "
                    f"fields: {missing}. Template requires: "
                    f"{template.required_fields}"
                )

            references: List[str] = []
            resolved: Dict[str, Any] = {}
            for k, v in decl.params.items():
                if isinstance(v, str):
                    with suppress(ValueError):
                        ref = _resolve_props_reference(v, asset_descs)
                        resolved[f"{k}_ref"] = ref
                        resolved[k] = v
                        references.append(v)
                        continue
                resolved[k] = v

            # The support surface comes from a declared role; there is no default
            # handle (``self.table`` would not exist on most frameworks).
            _surface_handle = None
            for _a in asset_descs:
                if getattr(_a, "role", None) in ("support_surface", "surface"):
                    _surface_handle = f"self.{_a.handle_name}"
                    break
            _needs = {f for _, f, _, _
                      in string.Formatter().parse(template.check_template) if f}
            if _surface_handle is None and (
                    _needs & {"surface_ref", "container_ref"}) - set(resolved):
                raise ValueError(
                    f"invariant {decl.kind!r} needs a support surface; no "
                    f"asset declares one. Give ``role: support_surface`` to "
                    f"one of {sorted(a.handle_name for a in asset_descs)}, or "
                    f"pass surface_ref on the constraint."
                )
            _grip = gripper_fragments()
            if _grip is None and "gripper_sides" in _needs:
                _ok = sorted(k for k in list_invariant_kinds()
                             if "{gripper_sides}"
                             not in get_invariant_template(k).check_template)
                # Keep under 200 chars: error_summary truncates phase errors there.
                raise ValueError(
                    f"{decl.kind!r} needs a robot handle; this framework "
                    f"declares none. Declare gripper_handles(), or use: "
                    f"{', '.join(_ok)}."
                )
            _grip = _grip or {}
            invariant_defaults = {
                "tolerance": 0.15,
                "z_floor": 0.0,
                "max": 1,
                "min_meters": 0.1,
                "surface_ref": resolved.get("surface_ref", _surface_handle),
                "container_ref": resolved.get("container_ref", _surface_handle),
                "props_ref": resolved.get("props_ref", "[]"),
                "gripper_sides": _grip.get("sides", ""),
                "gripper_pose": _grip.get("pose", ""),
                "when_not_grasping_check": (
                    _grip.get("holding", "False")
                    if str(resolved.get("when_not_grasping", "true")).lower() in ("true", "1")
                    else "False"
                ),
            }
            params = {**invariant_defaults, **resolved}
            if decl.kind == "no_drop" and "z_floor" not in resolved and _surface_handle:
                # A floor at world z = 0 never fires on a tabletop; default to 5 cm
                # below the support surface's top, so falling off it fails.
                params["z_floor"] = f"float(_world_aabb({_surface_handle})[1][2]) - 0.05"
            try:
                rendered = template.check_template.format(**params)
            except KeyError as exc:
                raise ValueError(
                    f"invariant template {template.kind!r} missing placeholder "
                    f"{exc}. Resolved params: {sorted(params.keys())}"
                ) from exc

            out.append(PredicateDescriptor(
                name=f"inv_{decl.kind}",
                kind=decl.kind,
                spatial_class=SpatialClass.NONE,
                references=references,
                rendered_code=rendered,
                goal_invariant=template.description,
                params=dict(decl.params),
            ))
        return out

    def _expand_assets(self, asset_specs: tuple) -> List[AssetDescriptor]:
        out: List[AssetDescriptor] = []
        seen_handles: Set[str] = set()
        seen_classes: Set[str] = set()
        for spec in asset_specs:
            if spec.cls in seen_classes:
                raise ValueError(
                    f"manifest declares asset class {spec.cls!r} twice — "
                    f"merge the entries (raise ``count:`` instead)."
                )
            seen_classes.add(spec.cls)
            handle = _handle_name_for(spec)
            if handle in seen_handles:
                # e.g. ColoredCube and SemanticCube both give "cube".
                handle = _handle_name_for(spec, full=True)
            if handle in seen_handles:
                raise ValueError(
                    f"manifest has duplicate asset handle_name {handle!r} "
                    f"even after full-class-name fallback — two AssetSpecs "
                    f"declare the same class. Merge them (raise count=) or "
                    f"differentiate the class names."
                )
            seen_handles.add(handle)
            role = spec.role or handle
            out.append(AssetDescriptor(
                cls=spec.cls,
                count=spec.count,
                properties=dict(spec.properties),
                role=role,
                handle_name=handle,
                container_attr=(handle if spec.count > 1 else ""),
            ))
        return out



__all__ = ["ManifestExpander", "TaskRequest"]
