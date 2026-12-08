"""TaskPlan: the declarative contract for one task.

A TaskPlan lists the assets, the goal predicates whose conjunction is
``_success()``, the invariants that must hold every step, and how the goal
scene is produced. :class:`ManifestExpander` builds it; authoring,
validation and the IR compiler read it. :meth:`TaskPlan.from_dict` reads an
authored plan dict through the same checks.

Each predicate carries a :class:`SpatialClass`. :meth:`TaskPlan.validate`
rejects a plan whose goals depend on poses while its goal-state strategy is
``"none"``: validation could then never test the success check against a
solved scene.

The module also holds helpers that bind scene bodies to plan assets, drop
assets the request does not use, and merge an authored schema onto the
plan.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any, Dict, List

from robocommons.core.compiler.constraint_templates import SpatialClass, canon_ref


# ─── Predicate descriptor ────────────────────────────────────────────────────


@dataclass(frozen=True)
class PredicateDescriptor:
    """One predicate in a TaskPlan, built by the expander from a declaration
    and its template."""

    name: str
    """Unique within the plan; the compiled check method is
    ``_check_<name>()``."""

    kind: str
    """The template kind, e.g. ``"on_surface"``."""

    spatial_class: SpatialClass
    """What the check depends on; see :class:`SpatialClass`."""

    references: List[str] = field(default_factory=list)
    """Asset handles or roles the predicate names. Layout derivation and
    scene minimization use them."""

    rendered_code: str = ""
    """Source of the check method, filled in from the kind's template by
    the expander."""

    goal_invariant: str = ""
    """The goal in plain words, e.g. "all cubes resting on table"."""

    params: Dict[str, Any] = field(default_factory=dict)
    """The declaration's params as written."""


# ─── Goal-state strategy ─────────────────────────────────────────────────────


@dataclass(frozen=True)
class GoalStateSpec:
    """How the goal scene is produced, so validation can test ``_success()``
    on it.

    ``strategy`` is one of:

      - ``"on_reset_stage"``: the reset entrypoint takes a ``stage``
        argument; ``stage="initial"`` places the unsolved scene and
        ``stage="goal"`` the solved one. The expander's default.
      - ``"set_goal_state"``: a separate ``_set_goal_state()`` method moves
        the props to the solved layout.
      - ``"none"``: no goal mechanism. Allowed only when no goal predicate
        depends on poses; :meth:`TaskPlan.validate` checks this.
    """

    strategy: str
    """``"on_reset_stage"``, ``"set_goal_state"`` or ``"none"``."""

    invariants: List[str] = field(default_factory=list)
    """Each goal predicate's ``goal_invariant``. The review gates
    (``hitl_gates``) show them as the goal."""

    description: str = ""
    """One-paragraph description of the goal layout."""


# ─── Initial-state strategy (partial completion) ─────────────────────────────


@dataclass(frozen=True)
class InitialStateSpec:
    """Which goals start already satisfied.

    ``subgoals_satisfied`` holds 0-based indices into ``TaskPlan.predicates``.
    The compiled reset places those predicates' props at their goal pose and
    randomizes the other movable props. Empty (the default) randomizes all
    of them."""

    subgoals_satisfied: List[int] = field(default_factory=list)
    """Indices of goal predicates already satisfied at t=0."""

    description: str = ""
    """One-line summary of the start layout. The expander leaves it empty;
    the review gate builds its own summary."""


# ─── Asset descriptor (expanded from AssetSpec) ──────────────────────────────


@dataclass(frozen=True)
class AssetDescriptor:
    """One asset in a TaskPlan: an :class:`AssetSpec` plus the derived
    ``handle_name`` and ``container_attr``."""

    cls: str
    count: int
    properties: Dict[str, Any]
    role: str
    handle_name: str
    """The env attribute for the asset (``self.cubes``, ``self.table``);
    plural when count > 1."""
    container_attr: str = ""
    """For count > 1, the ``self`` attribute holding the list, e.g.
    ``"cubes"``; same as ``handle_name``. Empty for a single asset."""


# ─── TaskPlan ────────────────────────────────────────────────────────────────


@dataclass(frozen=True)
class TaskPlan:
    """The declarative contract for one task.

    Construction does not validate; the expander and :meth:`from_dict` call
    :meth:`validate`.
    """

    schema_version: str = "2"
    """Schema version; :meth:`validate` accepts only ``"2"``."""

    task_name: str = ""
    """PascalCase class name for the task, e.g. ``"StackRedBlueTask"``. The
    expander derives it from the intent."""

    domain: str = ""
    """Lowercase domain id from the manifest."""

    intent: str = ""
    """The task request text (else the manifest description)."""

    language_instruction: str = ""
    """One-line instruction for the policy, derived from the intent."""

    assets: List[AssetDescriptor] = field(default_factory=list)

    predicates: List[PredicateDescriptor] = field(default_factory=list)
    """Goal predicates, in order; ``_success()`` is their conjunction. Also
    available as :attr:`goal_predicates`."""

    invariant_predicates: List[PredicateDescriptor] = field(default_factory=list)
    """Invariants, run by ``_check_constraints()`` on reset and every step.
    Any violation fails the episode, separately from "task incomplete".
    May be empty."""

    goal_state: GoalStateSpec = field(default_factory=lambda: GoalStateSpec(strategy="none"))
    """How the goal scene is produced."""

    initial_state: InitialStateSpec = field(default_factory=InitialStateSpec)
    """Which goals start satisfied; by default none."""

    metadata: Dict[str, Any] = field(default_factory=dict)
    """The manifest's metadata plus expansion details (``task_request``,
    ``init_decls``). Later stages read keys such as ``preset``,
    ``workspace`` and ``init_decls``."""

    @property
    def goal_predicates(self) -> List[PredicateDescriptor]:
        """Alias for ``predicates``."""
        return self.predicates

    # ─── Validation ──────────────────────────────────────────────────────

    def validate(self) -> None:
        """Check the plan's shape. Raises ``ValueError`` with a remedy.

        Requires schema version ``"2"``; non-empty ``task_name``, ``domain``
        and ``intent``; at least one asset and one goal predicate; unique
        predicate names and asset handles; and a known goal-state strategy.
        If any goal predicate's spatial class is not ``NONE``, the strategy
        must not be ``"none"``.
        """
        # Schema version pin.
        if self.schema_version not in ("2",):
            raise ValueError(
                f"TaskPlan.schema_version={self.schema_version!r} unsupported. "
                f"Only schema_version '2' is supported."
            )

        # Required string fields.
        for fname in ("task_name", "domain", "intent"):
            v = getattr(self, fname)
            if not v or not isinstance(v, str):
                raise ValueError(
                    f"TaskPlan.{fname} must be a non-empty string, got {v!r}"
                )

        # Assets + predicates non-empty.
        if not self.assets:
            raise ValueError("TaskPlan.assets must have ≥ 1 entry")
        if not self.predicates:
            raise ValueError(
                "TaskPlan.predicates must have ≥ 1 entry. Zero-predicate task "
                "is trivially satisfied — did the manifest declare constraints?"
            )

        # goal_state.strategy enum check.
        strat = self.goal_state.strategy
        if strat not in ("on_reset_stage", "set_goal_state", "none"):
            raise ValueError(
                f"TaskPlan.goal_state.strategy={strat!r} must be one of "
                f"{{'on_reset_stage', 'set_goal_state', 'none'}}"
            )

        # ── Spatial predicates need a goal-state strategy ─
        has_spatial_predicate = any(
            p.spatial_class != SpatialClass.NONE for p in self.predicates
        )
        if has_spatial_predicate and strat == "none":
            spatial_kinds = sorted({
                p.kind for p in self.predicates
                if p.spatial_class != SpatialClass.NONE
            })
            raise ValueError(
                f"TaskPlan has predicates with spatial "
                f"dependency ({spatial_kinds}) but goal_state.strategy='none'. "
                f"Remedy: set goal_state.strategy='on_reset_stage' so "
                f"_on_reset(stage='goal') places props in the solved layout, OR "
                f"goal_state.strategy='set_goal_state' to author a separate "
                f"_set_goal_state() method. Without one of these, the system "
                f"cannot produce a goal-state demonstration and Phase 5 "
                f"validation will silently pass on an unsolvable task."
            )

        # Unique predicate names.
        names = [p.name for p in self.predicates]
        if len(set(names)) != len(names):
            dups = {n for n in names if names.count(n) > 1}
            raise ValueError(
                f"TaskPlan.predicates have duplicate names: {sorted(dups)}. "
                f"Each predicate maps to one _check_<name>() method — "
                f"duplicates would collide."
            )

        # Unique asset handles.
        handles = [a.handle_name for a in self.assets]
        if len(set(handles)) != len(handles):
            dups = {h for h in handles if handles.count(h) > 1}
            raise ValueError(
                f"TaskPlan.assets have duplicate handle_names: {sorted(dups)}. "
                f"Each handle becomes a self.<handle> attribute — duplicates "
                f"would shadow."
            )

    # ─── Serialization ───────────────────────────────────────────────────

    @classmethod
    def from_dict(cls, schema: dict) -> "TaskPlan":
        """Build a TaskPlan from its dict form and :meth:`validate` it.

        Raises ``ValueError`` for a malformed schema."""
        from dataclasses import fields
        from robocommons.validation.checks_static import schema_shape_error

        error = schema_shape_error(schema)
        if error:
            raise ValueError(error)
        def record(kind, row):
            return kind(**{f.name: row[f.name] for f in fields(kind) if f.name in row})
        try:
            values = dict(schema)
            values["assets"] = [record(AssetDescriptor, row) for row in schema.get("assets", [])]
            for key in ("predicates", "invariant_predicates"):
                values[key] = [record(PredicateDescriptor, {
                    **row, "spatial_class": SpatialClass(row.get("spatial_class", "none")),
                }) for row in schema.get(key, [])]
            values["goal_state"] = record(GoalStateSpec, schema.get("goal_state") or {})
            values["initial_state"] = record(InitialStateSpec, schema.get("initial_state") or {})
            plan = record(cls, values)
            plan.validate()
            return plan
        except (TypeError, AttributeError, KeyError) as exc:
            raise ValueError(f"invalid authored TaskPlan: {exc}") from exc

    def to_dict(self) -> Dict[str, Any]:
        """Return a JSON-safe dict. Each predicate's :class:`SpatialClass`
        becomes its string value."""
        d = asdict(self)
        # SpatialClass enums become strings so the dict is JSON-safe.
        for list_key in ("predicates", "invariant_predicates"):
            for p in d.get(list_key, []) or []:
                sc = p.get("spatial_class")
                if isinstance(sc, SpatialClass):
                    p["spatial_class"] = sc.value
                elif hasattr(sc, "value"):
                    p["spatial_class"] = sc.value
        return d


def prune_assets(plan: "TaskPlan", keep) -> "TaskPlan":
    """Return a copy of ``plan`` with ``assets`` replaced by ``keep``.

    Returns ``plan`` itself when ``keep`` is empty or drops nothing, so a
    caller can test ``out is plan`` to see whether anything was removed.
    Shared by :func:`minimize_plan_to_intent` and
    ``spec_builder._minimize_plan_to_intent``."""
    import dataclasses
    keep = list(keep)
    if not keep or len(keep) == len(plan.assets):
        return plan
    return dataclasses.replace(plan, assets=keep)


def bind_plan_assets(plan: "TaskPlan", bindings) -> "TaskPlan":
    """Return a copy of ``plan`` with scene body bindings applied.

    ``bindings`` maps an asset name to ``{"body": ..., "scene_fixture": ...}``.
    Raises ``ValueError`` for an unknown asset name or a malformed binding."""
    import dataclasses

    if not bindings:
        return plan
    known = {
        canon_ref(value)
        for asset in plan.assets
        for value in (asset.handle_name, asset.role, asset.cls)
        if value
    }
    unknown = sorted({canon_ref(key) for key in bindings} - known)
    if unknown:
        raise ValueError(f"asset_bindings name unknown plan assets: {unknown}")
    rebound = []
    for asset in plan.assets:
        names = {canon_ref(value) for value in (
            asset.handle_name, asset.role, asset.cls) if value}
        binding = next((bindings[key] for key in bindings
                        if canon_ref(key) in names), None)
        if binding is None:
            rebound.append(asset)
            continue
        if (not isinstance(binding, dict)
                or not isinstance(binding.get("body"), str)
                or not binding["body"].strip()):
            raise ValueError("each asset_binding requires a non-empty body")
        if ("scene_fixture" in binding
                and not isinstance(binding["scene_fixture"], bool)):
            raise ValueError("asset_binding scene_fixture must be boolean")
        properties = {**(asset.properties or {}),
                      "body": binding["body"].strip()}
        if "scene_fixture" in binding:
            if binding["scene_fixture"]:
                properties["scene_fixture"] = True
            else:
                properties.pop("scene_fixture", None)
        rebound.append(dataclasses.replace(asset, properties=properties))
    return dataclasses.replace(plan, assets=rebound)


def _init_decl_refs(plan: "TaskPlan") -> list:
    """String references in ``metadata["init_decls"]`` params.

    Assets named only in the initial state (an apple on a plate with no goal
    predicate) must survive minimization.
    """
    refs: list = []
    for d in (getattr(plan, "metadata", {}) or {}).get("init_decls", ()) or ():
        _params = d.get("params") if isinstance(d, dict) else None
        if isinstance(_params, dict):
            for v in _params.values():
                if isinstance(v, str):
                    refs.append(v)
                elif isinstance(v, (list, tuple)):
                    refs.extend(x for x in v if isinstance(x, str))
    return refs


def minimize_plan_to_intent(plan: "TaskPlan", *, preset_provided=None) -> "TaskPlan":
    """Drop assets the task does not use.

    The expander provisions every asset in the manifest, even when the
    request needs two of sixteen; the extras crowd the workspace until
    placement sampling fails (``PlacementSamplingError: region too dense``).
    An asset is kept if a goal predicate, invariant or initial-state
    declaration names it (matched by role, class or handle via
    :func:`match_asset`), if its count is above 1, if it is preset-provided,
    or if its role is ``surface``. ``preset_provided`` overrides the set of
    preset-provided names, which otherwise comes from the asset registry.

    Returns ``plan`` itself when nothing is dropped; otherwise the copy lists
    the dropped handles in ``metadata["minimized_dropped_assets"]``. The IR
    builder has its own ``_minimize_plan_to_intent``, which needs
    ``derive_layout`` and so fails on plans the IR cannot express; this one
    works for any plan.
    """
    if not getattr(plan, "assets", None):
        return plan
    if preset_provided is None:
        preset_provided = set()
        # Local import: task_ir imports this module.
        from robocommons.core.compiler.task_spec import _is_preset_pattern
        try:
            from robocommons.assets import registry as _ar
            _reg = _ar.get_registry()
            for _nm, _info in (getattr(_reg, "_assets", {}) or {}).items():
                try:
                    _pat = str(_info.api.instantiation_pattern or "")
                except Exception:
                    _pat = ""
                if _is_preset_pattern(_pat):
                    preset_provided.add(canon_ref(_nm))
        except Exception:
            preset_provided = set()
    else:
        preset_provided = {canon_ref(p) for p in preset_provided}
    raw_refs: list = []
    for p in (list(plan.predicates) +
              list(getattr(plan, "invariant_predicates", []) or [])):
        raw_refs.extend(getattr(p, "references", None) or [])
        # Params can name assets missing from references (inside's container);
        # non-asset values simply never match.
        _params = getattr(p, "params", None) or {}
        if isinstance(_params, dict):
            for v in _params.values():
                if isinstance(v, str):
                    raw_refs.append(v)
                elif isinstance(v, (list, tuple)):
                    raw_refs.extend(x for x in v if isinstance(x, str))
    raw_refs.extend(_init_decl_refs(plan))
    raw_refs = [r for r in raw_refs if canon_ref(r)]
    # match_asset also matches multi-word refs ("cracker box" -> YcbCrackerBox).
    from robocommons.core.compiler.constraint_templates import match_asset
    keep = []
    for a in plan.assets:
        keys = {
            canon_ref(getattr(a, "role", "")),
            canon_ref(getattr(a, "cls", "")),
            canon_ref(getattr(a, "handle_name", "")),
        }
        # Keep the support surface even when unnamed; props need something to rest on.
        _is_surface = canon_ref(getattr(a, "role", "")) == "surface"
        if (any(match_asset(r, (a,)) is not None for r in raw_refs)
                or int(getattr(a, "count", 1) or 1) > 1
                or keys & preset_provided
                or _is_surface):
            keep.append(a)
    # Record dropped assets so the session can see and veto them.
    out = prune_assets(plan, keep)
    if out is not plan:
        import dataclasses
        _dropped = [getattr(a, "handle_name", "") or getattr(a, "cls", "")
                    for a in plan.assets if a not in keep]
        out = dataclasses.replace(out, metadata={
            **(getattr(out, "metadata", None) or {}),
            "minimized_dropped_assets": _dropped,
        })
    return out


def _bind_predicate_evidence(authored_predicates, planned_predicates):
    # Keep planned predicates; copy only the session's measured interaction
    # params from the matching authored row.
    by_kind: Dict[str, list] = {}
    for row in authored_predicates:
        by_kind.setdefault(str(row.get("kind") or ""), []).append(row)
    predicates = []
    for row in planned_predicates:
        if not isinstance(row, dict):
            predicates.append(row)
            continue
        kind = str(row.get("kind") or "")
        authored_rows = by_kind.get(kind) or []
        matching = [candidate for candidate in authored_rows
                    if row.get("name") and candidate.get("name") == row["name"]]
        # Match by name; an unnamed row matches only when its kind occurs once on both sides.
        if (not matching and len(authored_rows) == 1
                and sum(isinstance(candidate, dict) and str(candidate.get("kind") or "") == kind
                        for candidate in planned_predicates) == 1 and (
                not row.get("name") or not authored_rows[0].get("name"))):
            matching = authored_rows
        authored_row = matching[0] if len(matching) == 1 else {}
        merged = dict(row)
        params = dict(row.get("params") or {})
        authored_params = authored_row.get("params") or {}
        if isinstance(authored_params, dict):
            for key in ("interaction_required", "affordance_name", "semantic_geom_name",
                        "semantic_point_local"):
                if key in authored_params:
                    params[key] = authored_params[key]
        merged["params"] = params
        predicates.append(merged)
    return predicates


def bind_authored_schema_to_plan(authored: dict, planned: dict) -> dict:
    """Merge an authored schema onto the planned one; the plan's request
    fields win.

    The author owns the code, asset substitutions and framework-specific
    schema extensions. Otherwise the plan's name, intent, predicates,
    invariants and goal and initial state replace the authored ones. In
    session mode (``metadata["authoring_mode"] == "session"``) the author's
    extra predicates are kept too, but the request fields and the planned
    predicates stay. Raises ``ValueError`` for a conflicting
    ``partition_assignment`` or an ill-shaped schema.
    """
    out = dict(authored or {})
    planned = dict(planned or {})

    if (planned.get("metadata") or {}).get("authoring_mode") == "session":
        # Session mode: request fields stay fixed; the session owns the rest.
        from robocommons.validation.checks_static import schema_shape_error
        error = schema_shape_error(out)
        if error:
            raise ValueError(error)
        for key in ("schema_version", "task_name", "domain", "intent", "language_instruction"):
            if key in planned:
                out[key] = planned[key]
        for key in ("predicates", "invariant_predicates"):
            required = planned.get(key) or []
            names = {row["name"] for row in required}
            enriched = _bind_predicate_evidence(out.get(key, []), required)
            out[key] = [*enriched, *(row for row in out.get(key, [])
                                      if row.get("name") not in names)]
        out["metadata"] = {**dict(out.get("metadata") or {}),
                           **{key: value for key, value in (planned.get("metadata") or {}).items()
                              if key != "semantic_evidence"}}
        # An approved interactive choice of pre-completed steps (field 4) is a
        # request field too, including an explicit empty choice.
        approved = (planned.get("metadata") or {}).get("approved_field_edits") or {}
        if "initial_state.subgoals_satisfied" in approved:
            out["initial_state"] = {**dict(out.get("initial_state") or {}),
                                    "subgoals_satisfied": list(approved["initial_state.subgoals_satisfied"])}
        TaskPlan.from_dict(out)  # reject empty or ill-shaped proposals
        return out

    # A conflicting authored partition_assignment is an error, not silently
    # overwritten: validation must judge the assignment the code uses.
    authored_assets = [a for a in out.get("assets", [])
                       if isinstance(a, dict)]
    planned_assets = [a for a in planned.get("assets", [])
                      if isinstance(a, dict)]
    for asset in authored_assets:
        candidates = [row for row in planned_assets
                      if row.get("cls") == asset.get("cls")]
        contract = next((row for row in candidates
                         if asset.get("handle_name")
                         and row.get("handle_name") == asset["handle_name"]),
                        candidates[0] if len(candidates) == 1 else {})
        authored_assignment = (asset.get("properties") or {}).get(
            "partition_assignment")
        planned_assignment = (contract.get("properties") or {}).get(
            "partition_assignment")
        if (authored_assignment is not None
                and planned_assignment is not None
                and authored_assignment != planned_assignment):
            raise ValueError(
                "schema_role_conflict: authored partition_assignment "
                f"{authored_assignment!r} conflicts with planned "
                f"{planned_assignment!r} for {asset.get('cls')!r}; change "
                "the code to realize the plan before validation")
    authored_predicates = [row for row in out.get("predicates", [])
                           if isinstance(row, dict)]
    for key in (
        "schema_version", "task_name", "domain", "intent",
        "language_instruction", "predicates", "invariant_predicates",
        "goal_state", "initial_state",
    ):
        if key in planned:
            out[key] = planned[key]
    out["predicates"] = _bind_predicate_evidence(authored_predicates, out.get("predicates", []))
    out["metadata"] = {
        **dict(out.get("metadata") or {}),
        **{key: value for key, value in (planned.get("metadata") or {}).items()
           if key != "semantic_evidence"},
    }
    plan_assets = [asset for asset in planned_assets if asset.get("cls")]
    assets = []
    for asset in out.get("assets", []):
        merged = dict(asset)
        candidates = [row for row in plan_assets
                      if row.get("cls") == asset.get("cls")]
        contract = next((row for row in candidates
                         if asset.get("handle_name")
                         and row.get("handle_name") == asset["handle_name"]),
                        candidates[0] if len(candidates) == 1 else {})
        if contract:
            merged.update({key: value for key, value in contract.items()
                           if key != "properties"})
            merged["properties"] = {
                **dict(asset.get("properties") or {}),
                **dict(contract.get("properties") or {}),
            }
            # The session's measured body and fixture flag beat the plan's guess.
            for key in ("body", "scene_fixture"):
                if key in (asset.get("properties") or {}):
                    merged["properties"][key] = asset["properties"][key]
        assets.append(merged)
    out["assets"] = assets
    if assets:
        out["assets_used"] = [asset["cls"] for asset in assets
                              if asset.get("cls")]
    return out


__all__ = [
    "PredicateDescriptor",
    "GoalStateSpec",
    "AssetDescriptor",
    "TaskPlan",
    "bind_authored_schema_to_plan",
    "bind_plan_assets",
    "minimize_plan_to_intent",
    "prune_assets",
]
