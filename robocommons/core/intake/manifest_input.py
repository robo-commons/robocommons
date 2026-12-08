"""The domain manifest: the YAML file a developer writes to define a domain.

A manifest lists the asset classes a domain offers and the rules every task
in it keeps. :class:`ManifestExpander` combines it with a task request into
a TaskPlan.

Minimal example::

    domain: pile_sorting
    intent: "Sort cubes into color-separated bunches"
    assets:
      - class: ColoredCube
        count: 6
        properties: { color: [red, red, red, blue, blue, blue] }
      - class: Table
        role: support_surface
    constraints:
      - on_surface: { props: all_cubes, surface: table }
      - groups_compact: { partition_by: color }
      - groups_separated: { partition_by: color }
      - released: { props: all_cubes }

Each constraint key is a goal kind from
:mod:`robocommons.core.compiler.constraint_templates` or an invariant kind from
:mod:`robocommons.core.compiler.invariant_templates`; an unknown kind raises during
expansion. Goal kinds listed under ``constraints``, as here, become the
task's goals, and ``intent`` is the default request text.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional


_DOMAIN_RE = re.compile(r"^[a-z][a-z0-9_]*$")


@dataclass(frozen=True)
class AssetSpec:
    """One asset entry in the manifest.

    ``cls`` (``class`` in YAML) is a Prop class name, e.g. ``ColoredCube`` or
    ``Table``, and must be in the asset registry before expansion.
    """

    cls: str
    count: int = 1
    properties: Dict[str, Any] = field(default_factory=dict)
    role: Optional[str] = None
    """Optional role, e.g. ``support_surface`` or ``goal_container``. Without
    one the expander uses the handle name (``cubes``, ``table``)."""

    def __post_init__(self):
        if not self.cls or not isinstance(self.cls, str):
            object.__setattr__(self, "cls", str(self.cls or ""))
        if self.count < 1:
            raise ValueError(
                f"AssetSpec(cls={self.cls!r}) count must be >= 1, got {self.count}"
            )


@dataclass(frozen=True)
class ConstraintDecl:
    """One constraint from the manifest.

    ``kind`` is a registered goal or invariant kind. ``params`` holds its
    fields, e.g. ``{"props": "all_cubes", "surface": "table"}``; the
    expander checks them against the kind's required fields.
    """

    kind: str
    params: Dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class DomainManifest:
    """A domain: the assets it offers and the invariants every task keeps.

    Task goals are not part of it. They come from the user's request, which
    the task interpreter stage
    (:mod:`robocommons.authoring.stages.task_interpreter`) turns into goal
    declarations for :class:`ManifestExpander`.

    Example::

        domain: kitchen
        description: "Standard kitchen workspace with cooking surfaces"

        assets:
          - class: Stove
          - class: Pot
          - class: Refrigerator
          - class: Table
            role: support_surface

        constraints:
          - no_collision:    { actor: gripper, target: stove }
          - max_count_on:    { container: stove, max: 1 }
          - gripper_clearance: { from_prop: stove, min_meters: 0.05 }
          - no_drop:         { prop: pot }

    ``DeveloperManifest`` is another name for this class.
    """

    domain: str
    """Lowercase domain id matching ``[a-z][a-z0-9_]*``."""

    description: str = ""
    """One-paragraph description of the domain. The expander falls back to
    it when the request has no text."""

    assets: tuple = ()
    """Every :class:`AssetSpec` the domain offers; a task may use any
    subset."""

    constraints: tuple = ()
    """:class:`ConstraintDecl` rules every task in the domain keeps. The
    generated task checks invariants on reset and every step, and any
    violation fails the episode (see :mod:`invariant_templates`)."""

    goal_state_strategy: Optional[str] = None
    """Forces the goal-state strategy for this domain's tasks:
    ``"on_reset_stage"`` or ``"set_goal_state"``. With ``None`` the expander
    uses ``on_reset_stage`` when a goal needs a goal scene, else ``"none"``."""

    preset: Optional[str] = None
    """Scene-setup preset: the YAML that spawns the work surface, fixtures
    and robot (e.g. ``"bimanual_setup"`` or ``"kitchen/counter_workspace"``).
    The SceneCompiler resolves it to an absolute path
    (``TaskSpec.preset_path``). Also copied to ``metadata['preset']`` for the
    hydration loader. ``None`` keeps the env class's ``_PRESET_PATH``."""

    metadata: Dict[str, Any] = field(default_factory=dict)
    """Free-form metadata (author, version, references), plus the
    passthrough keys :meth:`from_dict` copies in."""

    # ─── Validation ───────────────────────────────────────────────────────

    def __post_init__(self):
        if not _DOMAIN_RE.match(self.domain or ""):
            raise ValueError(
                f"DomainManifest.domain must match [a-z][a-z0-9_]*, "
                f"got {self.domain!r}"
            )
        if not self.assets:
            raise ValueError(
                "DomainManifest.assets must have ≥ 1 entry. A domain with "
                "no assets defines no scene — what would the robot interact with?"
            )
        # Constraints are optional: tasks still get their own goal predicates.
        if self.goal_state_strategy not in (None, "on_reset_stage", "set_goal_state"):
            raise ValueError(
                f"DomainManifest.goal_state_strategy must be one of "
                f"{{None, 'on_reset_stage', 'set_goal_state'}}, "
                f"got {self.goal_state_strategy!r}"
            )

    # ─── YAML I/O ─────────────────────────────────────────────────────────

    @classmethod
    def from_yaml(cls, path: Path) -> "DeveloperManifest":
        """Parse and validate a YAML manifest file. Raises
        ``FileNotFoundError`` on a missing path, ``ValueError`` on malformed
        input."""
        from robocommons.domains.manifest.loader import read_manifest_yaml
        path = Path(path).expanduser().resolve()
        manifest = cls.from_dict(read_manifest_yaml(path))
        # The bundle's repro block names this file.
        manifest.metadata["manifest_source"] = str(path)
        return manifest

    # Copied verbatim into metadata, so one YAML file serves both this class
    # and the hydration loader (robocommons.domains.manifest).
    _PASSTHROUGH_KEYS = (
        "display_name", "preset", "available_presets",
        "goal_condition_extensions", "asset_capability_extensions",
        "workspace", "view", "utility_modules", "predicates_module",
        "reference_corpus", "success_guidance_map", "constraints_nl",
        "task_categories", "structure_types", "category_guidance",
        # Target framework ("module:Class" or a registered name); the CLI
        # activates it before orchestration.
        "framework",
        # Robot name in the framework's own vocabulary (instantiate_env(robot=)).
        "robot",
        # Keep only interactables (build_preset_env_kwargs(prune_native_clutter=)).
        "prune_native_clutter",
        # robot_pose pins the mount (adapters may reject it); landmarks and
        # view feed the camera resolver.
        "robot_pose", "robot_config", "landmarks",
    )

    # Constraint entries with any of these keys are domain rules for the
    # hydration layer, not ConstraintDecls; their vocabulary (e.g.
    # ``support_count``) is unknown to the expander, which would raise.
    _DOMAIN_RULE_MARKER_KEYS = frozenset(
        {"requires", "forbids", "allows", "when"}
    )

    @classmethod
    def from_dict(cls, raw: Dict[str, Any]) -> "DeveloperManifest":
        """Parse and validate a loaded manifest dict.

        Accepts ``domain:`` or ``name:``. Each constraint is either a
        ``{kind: params}`` entry, which becomes a :class:`ConstraintDecl`, or
        a domain rule with ``requires``/``forbids``/``allows``/``when`` keys,
        which goes to ``metadata["domain_rules"]`` unchanged. The passthrough
        keys (``workspace``, ``view``, ``preset``, ``framework`` and others)
        are copied into ``metadata`` under their own names.
        """
        # Validated by the same schema as the other loader; this class is just
        # the expander's immutable view.
        from robocommons.domains.manifest.schema import DomainManifest as ManifestSchema
        raw = ManifestSchema.model_validate(raw).model_dump(by_alias=True, exclude_unset=True)
        # Unknown per-asset keys (e.g. ``variants``) go into properties.
        raw_assets = raw["assets"]
        _known_asset_keys = {"class", "cls", "count", "properties", "role"}
        assets = tuple(
            AssetSpec(
                cls=a.get("class") or a.get("cls", ""),
                count=int(a.get("count", 1)),
                properties={
                    **dict(a.get("properties", {})),
                    **{k: v for k, v in a.items()
                       if k not in _known_asset_keys},
                },
                role=a.get("role"),
            )
            for a in raw_assets
        )

        # Flat {kind, params} entries become ConstraintDecls; domain-rule
        # entries go to metadata["domain_rules"] verbatim.
        raw_constraints = raw.get("constraints", [])
        flat_entries: List[Any] = []
        domain_rules: List[Dict[str, Any]] = []
        for entry in raw_constraints:
            if (
                isinstance(entry, dict)
                and cls._DOMAIN_RULE_MARKER_KEYS & entry.keys()
            ):
                domain_rules.append(entry)
            else:
                flat_entries.append(entry)
        constraints = [ConstraintDecl(**entry) for entry in flat_entries]

        # ``intent`` and ``goals`` are kept in metadata; ``expand`` uses the
        # intent as the default request text.
        legacy_meta: Dict[str, Any] = {}
        if "intent" in raw:
            legacy_meta["legacy_intent"] = raw["intent"]
        if "goals" in raw:
            legacy_meta["legacy_goals"] = raw["goals"]
        if domain_rules:
            legacy_meta["domain_rules"] = domain_rules
        if raw.get("domain_rules"):
            # Prose rules go under domain_rules_nl when structured rules exist.
            legacy_meta["domain_rules_nl" if domain_rules else "domain_rules"] = raw["domain_rules"]
        for key in cls._PASSTHROUGH_KEYS:
            if key in raw:
                legacy_meta[key] = raw[key]
        merged_meta = {**dict(raw.get("metadata", {})), **legacy_meta}

        return cls(
            domain=str(raw.get("domain") or raw.get("name") or ""),
            description=str(raw.get("description", "")),
            assets=assets,
            constraints=tuple(constraints),
            goal_state_strategy=raw.get("goal_state_strategy"),
            # Also in metadata['preset'] for the hydration loader; both come
            # from raw['preset'] on a frozen instance, so they cannot diverge.
            preset=raw.get("preset"),
            metadata=merged_meta,
        )



# Older name, kept for compatibility.
DeveloperManifest = DomainManifest


__all__ = [
    "AssetSpec", "ConstraintDecl",
    "DomainManifest",
    "DeveloperManifest",   # alias of DomainManifest
]
