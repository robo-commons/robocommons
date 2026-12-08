"""
Pydantic models for a domain's ``manifest.yaml``.

:class:`DomainManifest` is the top level; ``loader.load_manifest`` reads a
file into it. The other models are its parts.
"""
from __future__ import annotations

from typing import Any, Dict, List, Literal, Optional

from pydantic import AliasChoices, BaseModel, Field, field_validator, model_validator

from robocommons.domains.manifest.constraints import Constraint


class AssetSpec(BaseModel):
    """One asset entry: a registered prop class, a scene-native body, or an MJCF file (``xml_path``)."""

    cls: str = Field(
        ...,
        alias="class",
        description="Prop class name registered in RoboEval (e.g., 'ColoredCube', 'Table').",
    )
    role: str = Field(
        default="prop",
        description="Semantic role: 'surface', 'prop', 'target_zone', 'tool', 'container'.",
    )
    properties: Dict[str, Any] = Field(default_factory=dict)
    count: int = Field(
        default=1,
        ge=1,
        description="How many instances of this asset (non-technical count).",
    )
    variants: List[str] = Field(
        default_factory=list,
        description="Optional variant palette (e.g., color list for ColoredCube).",
    )
    xml_path: Optional[str] = Field(
        default=None,
        description=(
            "Optional MJCF path for an UNSEEN asset with no registered Python "
            "class. When set and `class` resolves to no registered prop, "
            "the asset is auto-registered bound to the generic MJCF wrapper "
            "(ModularArticulateObject) — so a novel asset enters as MJCF + this "
            "manifest line, with ZERO hand-written Python. Explicit ./ or ../ paths "
            "are relative to the manifest file. Bare paths are relative to "
            "the active framework's asset root (or absolute); the RoboEval "
            "default resolves against roboeval/envs/xmls/."
        ),
    )
    rest_quat: Optional[List[float]] = Field(
        default=None,
        description="Measured donor root rest orientation [w,x,y,z]; applied at composition. "
                    "Does not identify a semantic up axis or change collision geometry.",
    )

    @field_validator("rest_quat")
    @classmethod
    def _validate_rest_quat(cls, value):
        import math
        if value is not None and (len(value) != 4 or
                not all(math.isfinite(v) for v in value) or
                math.hypot(*value) < 1e-12):
            raise ValueError("rest_quat must contain four finite, nonzero-norm wxyz values")
        return value

    body: Optional[str] = Field(
        default=None,
        description=(
            "Exact scene body a scene-native class binds to when the body is "
            "not named '<class>_<hash>…' ('microwave' -> "
            "'microwaveoven_37bc68…_1_0_0'). The boot never substring-guesses; "
            "this rides the intake properties -> emitted aliases= channel."
        ),
    )

    model_config = {"populate_by_name": True, "extra": "forbid"}

    @field_validator("role")
    @classmethod
    def _validate_role(cls, v: str) -> str:
        v = {"support_surface": "surface", "receptacle": "container"}.get(v, v)
        if not v.strip():
            raise ValueError("asset role must be nonempty")
        return v


class WorkspaceSpec(BaseModel):
    """Workspace bounds in metres: the robot's reachable bench region.

    The bounds depend on the robot mount and table, not on the assets. The
    default (x in [0.30, 0.88], y in [-0.30, 0.30]) is the single-arm bench of
    the blocks domains, so a domain on that bench need not declare it."""

    # A preset-scene domain placing on a measured fixture plane declares
    # `x_range: null` / `y_range: null` for "no box"; omitting the block would
    # give the reference-bench default. None skips the clamp and audit bounds.
    x_range: Optional[List[float]] = Field(
        default_factory=lambda: [0.30, 0.88], min_length=2, max_length=2,
    )
    y_range: Optional[List[float]] = Field(
        default_factory=lambda: [-0.30, 0.30], min_length=2, max_length=2,
    )
    reference_frame: str = Field(default="world")
    support: Optional[str] = Field(
        default=None, min_length=1,
        description="Exact measured support body for a relative reference_frame.",
    )

    model_config = {"extra": "forbid", "allow_inf_nan": False}

    @field_validator("x_range", "y_range")
    @classmethod
    def _validate_range_ordered(cls, v: Optional[List[float]]):
        if v is not None and v[0] >= v[1]:
            raise ValueError(f"range must be (lo, hi) with lo < hi, got {v}")
        return v


class ViewSpec(BaseModel):
    """Camera + face_dir convention for the domain."""

    camera: str = Field(default="front_overhead")
    primary_face_dir: List[float] = Field(default_factory=lambda: [0.0, -1.0, 0.0], min_length=3, max_length=3)

    model_config = {"extra": "forbid"}


class LandmarkSpec(BaseModel):
    """A named regex over MuJoCo geom names that marks a kind of scene landmark.

    For example ``kind="counter_top"`` with
    ``pattern=r"counter_([A-Za-z0-9]+?)_main_group_top_visual$"`` matches
    RoboCasa counter-top geoms such as ``counter_main_group_top_visual``.
    """

    kind: str = Field(..., description="Semantic landmark category (e.g., counter_top, stove_top, sink_basin).")
    pattern: str = Field(..., description="Python regex matched against MuJoCo geom names.")

    model_config = {"extra": "forbid"}


class RobotPoseSpec(BaseModel):
    """Fixed robot base pose: world-frame position in metres and yaw about z in degrees.

    ``core.framework.validate_domain_options`` rejects it when the active
    framework can neither take ``robot_pose`` in ``instantiate_env`` nor
    ``attach_robot``.
    """

    position: List[float] = Field(
        default_factory=lambda: [0.0, 0.0, 0.0], min_length=3, max_length=3,
        description="Robot base xyz in world frame.",
    )
    yaw_deg: float = Field(default=0.0, description="Rotation about z, in degrees.")

    model_config = {"extra": "forbid", "allow_inf_nan": False}


class ConstraintSpec(BaseModel):
    """A constraint-template declaration: a kind from ``core.compiler.constraint_templates`` and its params.

    ``ManifestExpander`` validates and expands it.
    """

    kind: str
    params: Dict[str, Any] = Field(default_factory=dict)
    model_config = {"extra": "forbid"}



class DomainManifest(BaseModel):
    """A domain's ``manifest.yaml``: with the asset registry, all a domain needs.

    Also accepts ``domain:`` for ``name:``, ``cls:`` for an asset's
    ``class:``, and one-key entries (``- on_surface: {...}``) in
    ``constraints`` and ``goals``. Unknown asset keys move into the asset's
    ``properties``.
    """

    name: str = Field(validation_alias=AliasChoices("domain", "name"))
    intent: Optional[str] = None
    goals: List[ConstraintSpec] = Field(default_factory=list)
    goal_state_strategy: Optional[Literal["on_reset_stage", "set_goal_state"]] = None
    description: str = ""
    display_name: Optional[str] = Field(
        default=None,
        description="Human-friendly name. Defaults to title-cased manifest.name.",
    )
    assets: List[AssetSpec]
    # Defaults to the standard single-arm bench; a new domain needs only name + assets.
    workspace: WorkspaceSpec = Field(default_factory=WorkspaceSpec)
    view: ViewSpec = Field(default_factory=ViewSpec)
    constraints: List[Constraint | ConstraintSpec] = Field(default_factory=list)
    constraints_nl: List[str] = Field(
        default_factory=list,
        description="Free-text natural-language constraints. The authoring "
                    "model receives them as declared domain constraints.",
    )
    reference_corpus: List[str] = Field(
        default_factory=list,
        description="Optional task class names to bias cherry-pick toward.",
    )

    # Optional; synthesize_domain_config copies several into DomainConfig.
    preset: Optional[str] = Field(
        default=None,
        description="Optional scene preset identifier (e.g. 'layout7-style4' for RoboCasa, "
                    "or a preset YAML stem such as 'bimanual_setup' for RoboEval). "
                    "None keeps the framework's default scene (RoboEval defaults to 'bimanual_setup').",
    )
    framework: Optional[str] = Field(
        default=None,
        description="The downstream MuJoCo framework this domain targets. A "
                    "registered name ('roboeval') or a 'module:Class' FrameworkDescriptor "
                    "path. None → the default (RoboEval). The orchestration core routes "
                    "env-build / settle / codegen-preamble / asset-roots through it.",
    )
    prune_native_clutter: bool = Field(
        default=False,
        description="Spawn the preset scene with ONLY the task's "
                    "interactables: every FREE-jointed native movable whose name "
                    "matches no task word is deleted from the composed scene "
                    "(fixtures are never touched), and the removed names ride "
                    "episode_spec.scene_modifications.removed_objects so the "
                    "framework's eval consumer reproduces the same pruned scene. "
                    "Default False keeps the framework's natural clutter.",
    )
    available_presets: List[str] = Field(default_factory=list)
    task_categories: List[str] = Field(
        default_factory=lambda: ["spatial", "semantic", "both"],
        description="Top-level task categories the proposer/codegen can choose from.",
    )
    structure_types: List[str] = Field(
        default_factory=lambda: [
            "stack", "grid", "line", "pyramid", "circle", "sorting", "custom",
        ],
        description="Structural arrangements the codegen pipeline supports.",
    )
    goal_condition_extensions: Dict[str, str] = Field(default_factory=dict)
    asset_capability_extensions: Dict[str, str] = Field(default_factory=dict)
    category_guidance: Dict[str, str] = Field(
        default_factory=lambda: {
            "semantic": "semantic",
            "spatial": "spatial",
            "both": "spatial, semantic",
        },
        description="Per-category prose hints injected into proposer prompt.",
    )
    utility_modules: List[str] = Field(
        default_factory=list,
        description="Domain-specific native module discovery pointers, followed "
        "by the active descriptor's common utilities. Not an exhaustive allowlist.",
    )
    domain_rules: Dict[str, str] = Field(default_factory=dict)
    success_guidance_map: Dict[str, Any] = Field(
        default_factory=dict,
        description="Per-category success-guidance dump (rare — defaults to empty + capability-driven).",
    )

    # Optional; intake (core.intake.manifest_input) copies these into task
    # metadata.
    landmarks: List[LandmarkSpec] = Field(
        default_factory=list,
        description="@discovery_rule regex patterns over MuJoCo geom names for landmark auto-extraction.",
    )
    predicates_module: Optional[str] = Field(
        default=None,
        description="Explicit dotted path to the @register_conditional module (e.g., robocommons.domains.blocks.predicates). "
                    "When None, falls back to the convention-based "
                    "`robocommons.domains.<name>.predicates` import path used by _autoimport_predicates_module.",
    )
    robot_pose: Optional[RobotPoseSpec] = Field(
        default=None,
        description="Fixed robot base position/yaw through native reset configuration "
                    "or composed-scene robot attachment. Unsupported adapters reject it. When None, "
                    "the framework/preset placement strategy applies.",
    )
    robot_config: Optional[Dict[str, Any]] = Field(
        default=None,
        description="Native robot constructor parameters supported by the active adapter. "
                    "Explicit values are fixed constraints; omitted values retain defaults.",
    )
    robot: Optional[str] = Field(
        default=None,
        description="The robot embodiment name, in the "
                    "target framework's own vocabulary (e.g. 'PandaOmron' for "
                    "robocasa, 'Franka' for molmo). None → the "
                    "framework's default. Threaded to instantiate_env(robot=) "
                    "only when the descriptor's signature accepts it.",
    )
    metadata: Dict[str, Any] = Field(
        default_factory=dict,
        description="Free-form passthrough block (mirrors the intake dataclass's "
                    "metadata). Framework auto-registration reads framework_env_class/"
                    "framework_task_class/framework_example_roots etc. from here.",
    )

    model_config = {"extra": "forbid"}

    @model_validator(mode="before")
    @classmethod
    def _normalize_vocabulary(cls, raw):
        if not isinstance(raw, dict):
            return raw
        raw = dict(raw)
        if "domain" in raw:
            raw["name"] = raw.pop("domain")
        assets = raw.get("assets")
        if isinstance(assets, list):
            normalized = []
            for item in assets:
                if not isinstance(item, dict):
                    normalized.append(item)
                    continue
                item = dict(item)
                if "cls" in item:
                    item.setdefault("class", item.pop("cls"))
                properties = dict(item.get("properties") or {})
                known = set(AssetSpec.model_fields) | {"class"}
                properties.update({k: item.pop(k) for k in list(item) if k not in known})
                if properties:
                    item["properties"] = properties
                normalized.append(item)
            raw["assets"] = normalized
        for section in ("constraints", "goals"):
            if section not in raw or not isinstance(raw[section], list):
                continue
            declarations = []
            for row in raw[section]:
                if isinstance(row, dict) and not ({"kind", "requires", "forbids", "allows", "when"} & row.keys()):
                    if len(row) != 1:
                        raise ValueError(f"manifest.{section} entry has ambiguous shape")
                    kind, params = next(iter(row.items()))
                    row = {"kind": kind, "params": {} if params is None else params}
                declarations.append(row)
            raw[section] = declarations
        return raw

    @field_validator("name")
    @classmethod
    def _validate_name(cls, v: str) -> str:
        import re
        if not re.fullmatch(r"[a-z][a-z0-9_]*", v):
            raise ValueError(f"domain must match [a-z][a-z0-9_]*, got {v!r}")
        return v

    @field_validator("assets")
    @classmethod
    def _validate_assets_nonempty(cls, v: List[AssetSpec]) -> List[AssetSpec]:
        if not v:
            raise ValueError("manifest must declare at least one asset")
        return v

    def asset_classes(self) -> List[str]:
        """Quick accessor for the bare list of asset class names."""
        return [a.cls for a in self.assets]

    def surfaces(self) -> List[AssetSpec]:
        return [a for a in self.assets if a.role == "surface"]

    def props(self) -> List[AssetSpec]:
        return [a for a in self.assets if a.role == "prop"]
