"""RoboEval's built-in asset catalog.

Registers ColoredCube, SemanticCube, SmallCube, GoalPatch, Table and the
kitchen props (Plate, Mug, Pan, ...) with their dimensions, capabilities and
XML paths. Core holds no framework asset data: ``AssetRegistry`` calls
``RoboEvalDescriptor.register_builtin_assets``, which calls
:func:`seed_roboeval_assets`. Other frameworks register assets through their
own descriptor hook, manifests or unseen-asset registration.

Cube, goal-patch and table dimensions come from ``calibration.json``, read
with the loaders in ``robocommons.assets.registry``; kitchen prop sizes are
inline approximations.
"""
from __future__ import annotations

import logging

from robocommons.assets.types import (
    AssetAPI,
    AssetCapability,
    AssetCategory,
    AssetDimensions,
    AssetInfo,
)
from robocommons.assets.capability_interfaces import KINEMATIC, PLACEABLE_SURFACE
from robocommons import _detect_pkg_root

logger = logging.getLogger(__name__)


def seed_roboeval_assets(registry, *, descriptor=None) -> None:
    """Register RoboEval's built-in assets in ``registry``.

    Called by ``RoboEvalDescriptor.register_builtin_assets``. Skips seeding when
    neither the ``roboeval`` package nor its asset root is available in the
    current environment."""
    import importlib.util as _il_util
    if descriptor is None:
        try:
            from robocommons.core.framework import active_framework
            fw = active_framework()
            if getattr(fw, "name", "") == "roboeval":
                descriptor = fw
        except Exception:
            descriptor = None
    asset_root = None
    if descriptor is not None and callable(getattr(descriptor, "asset_root", None)):
        try:
            asset_root = descriptor.asset_root()
        except Exception:
            asset_root = None
    else:
        _root = _detect_pkg_root("roboeval")
        _cand = _root / "roboeval/envs/xmls" if _root else None
        asset_root = _cand if _cand is not None and _cand.is_dir() else None
    if _il_util.find_spec("roboeval") is None and asset_root is None:
        return
    _seed_all(registry)


def _seed_all(registry):
    """Register the cubes, goal patch and table, then the kitchen props.

    Their dimensions come from ``calibration.json``; an asset missing there logs a
    warning and uses the inline values. Each asset with a native XML also gets
    ``registry._registration_extras[name]["xml_path"]``, which the
    measured-affordance cache keys on.
    """
    from robocommons.assets.registry import load_calibration, _dimensions_from_calibration
    try:
        cal = load_calibration()
    except Exception:
        logger.warning("Failed to load calibration.json; using inline defaults")
        cal = {}

    def _dims(name: str, fallback: AssetDimensions) -> AssetDimensions:
        if name in cal:
            return _dimensions_from_calibration(cal[name])
        logger.warning("Asset %s not in calibration.json; using fallback", name)
        return fallback

    _default_dims = AssetDimensions(
        half_extents=(0.02, 0.02, 0.02),
        full_size=(0.04, 0.04, 0.04),
        base_z=0.97,
        stacking_z_increment=0.04,
        min_spacing=0.05,
    )

    # Locate native XMLs without importing roboeval.
    _root = _detect_pkg_root("roboeval")
    _candidate = _root / "roboeval/envs/xmls" if _root else None
    if _candidate is not None and _candidate.is_dir():
        _xmls = {
            "ColoredCube": str(_candidate / "props/cube/cube.xml"),
            # Per-letter XMLs are generated; letter_cube.xml has the same sites.
            "SemanticCube": str(_candidate / "props/cube/letter_cube.xml"),
            "SmallCube":    str(_candidate / "props/cube/small_cube.xml"),
            # GoalPatch has no XML (built procedurally).
            "Table":        str(_candidate / "props/table/table.xml"),
        }
    else:
        _xmls = {}

    # Same shape as registration._stash_registration_extras, which the affordance cache reads.
    if not hasattr(registry, "_registration_extras"):
        registry._registration_extras = {}
    for _name, _path in _xmls.items():
        registry._registration_extras.setdefault(_name, {})["xml_path"] = _path

    registry._assets["ColoredCube"] = AssetInfo(
        name="ColoredCube",
        class_name="ColoredCube",
        import_path="roboeval.envs.props.items",
        category=AssetCategory.COLORED,
        dimensions=_dims("ColoredCube", _default_dims),
        api=AssetAPI(
            instantiation_pattern="ColoredCube(self._mojo)",
            is_factory_coupled=False,
            # color API is discovered from the class
        ),
        description="Standard 4cm cube with customizable color",
        notes=[
            "Standard 4cm cube with color support",
            "MUST call set_color() after instantiation in both _initialize_env and _on_reset",
            "Colors: 'red', 'blue', 'green', 'yellow', 'purple', 'orange', etc.",
            "Does NOT have semantic labels - don't use is_face_readable()",
            "Use for color-based tasks (e.g., 'stack red on blue')"
        ],
        capabilities={
            AssetCapability.STACKABLE,
            AssetCapability.COLORABLE,
            AssetCapability.GRASPABLE,
            AssetCapability.ROTATABLE,
            # Inherited from KinematicProp; declaring it lists them in <asset_api>.
            KINEMATIC,
        }
    )

    registry._assets["SemanticCube"] = AssetInfo(
        name="SemanticCube",
        class_name="SemanticCube",
        import_path="roboeval.envs.props.semantic_cube",
        category=AssetCategory.SEMANTIC,
        dimensions=_dims("SemanticCube", _default_dims),
        api=AssetAPI(
            instantiation_pattern='SemanticCube(self._mojo, xml_path=str(info["xml"]), labels=info["labels"])',
            is_factory_coupled=True,
            # label API is discovered from the class
        ),
        description="4cm cube with semantic labels (letters/numbers) on each face",
        notes=[
            "MUST use ensure_cubes() from roboeval.utils.cube_factory",
            "Import: from roboeval.utils.cube_factory import ensure_cubes",
            "Usage: letter_info = ensure_cubes('ABCDE') for letters, number_info = ensure_cubes('12345') for numbers — use SEPARATE calls, do NOT mix letters and numbers in one call",
            "Each CHARACTER becomes one cube. '123' = 3 cubes (1,2,3). Do NOT use multi-digit like '12' as a single label.",
            "universe MUST be a literal string, NOT a variable (string.ascii_uppercase is rejected by validator)",
            "SemanticCube does NOT have set_color() — that is ColoredCube only. Do NOT call set_color on SemanticCube.",
            "Returns dict[char, {'xml': Path, 'labels': list}] — iterate: for label, info in cube_info.items()",
            "Instantiate: SemanticCube(self._mojo, xml_path=str(info['xml']), labels=info['labels'])",
            "Has 6 faces with different semantic labels",
            "Use is_face_readable(label, face_dir=..., glyph_dir=...) to check orientation",
            "Use get_orientation_for_face_and_glyph() to compute correct quaternion",
            "Use for spelling words, equations, semantic arrangement tasks",
            "Do NOT use open() or read files directly — all XML paths come from ensure_cubes()"
        ],
        capabilities={
            AssetCapability.STACKABLE,
            AssetCapability.READABLE_LABELS,
            AssetCapability.GRASPABLE,
            AssetCapability.ROTATABLE,
            KINEMATIC,  # inherited from KinematicProp
        }
    )

    registry._assets["SmallCube"] = AssetInfo(
        name="SmallCube",
        class_name="SmallCube",
        import_path="roboeval.envs.props.items",
        category=AssetCategory.GEOMETRIC,
        dimensions=_dims("SmallCube", AssetDimensions(
            half_extents=(0.01, 0.01, 0.01),
            full_size=(0.02, 0.02, 0.02),
            base_z=0.96,
            stacking_z_increment=0.02,
            min_spacing=0.03,
            workspace_x=(0.38, 0.72),
            workspace_y=(-0.28, 0.28),
        )),
        api=AssetAPI(
            instantiation_pattern="SmallCube(self._mojo)",
            is_factory_coupled=False
        ),
        description="Small 2cm geometric cube (half size of standard)",
        notes=[
            "DEPRECATED: Not recommended for task generation",
            "Too small for reliable grasping",
            "Use ColoredCube instead",
            "Does NOT have semantic labels - don't use is_face_readable()",
            "Does NOT have color API"
        ],
        deprecated=True,
        capabilities={
            AssetCapability.STACKABLE,
            AssetCapability.GRASPABLE,
            AssetCapability.ROTATABLE,
            KINEMATIC,  # inherited from KinematicProp
        }
    )

    registry._assets["GoalPatch"] = AssetInfo(
        name="GoalPatch",
        class_name="GoalPatch",
        import_path="roboeval.envs.props.items",
        category=AssetCategory.GEOMETRIC,
        dimensions=_dims("GoalPatch", AssetDimensions(
            half_extents=(0.05, 0.05, 0.001),
            full_size=(0.10, 0.10, 0.002),
            base_z=0.951,
            stacking_z_increment=0.0,
            min_spacing=0.15,
            workspace_x=(0.35, 0.75),
            workspace_y=(-0.30, 0.30),
        )),
        api=AssetAPI(
            instantiation_pattern="GoalPatch(self._mojo, color='green', size=(0.1, 0.1), name='target')",
            is_factory_coupled=False,
            has_set_pose=True,  # It has set_position via body
            has_is_colliding=True
        ),
        description="Flat colored patch on table to mark target zones",
        notes=[
            "Use for 'push to target' or 'place on target' tasks",
            "Instantiate with: GoalPatch(self._mojo, color='green', size=(width, depth), name='target')",
            "Use self.target.set_position(pos) to move it",
            "Use self.target.is_colliding(obj) to check success",
            "Does NOT have physics (objects slide over it)"
        ],
        capabilities={
            AssetCapability.TARGET_ZONE
        }
    )

    registry._assets["Table"] = AssetInfo(
        name="Table",
        class_name="Table",
        import_path="roboeval.envs.props.tables",
        category=AssetCategory.FURNITURE,
        dimensions=_dims("Table", AssetDimensions(
            half_extents=(0.40, 0.30, 0.475),
            full_size=(0.80, 0.60, 0.95),
            base_z=0.0,
            stacking_z_increment=0.0,
            min_spacing=0.0,
            workspace_x=(0.35, 0.75),
            workspace_y=(-0.30, 0.30),
        )),
        api=AssetAPI(
            instantiation_pattern="self._preset.get_props(Table)[0]  # From bimanual_setup.yaml",
            is_factory_coupled=False
        ),
        description="Table surface for placing objects",
        notes=[
            "Already instantiated in bimanual_setup.yaml preset",
            "Surface is at Z ~ 0.95m",
            "body.get_position() returns CENTER, not surface",
            "Use for collision checking (cube.is_colliding(self.table))"
        ],
        capabilities={
            # Table.surface_z satisfies it; declaring it lists surface_z in <asset_api>.
            PLACEABLE_SURFACE,
        },
    )

    _seed_kitchen(registry)

def _seed_kitchen(registry) -> None:
    """Register the kitchen Prop classes in ``registry``.

    Done here, not by a domain import side effect, so they land in the same
    registry singleton that hydration reads. Articulation and cavities are
    measured, so only basic manipulation caps are declared.
    """
    from robocommons.assets.types import AssetCapability

    _CAP = {
        "graspable": AssetCapability.GRASPABLE,
        "stackable": AssetCapability.STACKABLE,
        "placeable": AssetCapability.GRASPABLE,
        "containable": AssetCapability.GRASPABLE,
    }
    # (class_name, xml_rel, approximate_size, declared_caps, description)
    _defs = [
        ("Plate", "props/plate/plate.xml", (0.20, 0.20, 0.02),
         {"stackable", "placeable"}, "Flat circular plate for placing food"),
        ("Mug", "props/mug/mug.xml", (0.08, 0.10, 0.10),
         {"graspable", "containable"}, "Cylindrical mug with handle"),
        ("Pan", "props/pan/pan.xml", (0.28, 0.45, 0.06),
         {"graspable", "containable"}, "Flat frying pan with handle"),
        ("Pot", "props/saucepan/saucepan.xml", (0.20, 0.35, 0.12),
         {"graspable", "containable"}, "Deep saucepan with handle"),
        ("Spatula", "props/spatula/spatula.xml", (0.04, 0.30, 0.02),
         {"graspable"}, "Flat spatula"),
        ("Fork", "props/cutlery/fork/fork.xml", (0.02, 0.18, 0.01),
         {"graspable", "placeable"}, "Dining fork"),
        ("Knife", "props/cutlery/knife/knife.xml", (0.02, 0.20, 0.01),
         {"graspable", "placeable"}, "Dining knife"),
        ("Spoon", "props/cutlery/spoon/spoon.xml", (0.03, 0.18, 0.02),
         {"graspable", "placeable"}, "Dining spoon"),
        ("Apple", "props/apple/apple.xml", (0.07, 0.07, 0.07),
         {"graspable"}, "Round apple, small graspable food item"),
        # No declared surface cap: the tray's surface relation is measured.
        ("BreakfastTray", "props/breakfast_tray/wood_tray.xml", (0.34, 0.44, 0.04),
         set(), "Flat breakfast tray surface for place-setting (place things ON it)"),
        # Cavities and joints are measured, so no caps are declared.
        ("Bin", "props/bin/bin.xml", (0.235, 0.235, 0.17),
         set(), "Small open-top hollow bin (interior cavity auto-discovered)"),
        ("Microwave", "partnet/microwave/mobility.xml", (0.44, 0.40, 0.30),
         set(), "Articulated microwave (joints + cavity auto-discovered)"),
        ("Toaster", "partnet/toaster/mobility.xml", (0.19, 0.19, 0.18),
         set(), "Small articulated toaster (joints auto-discovered)"),
    ]
    # Kitchen classes live in either props module; probe both when roboeval is installed.
    import importlib as _il
    import importlib.util as _il_util
    _PROPS_MODULES = ("roboeval.envs.props.kitchen_items", "roboeval.envs.props.items")

    def _resolve_module(cls: str) -> str:
        if _il_util.find_spec("roboeval") is None:
            return ""
        for _m in _PROPS_MODULES:
            try:
                if hasattr(_il.import_module(_m), cls):
                    return _m
            except Exception:
                continue
        return _PROPS_MODULES[0]

    native_root = _detect_pkg_root("roboeval")
    xml_root = native_root / "roboeval/envs/xmls" if native_root else None
    for class_name, xml_rel, size, caps_str, desc in _defs:
        if class_name in registry._assets:
            continue
        import_path = _resolve_module(class_name)
        half = (size[0] / 2.0, size[1] / 2.0, size[2] / 2.0)
        caps = {_CAP[c] for c in caps_str if c in _CAP}
        notes = ([f"Kitchen domain asset — import from {import_path}", f"XML: {xml_rel}"]
                 if import_path else [f"Kitchen domain asset — XML: {xml_rel}"])
        registry._assets[class_name] = AssetInfo(
            name=class_name,
            class_name=class_name,
            import_path=import_path,
            category=AssetCategory.FURNITURE,
            dimensions=AssetDimensions(
                half_extents=half,
                full_size=size,
                base_z=round(0.95 + half[2], 4),
                stacking_z_increment=round(size[2], 4),
                min_spacing=round(max(size[0], size[1]) + 0.02, 4),
                workspace_x=(0.30, 0.88),   # kitchen manifest workspace
                workspace_y=(-0.30, 0.30),
            ),
            api=AssetAPI(
                instantiation_pattern=f"{class_name}(self._mojo)",
                is_factory_coupled=False,
            ),
            description=desc,
            notes=notes,
            capabilities=caps,
        )
        abs_xml = xml_root / xml_rel if xml_root else None
        if abs_xml is not None and abs_xml.is_file():
            if not hasattr(registry, "_registration_extras"):
                registry._registration_extras = {}
            registry._registration_extras.setdefault(class_name, {})["xml_path"] = str(abs_xml)
