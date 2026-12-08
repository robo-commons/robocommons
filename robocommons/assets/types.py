"""
Asset Registry - Type Definitions

Enums and dataclasses that describe a registered asset: category,
capabilities, dimensions and API flags.
"""

from dataclasses import dataclass, field
from typing import List, Set
from enum import Enum


class AssetCategory(Enum):
    """Categories of assets based on their capabilities"""
    SEMANTIC = "semantic"      # Carries per-instance semantic content (labels/glyphs)
    COLORED = "colored"
    GEOMETRIC = "geometric"
    FURNITURE = "furniture"


class AssetCapability(Enum):
    """Coarse capability tags stored on :class:`AssetInfo`.

    The open, extensible set is ``robocommons.assets.capability.CapabilityFlag``.
    Per-asset methods are discovered at runtime, not listed here."""
    STACKABLE = "stackable"
    COLORABLE = "colorable"
    READABLE_LABELS = "readable_labels"
    GRASPABLE = "graspable"
    TARGET_ZONE = "target_zone"
    ROTATABLE = "rotatable"


@dataclass
class AssetDimensions:
    """Physical dimensions and workspace bounds of an asset (in meters)."""
    half_extents: tuple  # (x, y, z)
    full_size: tuple     # (x, y, z)
    base_z: float        # Z coordinate when resting on support surface
    stacking_z_increment: float
    min_spacing: float
    workspace_x: tuple = (0.40, 0.70)
    workspace_y: tuple = (-0.25, 0.25)


@dataclass
class AssetAPI:
    """API methods available for an asset type"""
    instantiation_pattern: str
    is_factory_coupled: bool = False

    # Shared prop-protocol flags only; per-asset methods are discovered at runtime.
    has_set_pose: bool = True
    has_get_position: bool = True
    has_get_quaternion: bool = True
    has_is_colliding: bool = True
    has_body: bool = True


@dataclass
class AssetInfo:
    """Complete information about an asset type"""
    name: str
    class_name: str
    import_path: str
    category: AssetCategory
    dimensions: AssetDimensions
    api: AssetAPI
    description: str
    notes: List[str] = field(default_factory=list)
    manipulation: str = "single_arm"
    deprecated: bool = False
    capabilities: Set[AssetCapability] = field(default_factory=set)
