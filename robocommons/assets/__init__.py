"""
Asset Registry Package

Native asset discovery, metadata and measured research for the active framework:
dimensions, constructors and methods, capabilities, joints and measured behavior.
Read by the MCP tools, the IR compiler and the validators.
"""

from robocommons.assets.types import (
    AssetCategory,
    AssetCapability,
    AssetDimensions,
    AssetAPI,
    AssetInfo,
)

from robocommons.assets.registry import AssetRegistry, get_registry, invalidate_registry

__all__ = [
    # Types and constants
    "AssetCategory",
    "AssetCapability",
    "AssetDimensions",
    "AssetAPI",
    "AssetInfo",
    # Registry
    "AssetRegistry",
    "get_registry",
    "invalidate_registry",
]
