"""Capability flags registered for asset classification."""
from __future__ import annotations

from robocommons.assets.capability import register_capability

KINEMATIC = register_capability(
    name="KINEMATIC",
    description=(
        "Has rest_z / half_extent / footprint_radius — settles to a defined "
        "pose on a placeable surface."
    ),
)
PLACEABLE_SURFACE = register_capability(
    name="PLACEABLE_SURFACE",
    description=(
        "Has surface_z + place_at(x, y) — other props rest on top of this "
        "prop."
    ),
)
CONTAINER = register_capability(
    name="CONTAINER",
    description=(
        "Has interior_aabb + contains(other) — props can be tested for "
        "containment inside this prop's interior volume."
    ),
)

__all__ = [
    "KINEMATIC",
    "PLACEABLE_SURFACE",
    "CONTAINER",
]
