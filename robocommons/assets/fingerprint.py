"""Fingerprint native asset APIs for stored-evidence applicability checks."""
from __future__ import annotations

import hashlib
import json


def surface_hash(prop_class: type) -> str:
    """Stable hash of an asset's introspected API surface.

    Covers novel method names+signatures, capabilities, and joint specs —
    the parts an idiom depends on. Dimension/XML cosmetics excluded so
    recalibration doesn't invalidate idioms.
    """
    from robocommons.assets.asset_introspector import introspect_asset

    report = introspect_asset(prop_class)
    payload = {
        "methods": sorted(
            f"{m.name}{m.signature}" for m in report.novel_methods
        ),
        # Registered capabilities only: measured behaviour derives from the
        # methods and joints already hashed here.
        "capabilities": sorted(list(report.capabilities_registered)),
        "joints": sorted(
            f"{j.name}:{j.type}:{j.range}" for j in report.joints
        ),
    }
    blob = json.dumps(payload, sort_keys=True, default=str)
    return hashlib.sha256(blob.encode()).hexdigest()[:16]
