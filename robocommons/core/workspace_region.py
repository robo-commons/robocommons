"""World-frame XY rectangles that limit placement on one support body.

A region is ``((xmin, xmax), (ymin, ymax))`` in meters.
"""
from __future__ import annotations

import math
from robocommons.core.errors import PlacementSamplingError


def selected_region(binding, body_name):
    """The binding's ``region`` when the binding is for ``body_name``, else None.

    None leaves the support's default placement area unchanged. Raises
    PlacementSamplingError unless the bounds are finite and increasing."""
    if not isinstance(binding, dict) or binding.get("region") is None:
        return None
    if str(binding.get("body") or "") != str(body_name) or not body_name:
        return None
    try:
        (x0, x1), (y0, y1) = binding["region"]
        values = tuple(float(v) for v in (x0, x1, y0, y1))
        x0, x1, y0, y1 = values
        if not all(math.isfinite(v) for v in values) or x0 >= x1 or y0 >= y1:
            raise ValueError
    except (TypeError, ValueError, OverflowError):
        raise PlacementSamplingError(
            f"Invalid world-XY region on {body_name!r}: {binding['region']!r}; "
            "expected ((xmin, xmax), (ymin, ymax)) with finite increasing bounds") from None
    return ((x0, x1), (y0, y1))


def intersect_regions(first, second):
    """Intersection of two regions, or None if they do not overlap."""
    (ax0, ax1), (ay0, ay1) = first
    (bx0, bx1), (by0, by1) = second
    x0, x1, y0, y1 = max(ax0, bx0), min(ax1, bx1), max(ay0, by0), min(ay1, by1)
    return ((x0, x1), (y0, y1)) if x0 < x1 and y0 < y1 else None
