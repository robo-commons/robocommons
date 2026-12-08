"""Placement verbs and checks that generated task code calls.

Generated code does ``from robocommons.core.placement_ops import ...``
(``scene_compiler`` writes that line), so every public name is re-exported
here. The code lives in ``layout`` (``place_on``, orientation helpers),
``arrange_rel`` (``stack_on``, ``place_inside``, ``place_beside``),
``scatter`` (scatter, line, grid, cluster, settling), ``predicates`` (the
``is_*`` checks and orientation verbs) and ``_shared`` (helpers).
"""
from robocommons.core.placement_ops.layout import (  # noqa: F401
    _PHYSICS_TRACE,
    _WORLD_DIRECTIONS,
    _context_of,
    _free_default_xy,
    _occupied_circles,
    _occupied_seed,
    _phys_log,
    _prop_band,
    _raw_handles_of,
    _robot_circles,
    affordance_faces_base,
    orient_affordance_to_base,
    place_on,
    set_quaternion_in_place,
)

# Imported after place_on is bound: predicates and scatter import it from here.
from robocommons.core.placement_ops.predicates import (  # noqa: F401
    ORIENTATION_TOKENS,
    _census_quats,
    _mark_placement_flag,
    _norm_orientation_token,
    _reseat_if_fallen,
    _spawn_quat_of,
    is_at_state,
    is_beside,
    is_inside,
    is_in_place,
    is_on,
    is_oriented,
    is_rotated,
    jitter_pose,
    part_in_robot_contact,
    place_flat,
    place_oriented,
    place_rotated,
    resolve_orientation,
)
from robocommons.core.placement_ops.arrange_rel import (  # noqa: F401
    place_beside,
    place_inside,
    stack_on,
)
from robocommons.core.placement_ops.scatter import (  # noqa: F401
    _in_view_in_reach as in_view_in_reach,
    _settle_scene,
    arrange_clusters,
    is_released,
    place_in_grid,
    place_in_line,
    quiesce_props,
    scatter_around,
    scatter_in,
    scatter_on,
)
from robocommons.core.placement_ops._shared import recapture_episode_t0  # noqa: F401


__all__ = ["place_on", "place_inside", "stack_on", "place_beside", "is_on",
           "is_inside", "is_beside", "is_at_state",
           "ORIENTATION_TOKENS", "resolve_orientation", "is_oriented",
           "place_oriented", "place_flat", "is_rotated", "is_in_place",
           "place_rotated", "jitter_pose",
           "is_released",
           "part_in_robot_contact",
           "scatter_on", "scatter_in", "scatter_around", "place_in_grid",
           "place_in_line", "arrange_clusters", "affordance_faces_base",
           "set_quaternion_in_place",
           "orient_affordance_to_base", "recapture_episode_t0"]
