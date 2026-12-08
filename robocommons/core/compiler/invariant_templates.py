"""Invariants: conditions that must hold for the whole episode.

Goal constraints (:mod:`robocommons.core.compiler.constraint_templates`) say what
success looks like and are checked by ``_success()``. Invariants are safety
or operating rules, such as "the gripper never touches the stove"
(``no_collision``) or "at most two blocks on one block" (``max_count_on``).

Each invariant's check becomes a method of the generated task, and
``_check_constraints()`` runs them all. The compiled task calls it at the end
of reset, on every step and around the goal layout. A failure is latched in
``_robocommons_invariant_violations`` until the next reset, and ``_success()``
returns False while any is latched. Invariants need no goal scene, so the
goal-strategy check in ``TaskPlan.validate`` ignores them.

Kinds: no_collision, max_count_on, min_distance, workspace_bound,
gripper_clearance, orientation_held, no_drop. No name is both a goal kind
and an invariant kind. :func:`get_invariant_template` raises on an unknown
kind; add one with :func:`register_invariant_template`.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Dict


@dataclass(frozen=True)
class InvariantTemplate:
    """One invariant kind."""

    kind: str
    """The name manifests use, e.g. ``"no_collision"``."""

    required_fields: tuple
    """Parameters a declaration must have."""

    optional_fields: tuple = ()
    """Parameters it may have. ``ManifestExpander._expand_invariants``
    supplies defaults (e.g. ``tolerance`` 0.15, ``min_meters`` 0.1)."""

    check_template: str = ""
    """Source of a method that returns True while the invariant holds, with
    ``{placeholder}`` fields for asset references and thresholds."""

    description: str = ""
    """One-line summary of the kind."""

    violation_severity: str = "episode_fail"
    """``"episode_fail"`` or ``"step_warning"``. Nothing reads it; every
    violation fails the episode."""


# ─── Built-in invariant vocabulary ──────────────────────────────────────────


_INVARIANT_TEMPLATES: Dict[str, InvariantTemplate] = {
    "no_collision": InvariantTemplate(
        kind="no_collision",
        required_fields=("actor", "target"),
        check_template=(
            "    def _inv_no_collision(self) -> bool:\n"
            "        return not {actor_ref}.is_colliding({target_ref})\n"
        ),
        description=(
            "Actor MUST NEVER collide with target. Common case: the "
            "gripper must not touch a hazard fixture. Fails episode."
        ),
        violation_severity="episode_fail",
    ),

    "max_count_on": InvariantTemplate(
        kind="max_count_on",
        required_fields=("container", "max"),
        optional_fields=("partition_by",),
        check_template=(
            "    def _inv_max_count_on(self) -> bool:\n"
            "        from robocommons.core.placement_ops.predicates import is_on\n"
            "        on_target = [p for p in self._invariant_check_props() "
            "if p is not {container_ref} and is_on(p, {container_ref})]\n"
            "        return len(on_target) <= {max}\n"
        ),
        description=(
            "At most ``max`` props simultaneously on the container. "
            "Common case: ``max_count_on: {container: pedestal, max: 2}``."
        ),
        violation_severity="episode_fail",
    ),

    "min_distance": InvariantTemplate(
        kind="min_distance",
        required_fields=("prop_a", "prop_b", "min_meters"),
        check_template=(
            "    def _inv_min_distance(self) -> bool:\n"
            "        d = float(np.linalg.norm(\n"
            "            {prop_a_ref}.body.get_position() - "
            "{prop_b_ref}.body.get_position()))\n"
            "        return d >= {min_meters}\n"
        ),
        description=(
            "Two specific props always at least min_meters apart. "
            "For safety zones or fragile-item-spacing."
        ),
        violation_severity="episode_fail",
    ),

    "workspace_bound": InvariantTemplate(
        kind="workspace_bound",
        required_fields=("props",),
        optional_fields=("region", "surface_ref"),  # default surface_ref: resolved support fixture
        check_template=(
            "    def _inv_workspace_bound(self) -> bool:\n"
            "        # All listed props must remain within the bounded region\n"
            "        # (defaults to the bbox of whichever fixture the\n"
            "        # workspace resolved as the support surface). Catches\n"
            "        # props knocked off the surface.\n"
            "        # Bounds are the surface's world AABB.\n"
            "        from robocommons.core.placement_ops.predicates import _world_aabb\n"
            "        bounds = _world_aabb({surface_ref})\n"
            "        if bounds is None:\n"
            "            raise ValueError('Workspace bounds are unmeasured')\n"
            "        bb_min, bb_max = bounds\n"
            "        for p in {props_ref}:\n"
            "            pos = p.body.get_position()\n"
            "            if not (bb_min[0] <= pos[0] <= bb_max[0]\n"
            "                    and bb_min[1] <= pos[1] <= bb_max[1]):\n"
            "                return False\n"
            "        return True\n"
        ),
        description=(
            "All listed props remain within the bounded region "
            "(default = the resolved support fixture's bbox). Catches "
            "props falling off."
        ),
        violation_severity="episode_fail",
    ),

    "gripper_clearance": InvariantTemplate(
        kind="gripper_clearance",
        required_fields=("from_prop", "min_meters"),
        optional_fields=("when_not_grasping",),  # default True
        # The only robot-coupled template. There is no neutral per-gripper pose
        # read (is_released's discovery covers the whole arm), so never
        # synthesize one. The robot expressions come from the active framework's
        # gripper_fragments(); without a robot handle the expander refuses the
        # invariant rather than write another framework's ABI into the schema.
        check_template=(
            "    def _inv_gripper_clearance(self) -> bool:\n"
            "        # Either we are actively grasping (clearance OK) OR\n"
            "        # we are at least min_meters from the sensitive prop.\n"
            "        # ROBOT-COUPLED: the gripper expressions below come from\n"
            "        # the ACTIVE framework descriptor. Never guard them with\n"
            "        # getattr(...) — that fail-opens the invariant to True.\n"
            "        for side in {gripper_sides}:\n"
            "            if {when_not_grasping_check}:\n"
            "                continue\n"
            "            gripper_pos = {gripper_pose}\n"
            "            target_pos = {from_prop_ref}.body.get_position()\n"
            "            if float(np.linalg.norm(gripper_pos - target_pos)) "
            "< {min_meters}:\n"
            "                return False\n"
            "        return True\n"
        ),
        description=(
            "Gripper stays min_meters from sensitive prop EXCEPT when "
            "actively grasping (default). Common: hot-zone / sharp-edge "
            "guard. REQUIRES the active framework to declare a robot handle "
            "(gripper_handles()); this is the one invariant that is not "
            "framework-neutral, and expansion REFUSES when none is declared "
            "rather than rendering a foreign robot API. Never guard the "
            "rendered body with getattr(...), which fail-opens it to True."
        ),
        violation_severity="episode_fail",
    ),

    "orientation_held": InvariantTemplate(
        kind="orientation_held",
        required_fields=("prop", "target_quat"),
        optional_fields=("tolerance",),
        check_template=(
            "    def _inv_orientation_held(self) -> bool:\n"
            "        # Prop must maintain target orientation throughout — "
            "e.g. an open-topped vessel stays upright.\n"
            "        q = {prop_ref}.body.get_quaternion()\n"
            "        target = np.asarray({target_quat})\n"
            "        return min(float(np.linalg.norm(q - target)), "
            "float(np.linalg.norm(q + target))) < {tolerance}\n"
        ),
        description=(
            "Prop maintains target orientation throughout (default "
            "tolerance 0.15 quaternion units). For 'stays-upright'."
        ),
        violation_severity="episode_fail",
    ),

    "no_drop": InvariantTemplate(
        kind="no_drop",
        required_fields=("prop",),
        optional_fields=("z_floor",),  # default: 5 cm below the support surface top, else 0.0
        check_template=(
            "    def _inv_no_drop(self) -> bool:\n"
            "        # The prop's world z must stay at or above the floor.\n"
            "        from robocommons.core.placement_ops.predicates import _world_aabb\n"
            "        z = float({prop_ref}.body.get_position()[2])\n"
            "        return z >= {z_floor}\n"
        ),
        description=(
            "Prop Z stays above floor (default = the resolved support "
            "surface's top - 5cm). Catches drops/falls during manipulation."
        ),
        violation_severity="episode_fail",
    ),
}


# ─── Registry API ───────────────────────────────────────────────────────────


def list_invariant_kinds() -> list[str]:
    return sorted(_INVARIANT_TEMPLATES.keys())


def get_invariant_template(kind: str) -> InvariantTemplate:
    """Look up a kind. Raises ``ValueError`` if it is not registered."""
    if kind not in _INVARIANT_TEMPLATES:
        raise ValueError(
            f"unknown invariant constraint kind {kind!r}. "
            f"Registered: {list_invariant_kinds()}. "
            f"Register custom invariants via register_invariant_template."
        )
    return _INVARIANT_TEMPLATES[kind]


def register_invariant_template(template: InvariantTemplate) -> None:
    _INVARIANT_TEMPLATES[template.kind] = template


def is_invariant_kind(kind: str) -> bool:
    """True if ``kind`` is a registered invariant.

    The manifest expander uses this to send a declaration to the invariant
    or the goal vocabulary.
    """
    return kind in _INVARIANT_TEMPLATES


__all__ = [
    "InvariantTemplate",
    "list_invariant_kinds",
    "get_invariant_template",
    "register_invariant_template",
    "is_invariant_kind",
]
