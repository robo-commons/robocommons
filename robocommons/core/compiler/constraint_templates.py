"""The closed set of goal relations a task can declare, and how each is checked.

A task's goal is a list of constraints such as ``on_surface`` or ``inside``.
Each kind registered here gives:

- the parameters a constraint of that kind takes (``inside`` needs ``prop``
  and ``container``);
- a one-line success check, rendered into the generated task's
  ``_check_<kind>()`` method by :func:`render_check_body`;
- a :class:`SpatialClass`: whether the check depends on poses, in which case
  the task needs a goal scene to test it against;
- ``lowerable``: whether the compiler can build that goal scene itself or the
  authoring model has to write it.

Kinds: on_surface, stacked_on, inside, beside, groups_compact,
groups_separated, oriented, rotated, reads, released, state_open,
state_closed, cluttered.

:func:`get_template` raises on an unregistered kind. The expander catches
that and keeps the constraint as a novel relation: its parameters pass
through unchanged and the authoring model writes its check. Add a kind with
:func:`register_constraint_template`.

The first section is the asset-name matcher all resolvers share, so
"cracker box", ``self.cracker_box`` and ``YcbCrackerBox`` resolve alike.
"""
from __future__ import annotations

import re
from dataclasses import dataclass
from enum import Enum
from typing import Any, Dict, Optional


def canon_ref(x: Any) -> str:
    """Normalize an asset reference for exact matching.

    Lowercases, drops a leading ``self.`` and an ``all_`` collection prefix,
    and removes every non-alphanumeric: ``self.table`` → ``table``;
    ``all_semanticcube``, ``semantic_cube`` and ``SemanticCube`` →
    ``semanticcube``. The interpreter writes references in all these forms;
    an unmatched reference drops the asset and its goal check.
    """
    s = str(x or "").strip().lower()
    if s.startswith("self."):
        s = s[5:]
    if s.startswith("all_"):
        s = s[4:]
    return "".join(ch for ch in s if ch.isalnum())


def canon_tokens(x: Any) -> frozenset:
    """Split a reference into lowercase singular words, for subset matching.

    Drops ``self.``/``all_``, then splits on camelCase and non-alphanumerics:
    ``"cracker boxes"`` → ``{"cracker", "box"}``; ``YcbCrackerBox`` →
    ``{"ycb", "cracker", "box"}``. :func:`match_asset` falls back to this
    when exact matching fails.
    """
    s = str(x or "").strip()
    if s.lower().startswith("self."):
        s = s[5:]
    if s.lower().startswith("all_"):
        s = s[4:]
    s = re.sub(r"(?<=[a-z0-9])(?=[A-Z])", " ", s)
    toks = re.split(r"[^A-Za-z0-9]+", s.lower())
    return frozenset(_singular(t) for t in toks if t)


def _singular(t: str) -> str:
    """Singularize by suffix: berries→berry, boxes→box, cubes→cube.

    "glass" and words of two letters or fewer are unchanged. Both sides of a
    match go through it, so consistency matters more than correct English."""
    if len(t) <= 2 or not t.endswith("s") or t.endswith("ss"):
        return t
    if t.endswith("ies") and len(t) > 3:
        return t[:-3] + "y"
    if t.endswith(("xes", "ches", "shes", "sses", "zes", "oes")):
        return t[:-2]
    return t[:-1]


def _asset_match_fields(asset: Any) -> tuple:
    return (
        getattr(asset, "handle_name", ""),
        getattr(asset, "role", None) or "",
        getattr(asset, "cls", "") or "",
    )


def match_asset(ref: Any, assets) -> Optional[Any]:
    """Resolve ``ref`` to one asset by its handle, role or class name.

    First pass: exact match after :func:`canon_ref`, allowing one plural
    ``s`` either way. Second pass, only if nothing matched exactly: every
    word of ``ref`` is among the asset's words (``"cracker box"`` →
    ``YcbCrackerBox``). Each pass scans all assets, so an exact match on a
    later asset beats a word match on an earlier one. Returns None if
    neither pass matches."""
    c = canon_ref(ref)
    if not c:
        return None
    variants = {c, c[:-1] if c.endswith("s") else c + "s"}
    for a in assets:
        if any(canon_ref(f) in variants for f in _asset_match_fields(a)):
            return a
    rt = canon_tokens(ref)
    if rt:
        for a in assets:
            if any(rt <= canon_tokens(f) for f in _asset_match_fields(a) if f):
                return a
    return None


def match_asset_instance(ref: Any, assets) -> tuple[Optional[Any], Optional[int]]:
    """Like :func:`match_asset`, and also resolves ``<asset>_N`` to instance N.

    Returns ``(asset, None)`` for a direct match, ``(asset, i)`` with a
    zero-based ``i`` for ``<asset>_N``, and ``(None, None)`` otherwise."""
    direct = match_asset(ref, assets)
    if direct is not None:
        return direct, None
    match = re.fullmatch(r"(.+?)_(\d+)", str(ref or "").strip())
    if not match:
        return None, None
    asset = match_asset(match.group(1), assets)
    index = int(match.group(2)) - 1
    if asset is None or index < 0 or index >= int(getattr(asset, "count", 1) or 1):
        return None, None
    return asset, index


class SpatialClass(str, Enum):
    """What a constraint's check depends on.

    Anything but ``NONE`` reads poses or joint states, so the task needs a
    goal scene to test the check against. ``TaskPlan.validate`` therefore
    rejects such a plan when its goal-state strategy is ``"none"``.
    """

    SURFACE_CONTACT = "surface_contact"
    """Props rest on a surface (``placement_ops.is_on``)."""

    CENTROID_SPREAD = "centroid_spread"
    """Props of one group sit close together."""

    CENTROID_DISTANCE = "centroid_distance"
    """Different groups sit apart."""

    CONTAINMENT = "containment"
    """A prop is inside a container."""

    ORIENTATION = "orientation"
    """A prop's rotation."""

    ARTICULATED_STATE = "articulated_state"
    """A joint's position, such as how far a drawer is open."""

    NONE = "none"
    """No pose dependency (for example, the gripper has let go), so no goal
    scene is needed."""


@dataclass(frozen=True)
class ConstraintTemplate:
    """One constraint kind. Frozen, so callers can hold on to it."""

    kind: str
    """The name plans use, e.g. ``"on_surface"``."""

    spatial_class: SpatialClass
    """What the check depends on."""

    required_fields: tuple
    """Parameters a constraint of this kind must have, e.g. ``("props",
    "surface")``."""

    optional_fields: tuple = ()
    """Parameters it may have, e.g. ``("tolerance",)``."""

    predicate_template: str = ""
    """Source of the ``_check_<kind>()`` method, with ``{param}`` placeholders
    that :func:`render_check_body` fills from the constraint's parameters."""

    goal_invariant: str = ""
    """The goal in plain words ("each color group compact"), listed in the
    plan's goal-state invariants."""

    description: str = ""
    """One-line summary of the kind."""

    sequence_params: tuple = ()
    """Parameters holding ordered per-instance content, e.g. ``("word",
    "text")`` for ``reads``, where a word becomes one letter per prop. Intake
    provisioning reads this instead of naming kinds. Empty for most kinds."""

    stamped_fields: tuple = ()
    """Optional parameters the pipeline fills in from discovery or crawled
    data rather than the interpreter, e.g. ``reads``' ``verify``,
    ``labels`` and ``face_dir``."""

    lowerable: str = "never"
    """Whether the compiler can build this kind's goal scene and check
    without the authoring model (``ir_builder`` reads this).

    - ``"always"``: ``derive_layout`` always handles it. ``released`` needs
      no scene, only the check.
    - ``"conditional"``: only when ``ir_builder``'s resolver for the kind
      succeeds on the plan (there are resolvers for ``oriented``, ``rotated``
      and ``reads``). Otherwise, and always for ``cluttered``, which has
      none, the authoring model writes the code.
    - ``"never"`` (default): the authoring model always writes the code."""


# ─── Built-in vocabulary ────────────────────────────────────────────────────


_CANONICAL_TEMPLATES: Dict[str, ConstraintTemplate] = {
    "on_surface": ConstraintTemplate(
        kind="on_surface",
        lowerable="always",
        spatial_class=SpatialClass.SURFACE_CONTACT,
        required_fields=("props", "surface"),
        # count: how many instances ("two eggs"); they become assets and are not checked.
        # surface_anchor: picks one of several same-named surfaces ("the counter
        # next to the sink" -> surface "counter", anchor "sink").
        optional_fields=("count", "surface_anchor",
                         "randomize", "jitter_frac"),
        # Initial placement only: randomize is none|jitter|yaw|pose, and jitter_frac
        # is a fraction of the measured footprint.
        stamped_fields=("randomize", "jitter_frac"),
        predicate_template=(
            "    def _check_on_surface(self) -> bool:\n"
            "        return all(is_on(p, {surface_ref}) for p in {props})\n"
        ),
        goal_invariant="all {props} resting on {surface}",
        description="Every listed prop rests on the surface: inside its outline "
                    "and supported from below (placement_ops.is_on). Touching "
                    "a rim does not count.",
    ),

    "stacked_on": ConstraintTemplate(
        kind="stacked_on",
        lowerable="always",
        spatial_class=SpatialClass.SURFACE_CONTACT,
        # In the initial placement, bottom may be a list; the compile seed picks one.
        required_fields=("top", "bottom"),
        optional_fields=("table", "randomize", "jitter_frac"),
        stamped_fields=("randomize", "jitter_frac"),  # see on_surface
        predicate_template=(
            "    def _check_stacked_on(self) -> bool:\n"
            "        return ({base_support}is_on({top}, {bottom}))\n"
        ),
        goal_invariant="{top} stacked on {bottom}",
        description="Top rests on bottom (placement_ops.is_on), and when bottom "
                    "is the base of the stack, it rests on a surface. Leaning "
                    "against the rim does not count.",
    ),

    "groups_compact": ConstraintTemplate(
        kind="groups_compact",
        lowerable="always",
        spatial_class=SpatialClass.CENTROID_SPREAD,
        required_fields=("partition_by",),
        # is_clustered's default radius is arrange_clusters' pile radius, so the
        # built goal layout always passes this check.
        predicate_template=(
            "    def _check_groups_compact(self) -> bool:\n"
            "        for _, group in self._partition_by_{partition}().items():\n"
            "            if len(group) >= 2 and not self.is_clustered(group):\n"
            "                return False\n"
            "        return True\n"
        ),
        goal_invariant="each {partition_by}-partitioned group is compact",
        description="Each group (props sharing the partition_by property, such "
                    "as color) sits in one tight pile (is_clustered).",
    ),

    "groups_separated": ConstraintTemplate(
        kind="groups_separated",
        lowerable="always",
        spatial_class=SpatialClass.CENTROID_DISTANCE,
        required_fields=("partition_by",),
        # arrange_clusters spaces the piles to pass this same are_separated check; a
        # fixed distance could be stricter than the layout can reach.
        predicate_template=(
            "    def _check_groups_separated(self) -> bool:\n"
            "        groups = [g for g in self._partition_by_{partition}().values() if g]\n"
            "        for i in range(len(groups)):\n"
            "            for j in range(i + 1, len(groups)):\n"
            "                if not self.are_separated(groups[i], groups[j]):\n"
            "                    return False\n"
            "        return True\n"
        ),
        goal_invariant="distinct {partition_by}-partitioned groups are well separated",
        description="Different groups (by the partition_by property) sit apart "
                    "from each other (are_separated).",
    ),

    "released": ConstraintTemplate(
        kind="released",
        lowerable="always",
        spatial_class=SpatialClass.NONE,
        required_fields=("props",),
        optional_fields=("count",),  # see on_surface
        # No robot handle: the check must work on every framework, and is_released
        # finds the robot in the model itself.
        predicate_template=(
            "    def _check_released(self) -> bool:\n"
            "        return all(is_released(p) for p in {props})\n"
        ),
        goal_invariant="robot grippers are released — no {props} held",
        description="The gripper holds none of the listed props (is_released).",
    ),

    "inside": ConstraintTemplate(
        kind="inside",
        lowerable="always",
        spatial_class=SpatialClass.CONTAINMENT,
        # In the initial placement, container may be a list; the compile seed picks one.
        required_fields=("prop", "container"),
        optional_fields=("count", "randomize", "jitter_frac"),  # see on_surface
        stamped_fields=("randomize", "jitter_frac"),  # see on_surface
        predicate_template=(
            "    def _check_inside(self) -> bool:\n"
            "        return is_inside({prop}, {container})\n"
        ),
        goal_invariant="{prop} inside {container}",
        description="The prop is inside the container's cavity (is_inside). A "
                    "container with a lid or door is opened first: the compiler "
                    "adds set_state(1.0), and place_inside refuses a closed one.",
    ),

    "beside": ConstraintTemplate(
        kind="beside",
        lowerable="always",
        spatial_class=SpatialClass.SURFACE_CONTACT,
        required_fields=("prop", "reference"),
        # direction is a world axis ("+y", the default) or left/right/front/back as
        # seen from the robot. place_beside and is_beside resolve it the same way.
        optional_fields=("direction", "count", "randomize", "jitter_frac"),
        stamped_fields=("randomize", "jitter_frac"),  # see on_surface
        predicate_template=(
            "    def _check_beside(self) -> bool:\n"
            "        return is_beside({prop}, {reference}, "
            "direction={direction})\n"
        ),
        goal_invariant="{prop} beside {reference} on the same resting plane",
        description="The prop rests next to the reference on the same level (a "
                    "stacked pair fails), within twice touching distance, and "
                    "within 45 degrees of the requested side (is_beside).",
    ),

    "oriented": ConstraintTemplate(
        kind="oriented",
        lowerable="conditional",
        spatial_class=SpatialClass.ORIENTATION,
        required_fields=("prop",),
        # Either orientation ("upside_down", "on_side") or target_quat, which is
        # snapped to the nearest of the prop's measured stable poses.
        optional_fields=("orientation", "target_quat", "tolerance"),
        # is_oriented compares which way the prop's up axis points with its stable
        # poses; comparing quaternions directly would fail on q vs -q and on yaw.
        predicate_template=(
            "    def _check_oriented(self) -> bool:\n"
            "        return is_oriented({prop}, {orientation}{check_opts})\n"
        ),
        goal_invariant="{prop} resting in the requested measured orientation",
        description="The prop rests in a named pose such as upside_down or "
                    "on_side, within a tilt tolerance; yaw is ignored "
                    "(is_oriented). Turning by N degrees is the rotated kind.",
    ),

    "rotated": ConstraintTemplate(
        kind="rotated",
        lowerable="conditional",
        spatial_class=SpatialClass.ORIENTATION,
        required_fields=("prop", "degrees"),
        optional_fields=("tolerance", "signed"),
        # A turn about the vertical axis ("turn the mug 90 degrees"), which oriented
        # ignores. Measured from the orientation at episode reset; a tipped-over prop
        # never passes.
        predicate_template=(
            "    def _check_rotated(self) -> bool:\n"
            "        return is_rotated({prop}, {degrees}{check_opts})\n"
        ),
        goal_invariant="{prop} yaw-rotated {degrees} degrees about vertical",
        description="The prop is turned N degrees about vertical from its "
                    "orientation at episode reset, either way, and is still "
                    "upright (is_rotated).",
    ),

    "reads": ConstraintTemplate(
        kind="reads",
        # Labeled props (say, letter blocks spelling a word), each showing its
        # assigned face to the camera. Compiled only if ir_builder's _lower_reads
        # finds the props, a surface and the asset's label-check method.
        lowerable="conditional",
        spatial_class=SpatialClass.ORIENTATION,
        required_fields=("props",),
        # face_dir: the camera's view direction. verify: the asset's label-check
        # method. labels: each prop's content, in construction order.
        optional_fields=("face_dir", "count", "verify", "labels"),
        # verify(content, *, face_dir) -> bool reads the pose, not an image, so the
        # check is deterministic.
        predicate_template=(
            "    def _check_reads(self) -> bool:\n"
            "        return all(p.{verify}(l, "
            "face_dir=self._robocommons_readable_face_dir()) "
            "for p, l in zip({props}, {labels}))\n"
        ),
        goal_invariant="each {props} shows its assigned content face toward "
                       "the observation camera",
        description="Each labeled prop shows its assigned content to the camera, "
                    "checked from its pose by the asset's own label method.",
        sequence_params=("word", "text"),
        stamped_fields=("face_dir", "verify", "labels"),
    ),

    "cluttered": ConstraintTemplate(
        kind="cluttered",
        # Set dressing ("a cluttered countertop"), never checked. ir_builder has no
        # resolver for it, because the compiler would drop the props meant to crowd
        # the anchor, so the authoring model writes it with scatter_around.
        lowerable="conditional",
        # Never checked, so it needs no goal scene.
        spatial_class=SpatialClass.NONE,
        required_fields=("anchor",),
        optional_fields=("props", "mode"),
        predicate_template=(
            "    def _check_cluttered(self) -> bool:\n"
            "        return True  # set dressing — never judged\n"
        ),
        goal_invariant="distractor props crowded around {anchor}",
        description="Distractor props from the scene packed around an anchor "
                    "prop with scatter_around; set dressing, never checked.",
    ),

    "state_open": ConstraintTemplate(
        kind="state_open",
        lowerable="always",
        spatial_class=SpatialClass.ARTICULATED_STATE,
        required_fields=("articulated",),
        optional_fields=("threshold",),  # default 0.8
        predicate_template=(
            "    def _check_state_open(self) -> bool:\n"
            "        return float({articulated}.get_state().max()) > {threshold}\n"
        ),
        # Worded as a joint position rather than "open", since a press-down
        # mechanism also ends at the high end of its range.
        goal_invariant="{articulated} joint driven to the high end of its "
                       "measured range",
        description="The prop's highest joint is above threshold, on a 0-1 scale "
                    "from the low to the high end of the joint's range.",
    ),

    "state_closed": ConstraintTemplate(
        kind="state_closed",
        lowerable="always",
        spatial_class=SpatialClass.ARTICULATED_STATE,
        required_fields=("articulated",),
        optional_fields=("threshold",),  # default 0.1
        predicate_template=(
            "    def _check_state_closed(self) -> bool:\n"
            "        return float({articulated}.get_state().max()) <= {threshold}\n"
        ),
        goal_invariant="{articulated} joint driven to the low end of its "
                       "measured range",
        description="Every joint of the prop is at or below threshold, on the "
                    "same 0-1 scale as state_open.",
    ),
}


def list_kinds() -> list[str]:
    """Return sorted list of registered constraint kinds."""
    return sorted(_CANONICAL_TEMPLATES.keys())


def always_lowerable_kinds() -> set:
    """Kinds with ``lowerable == "always"``: the compiler always builds them."""
    return {k for k, t in _CANONICAL_TEMPLATES.items() if t.lowerable == "always"}


def conditional_lowerable_kinds() -> set:
    """Kinds with ``lowerable == "conditional"``: the compiler builds them only
    when ``ir_builder``'s resolver for the kind succeeds on the plan."""
    return {k for k, t in _CANONICAL_TEMPLATES.items()
            if t.lowerable == "conditional"}


def ir_lane_kinds() -> set:
    """Kinds the compiler can build at least sometimes (``always`` or
    ``conditional``). Equal to :func:`list_kinds` while no kind is ``"never"``."""
    return always_lowerable_kinds() | conditional_lowerable_kinds()


def get_template(kind: str) -> ConstraintTemplate:
    """The template for ``kind``; raises ``ValueError`` for an unregistered kind."""
    if kind not in _CANONICAL_TEMPLATES:
        raise ValueError(
            f"unknown constraint kind {kind!r}. "
            f"Registered: {list_kinds()}. "
            f"Register custom constraints via "
            f"register_constraint_template(template) before manifest expansion."
        )
    return _CANONICAL_TEMPLATES[kind]


def register_constraint_template(template: ConstraintTemplate) -> None:
    """Add a constraint kind, or replace the one with the same name."""
    _CANONICAL_TEMPLATES[template.kind] = template


def requires_goal_state(spatial_class: SpatialClass) -> bool:
    """True if a check of this class needs a goal scene (anything but ``NONE``).

    The expander then defaults the plan's goal-state strategy to
    ``on_reset_stage``."""
    return spatial_class != SpatialClass.NONE


# ─── Rendering ──────────────────────────────────────────────────────────────────
# constraint_render turns a template plus a constraint's parameters into the
# _check_<kind> source. Imported last because it imports the names above.
from robocommons.core.compiler.constraint_render import (  # noqa: E402,F401
    _COLLECTION_HANDLE_FIELDS,
    _DANGEROUS_CALL_NAMES,
    _NUMERIC_DEFAULTS,
    _numeric_default,
    _NUMERIC_FIELDS,
    _QUAT_FIELDS,
    _SINGLE_HANDLE_FIELDS,
    _SURFACE_ROLES,
    _count_of,
    _extract_check_body,
    _fill_field,
    _numeric_fill,
    _quat_fill,
    _resolve_table_ref,
    _surface_top,
    _template_fields,
    assert_safe_predicate_body,
    needs_partition_helper,
    render_base_support,
    render_check_body,
    resolve_handle_reference,
    resolve_surface_ref,
)



__all__ = [
    "SpatialClass",
    "ConstraintTemplate",
    "list_kinds",
    "always_lowerable_kinds",
    "conditional_lowerable_kinds",
    "ir_lane_kinds",
    "get_template",
    "match_asset_instance",
    "register_constraint_template",
    "requires_goal_state",
    "render_check_body",
    "resolve_handle_reference",
    "needs_partition_helper",
    "assert_safe_predicate_body",
]
