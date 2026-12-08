"""Layout derivation for ``spec_builder.build_spec``: resolve plan references to
source roles, turn predicates into LayoutOps (:func:`derive_layout`), and
order the ops so each support is placed before what rests on it."""
from __future__ import annotations

import dataclasses
import sys
from typing import Any, List, Optional

from robocommons.core.compiler.task_spec import LayoutOp, SourceSpec
from robocommons.core.compiler.task_plan import TaskPlan


class SpecBuildError(RuntimeError):
    """A TaskSpec could not be assembled deterministically."""


def _content_for_asset(a: Any) -> tuple:
    """Per-instance content for a factory asset from the plan asset's properties.

    A list property (labels, letters, ...) or the characters of ``word``/``text``;
    empty when unspecified.
    """
    props = getattr(a, "properties", None) or {}
    for key in ("partition_assignment", "label_assignment", "labels", "letters",
                "content", "variants"):
        v = props.get(key)
        if isinstance(v, (list, tuple)) and v:
            return tuple(str(x) for x in v)
    word = props.get("word") or props.get("text")
    if isinstance(word, str) and word:
        return tuple(word)
    return ()


def _role_for_ref(ref: Any, sources: List[SourceSpec]) -> Optional[str]:
    """The source role a manifest reference (``"all_cubes"``, a handle, a role) names, or None."""
    from robocommons.core.compiler.constraint_templates import match_asset_instance
    # Same matcher as predicate fill, so the two cannot disagree.
    src, _ = match_asset_instance(ref, sources)
    return src.role if src is not None else None


def _role_index_for_ref(ref: Any, sources: List[SourceSpec]):
    from robocommons.core.compiler.constraint_templates import match_asset_instance
    src, index = match_asset_instance(ref, sources)
    return (src.role, index) if src is not None else (None, None)


def _beside_fanout(prop_role: str, ref_role: str, direction: str, stage: str,
                   count: int, subgoal_idx: Optional[int] = None):
    """One ``beside`` op per instance of the mover, each in its own direction.

    Directions cycle from the declared one; ``is_beside`` ignores direction.
    Count>4 reuses directions and may collide (the initial-state
    audit in ``_check_phase4_constraints`` catches it); use same-side gap
    multiples if that matters.
    """
    if count <= 1:
        return [LayoutOp(op="beside", prop_role=prop_role, target_role=ref_role,
                         direction=direction, gap="one_footprint", stage=stage,
                         subgoal_idx=subgoal_idx)]
    d0 = {"x": "+x", "y": "+y"}.get(direction, direction)
    dirs = [d0] + [d for d in ("+y", "+x", "-x", "-y") if d != d0]
    return [LayoutOp(op="beside", prop_role=prop_role, target_role=ref_role,
                     prop_index=i, direction=dirs[i % len(dirs)],
                     gap="one_footprint", stage=stage, subgoal_idx=subgoal_idx)
            for i in range(count)]


def _partition_props_role(
    references: Any, sources: List[SourceSpec]
) -> Optional[str]:
    """The role a partition predicate sorts: its reference, else the largest multi-instance source.

    ``groups_*`` predicates often have no references ("sort the cubes").
    """
    for ref in (references or []):
        r = _role_for_ref(ref, sources)
        if r:
            return r
    multi = [s for s in sources if int(getattr(s, "count", 1) or 1) > 1]
    if multi:
        return max(multi, key=lambda s: int(getattr(s, "count", 1) or 1)).role
    return None


def _surface_role(
    plan: TaskPlan, sources: List[SourceSpec], props_role: str
) -> Optional[str]:
    """The surface for ``props_role``.

    Its on_surface target, else the first preset source, else any other role.
    """
    for p in plan.predicates:
        if (p.kind or "").strip() == "on_surface":
            params = p.params or {}
            if _role_for_ref(params.get("props", ""), sources) == props_role:
                surf = _role_for_ref(params.get("surface", ""), sources)
                if surf:
                    return surf
    for s in sources:
        if getattr(s, "kind", "") == "preset" and s.role != props_role:
            return s.role
    for s in sources:
        if s.role != props_role:
            return s.role
    return None


def _lower_oriented(plan: TaskPlan, sources: List[SourceSpec]):
    """``({props_role: orient params}, ok)`` for ``oriented`` predicates.

    A predicate lowers when its prop is a single instance with a surface and an
    orientation token or quat; ``ok`` is False if any does not.
    ``route_expressibility`` uses the same function, so the routing check and
    :func:`derive_layout` agree on which orientation goals get an op.
    """
    role_count = {s.role: s.count for s in sources}
    out: dict = {}
    ok = True
    for p in plan.predicates:
        if (getattr(p, "kind", "") or "").strip() != "oriented":
            continue
        params = p.params or {}
        role = _role_for_ref(params.get("prop", ""), sources)
        o = params.get("orientation")
        if o is None:
            o = params.get("target_quat")
        if (not role or o is None
                or int(role_count.get(role, 1) or 1) != 1
                or _surface_role(plan, sources, role) is None):
            ok = False
            continue
        out[role] = {"orientation": (list(o) if isinstance(o, (list, tuple))
                                     else str(o)),
                     **{key: params[key] for key in ("tolerance",) if key in params}}
    return out, ok


def _lower_rotated(plan: TaskPlan, sources: List[SourceSpec]):
    """Like ``_lower_oriented`` for ``rotated`` (world-z yaw); params are ``{"degrees": float}``."""
    role_count = {s.role: s.count for s in sources}
    out: dict = {}
    ok = True
    for p in plan.predicates:
        if (getattr(p, "kind", "") or "").strip() != "rotated":
            continue
        params = p.params or {}
        role = _role_for_ref(params.get("prop", ""), sources)
        d = params.get("degrees")
        if (not role
                or not (isinstance(d, (int, float))
                        and not isinstance(d, bool))
                or int(role_count.get(role, 1) or 1) != 1
                or _surface_role(plan, sources, role) is None):
            ok = False
            continue
        out[role] = {"degrees": float(d),
                     **{key: params[key] for key in ("tolerance", "signed") if key in params}}
    return out, ok


def _reads_role(p: Any, sources: List[SourceSpec]) -> Optional[str]:
    params = getattr(p, "params", None) or {}
    raw = params.get("props", "")
    refs = list(raw) if isinstance(raw, (list, tuple)) else [raw]
    for ref in refs:
        if role := _role_for_ref(ref, sources):
            return role
    multi = [s for s in sources if int(getattr(s, "count", 1) or 1) > 1]
    return (max(multi, key=lambda s: int(getattr(s, "count", 1) or 1)).role
            if multi else None)


def _read_order_dir(face_dir) -> str:
    fd = [float(x) for x in face_dir]
    right = [-fd[1], fd[0], 0.0]  # world-up cross face direction
    axis = max(range(3), key=lambda i: abs(right[i]))
    if abs(right[axis]) < 1e-9:
        return "+y"
    return ("+" if right[axis] >= 0 else "-") + "xyz"[axis]


def _lower_reads(plan: TaskPlan, sources: List[SourceSpec]):
    """``({props_role: params}, ok)`` for ``reads`` predicates.

    A predicate lowers only when its role has a surface and its params carry
    the ``verify`` and ``orient`` method names and ``labels`` stamped from the
    asset's idiom marks; ``ok`` is False if any does not."""
    out, ok = {}, True
    for p in plan.predicates:
        if (getattr(p, "kind", "") or "").strip() != "reads":
            continue
        role = _reads_role(p, sources)
        params = getattr(p, "params", None) or {}
        verify, orient = str(params.get("verify") or ""), str(
            params.get("orient") or "")
        if (not role or _surface_role(plan, sources, role) is None
                or not verify.isidentifier() or not orient.isidentifier()
                or not params.get("labels")):
            ok = False
            continue
        out[role] = params
    return out, ok


def derive_layout(plan: TaskPlan, sources: List[SourceSpec],
                  seed: int = 0) -> List[LayoutOp]:
    """Derive the goal and initial LayoutOps from the plan's predicates.

    Goal ops by predicate kind:

      - ``groups_compact``/``groups_separated``: one ``cluster_by`` op that
        piles the props by ``partition_by``; it replaces their scatter.
      - ``on_surface``: ``scatter`` for a collection (``line`` for letter
        blocks), ``orient``/``rotate`` for a prop with an oriented or rotated
        goal, else ``on``.
      - ``reads``: a readable ``line``.
      - ``inside``: ``set_state`` to open the container (a no-op without
        joints), then ``inside``.
      - ``state_open``/``state_closed``: ``set_state``; opens run first and
        closes last.
      - ``stacked_on``: ``stack``; ``beside``: one ``beside`` per instance.

    ``plan.metadata["init_decls"]`` become initial-stage ops; one that cannot
    be resolved is logged and dropped. A movable prop used only as a target
    is first placed on the base surface. Other kinds get no op;
    ``route_expressibility`` keeps such plans away from the compiler. With
    ``metadata["ir_delta_gap"]`` set, every gap is widened one step. A
    random choice among list-valued initial targets uses ``seed``.
    """
    from robocommons.core.compiler.constraint_templates import needs_partition_helper
    ops: List[LayoutOp] = []
    role_count = {s.role: s.count for s in sources}
    src_by_role = {s.role: s for s in sources}
    # Factory label assets (letter cubes) are laid out as a line, not a scatter.
    from robocommons.core.compiler.scene_compiler import _is_factory_source as _is_factory

    # 1) Partition predicates -> cluster_by; step 2 skips the roles they cover.
    clustered_roles: set = set()
    for _sg_idx, p in enumerate(plan.predicates):
        kind = (p.kind or "").strip()
        if not kind or not needs_partition_helper(kind):
            continue
        params = p.params or {}
        props_role = _partition_props_role(getattr(p, "references", None), sources)
        if props_role is None or props_role in clustered_roles:
            continue
        surf_role = _surface_role(plan, sources, props_role)
        dim = str(params.get("partition_by", "color"))
        if surf_role and dim.isidentifier():
            ops.append(LayoutOp(
                op="cluster_by", prop_role=props_role, target_role=surf_role,
                params={"partition_by": dim}, gap="safe", stage="goal",
                subgoal_idx=_sg_idx))
            clustered_roles.add(props_role)

    # 1b) An oriented or rotated role gets one orient/rotate op instead of its
    #     `on` op; both seat the prop on the surface themselves.
    oriented_map, _ = _lower_oriented(plan, sources)
    oriented_emitted: set = set()
    rotated_map, _ = _lower_rotated(plan, sources)

    # A reads goal owns both ordered placement and face orientation; the
    # method names come from the asset.
    readable_roles: set = set()
    for p in plan.predicates:
        if (p.kind or "").strip() != "reads":
            continue
        role = _reads_role(p, sources)
        params = p.params or {}
        surface = _surface_role(plan, sources, role) if role else None
        if not role or not surface or role in readable_roles:
            continue
        face_dir = params.get("face_dir") or [0.0, 0.0, 1.0]
        ops.append(LayoutOp(
            op="line", prop_role=role, target_role=surface,
            direction=_read_order_dir(face_dir), gap="touching", stage="goal",
            params={"readable": True, "face_dir": list(face_dir),
                    "orient": params.get("orient"),
                    "identity": params.get("identity"),
                    "labels": list(params.get("labels") or [])},
        ))
        readable_roles.add(role)

    # 2) Contact predicates. Opens run before placements and closes after:
    # an inside+closed goal must open, place, then close.
    state_ops: List[LayoutOp] = []
    post_state_ops: List[LayoutOp] = []
    # beside ops go last because the last placement wins; they carry their
    # subgoal_idx already since the tail-stamp below does not see them.
    beside_ops: List[LayoutOp] = []
    # A fixture that is an inside/open target is a container and gets no
    # on_surface op. Movable containers (bowl, tray) keep theirs.
    container_roles = set()
    explicit_open_roles = set()
    for _cp in plan.predicates:
        _ck = (_cp.kind or "").strip()
        _cpp = _cp.params or {}
        if _ck == "inside":
            _r = _role_for_ref(_cpp.get("container", ""), sources)
        elif _ck in ("state_open", "state_closed"):
            _r = _role_for_ref(_cpp.get("articulated", ""), sources)
            if _r and _ck == "state_open":
                explicit_open_roles.add(_r)
        else:
            continue
        if _r and (_is_scene_fixture(plan, _r, sources)
                   or getattr(src_by_role.get(_r), "kind", "") == "scene_native"):
            # scene_native bodies count too. Ceiling: a movable native
            # container loses its goal on-op; initial placement still seats it.
            container_roles.add(_r)
    for _sg_idx, p in enumerate(plan.predicates):
        _prov_start = len(ops)
        kind = (p.kind or "").strip()
        params = p.params or {}
        if kind == "on_surface":
            surf_role = _role_for_ref(params.get("surface", ""), sources)
            # `props` is a list of refs or one collection string; one op per distinct role.
            raw_props = params.get("props", "")
            prop_refs = (list(raw_props)
                         if isinstance(raw_props, (list, tuple)) else [raw_props])
            seen_roles: set = set()
            for pref in prop_refs:
                props_role = _role_for_ref(pref, sources)
                if (not props_role or not surf_role
                        or props_role in clustered_roles
                        or props_role in readable_roles
                        or props_role in seen_roles
                        or props_role in container_roles):
                    continue
                # An ``all_<X>`` ref that resolves to one instance is mis-sized
                # (e.g. one cube to spell "CAT"); skip it rather than ship it.
                if (str(pref).strip().lower().startswith("all_")
                        and role_count.get(props_role, 1) <= 1):
                    continue
                seen_roles.add(props_role)
                if role_count.get(props_role, 1) > 1:
                    _src = src_by_role.get(props_role)
                    if _src is not None and _is_factory(_src):
                        # Letter cubes spell a word in order, so they form a line.
                        ops.append(LayoutOp(op="line", prop_role=props_role,
                                            target_role=surf_role, direction="+y",
                                            gap="touching", stage="goal"))
                    else:
                        ops.append(LayoutOp(op="scatter", prop_role=props_role,
                                            target_role=surf_role, gap="safe",
                                            stage="goal"))
                elif props_role in oriented_map:
                    ops.append(LayoutOp(op="orient", prop_role=props_role,
                                        target_role=surf_role,
                                        params=dict(oriented_map[props_role]),
                                        stage="goal"))
                    oriented_emitted.add(props_role)
                elif props_role in rotated_map:
                    ops.append(LayoutOp(op="rotate", prop_role=props_role,
                                        target_role=surf_role,
                                        params=dict(rotated_map[props_role]),
                                        stage="goal"))
                    oriented_emitted.add(props_role)
                else:
                    ops.append(LayoutOp(op="on", prop_role=props_role,
                                        target_role=surf_role, stage="goal"))
        elif kind == "inside":
            prop_role = _role_for_ref(params.get("prop", ""), sources)
            cont_role = _role_for_ref(params.get("container", ""), sources)
            if prop_role and cont_role:
                # An inside goal opens the container first; if_articulated
                # makes it a no-op for solid containers (bowl).
                if (cont_role not in explicit_open_roles
                        and not any(_so.prop_role == cont_role
                                    for _so in state_ops)):
                    state_ops.append(LayoutOp(
                        op="set_state", prop_role=cont_role,
                        params={"state": 1.0, "if_articulated": True},
                        stage="goal"))
                ops.append(LayoutOp(op="inside", prop_role=prop_role,
                                    target_role=cont_role, stage="goal"))
        elif kind in ("state_open", "state_closed"):
            art_role = _role_for_ref(params.get("articulated", ""), sources)
            if art_role:
                target = 1.0 if kind == "state_open" else 0.0
                op = LayoutOp(
                    op="set_state", prop_role=art_role,
                    params=({"state": target} if kind == "state_open" else
                            {"state": target,
                             "tol": float(params.get("threshold", 0.1))}),
                    stage="goal", subgoal_idx=_sg_idx)
                (state_ops if kind == "state_open" else post_state_ops).append(op)
        elif kind == "stacked_on":
            # stacked_on(top, bottom) -> stack top on bottom.
            top_role, top_index = _role_index_for_ref(
                params.get("top", ""), sources)
            bot_role, bot_index = _role_index_for_ref(
                params.get("bottom", ""), sources)
            if top_role and bot_role and top_role not in clustered_roles:
                ops.append(LayoutOp(op="stack", prop_role=top_role,
                                    target_role=bot_role, gap="touching", stage="goal",
                                    prop_index=top_index, target_index=bot_index))
        elif kind == "beside":
            # beside uses gap 'one_footprint': the separation check in
            # _check_phase4_constraints reads 'touching' as overlap.
            prop_role = _role_for_ref(params.get("prop", ""), sources)
            ref_role = _role_for_ref(params.get("reference", ""), sources)
            if prop_role and ref_role and prop_role not in clustered_roles:
                beside_ops.extend(_beside_fanout(
                    prop_role, ref_role,
                    str(params.get("direction") or "+y"), "goal",
                    role_count.get(prop_role, 1), subgoal_idx=_sg_idx))
        # Stamp this predicate's subgoal on every op it appended (set_state
        # ops live in state_ops and stay structural). One tail-stamp
        # instead of a subgoal_idx at each constructor.
        for _i in range(_prov_start, len(ops)):
            ops[_i] = dataclasses.replace(ops[_i], subgoal_idx=_sg_idx)

    # 2b) Oriented/rotated roles without an on_surface predicate use _surface_role.
    for role, op_params in oriented_map.items():
        if role in oriented_emitted or role in clustered_roles:
            continue
        surf = _surface_role(plan, sources, role)
        if surf:
            ops.append(LayoutOp(op="orient", prop_role=role, target_role=surf,
                                params=dict(op_params), stage="goal"))
            oriented_emitted.add(role)
    for role, op_params in rotated_map.items():
        if role in oriented_emitted or role in clustered_roles:
            continue
        surf = _surface_role(plan, sources, role)
        if surf:
            ops.append(LayoutOp(op="rotate", prop_role=role, target_role=surf,
                                params=dict(op_params), stage="goal"))
            oriented_emitted.add(role)

    ops.extend(beside_ops)

    # 3) Initial-state decls from plan.metadata["init_decls"], rendered after
    #    the default scatter. Unresolvable decls are logged and dropped; the
    #    initial state then falls back to a plain scatter.
    _rng = None  # created only when a list-valued target needs a draw

    def _draw(ref):
        # A list of targets is drawn once per (plan, seed) at compile time.
        nonlocal _rng
        if isinstance(ref, (list, tuple)):
            refs = [r for r in ref if r]
            if not refs:
                return ""
            if len(refs) == 1:
                return refs[0]
            if _rng is None:
                import numpy as _np
                _rng = _np.random.default_rng(int(seed))
            return refs[int(_rng.integers(len(refs)))]
        return ref

    for d in ((getattr(plan, "metadata", None) or {}).get("init_decls")
              or ()):
        if not isinstance(d, dict):
            continue
        ikind = str(d.get("kind", "") or "")
        ip = dict(d.get("params") or {})
        # Randomization degree: none|jitter|yaw|pose. 'pose' becomes 'jitter'
        # on relational kinds, since a full-pose draw would break the relation.
        _deg = str(ip.get("randomize") or "none")
        if _deg == "pose" and ikind != "on_surface":
            _deg = "jitter"
        _fr = ip.get("jitter_frac")
        _dp = ({"randomize": _deg,
                "jitter_frac": (0.5 if _fr is None else float(_fr))}
               if _deg in ("jitter", "yaw") else {})
        emitted = False
        if ikind == "on_surface":
            surf = _role_for_ref(_draw(ip.get("surface", "")), sources)
            raw = ip.get("props") or ip.get("prop") or ""
            refs = list(raw) if isinstance(raw, (list, tuple)) else [raw]
            for pref in refs:
                pr = _role_for_ref(pref, sources)
                if pr and surf:
                    iop = ("scatter" if (role_count.get(pr, 1) > 1
                                         or _deg == "pose") else "on")
                    ops.append(LayoutOp(op=iop, prop_role=pr,
                                        target_role=surf, stage="initial",
                                        params=dict(_dp)))
                    emitted = True
        elif ikind == "inside":
            pr = _role_for_ref(ip.get("prop", ""), sources)
            ct = _role_for_ref(_draw(ip.get("container", "")), sources)
            if pr and ct:
                ops.append(LayoutOp(op="inside", prop_role=pr,
                                    target_role=ct, stage="initial",
                                    params=dict(_dp)))
                emitted = True
        elif ikind == "stacked_on":
            tp = _role_for_ref(ip.get("top", ""), sources)
            bt = _role_for_ref(_draw(ip.get("bottom", "")), sources)
            if tp and bt:
                ops.append(LayoutOp(op="stack", prop_role=tp, target_role=bt,
                                    gap="touching", stage="initial",
                                    params=dict(_dp)))
                emitted = True
        elif ikind == "beside":
            pr = _role_for_ref(ip.get("prop", ""), sources)
            rf = _role_for_ref(_draw(ip.get("reference", "")), sources)
            if pr and rf:
                _new = _beside_fanout(
                    pr, rf, str(ip.get("direction") or "+y"), "initial",
                    role_count.get(pr, 1))
                for _o in _new:
                    _o.params.update(_dp)
                ops.extend(_new)
                emitted = True
        elif ikind == "oriented":
            pr = _role_for_ref(ip.get("prop", ""), sources)
            # Initial orientation belongs on the initial support; a goal's
            # destination must not rewrite an explicit reset clause.
            initial_support = next((op for op in reversed(ops)
                if op.stage == "initial" and op.prop_role == pr
                and op.op in {"on", "scatter", "stack"}), None)
            surf = (initial_support.target_role if initial_support else next(
                (source.role for source in sources if source.kind == "preset"),
                _surface_role(plan, sources, pr) if pr else ""))
            if pr and surf:
                orientation = ip.get("orientation")
                if isinstance(orientation, str):
                    orientation = orientation.strip().lower().replace("-", "_").replace(" ", "_")
                if orientation == "flat":
                    ops.append(LayoutOp(
                        op="on", prop_role=pr, target_role=surf,
                        stage="initial", params={**_dp, "flat": True}))
                    emitted = True
                elif (isinstance(orientation, (list, tuple))
                      or str(orientation).strip().lower()
                      in {"upside_down", "on_side"}):
                    ops.append(LayoutOp(
                        op="orient", prop_role=pr, target_role=surf,
                        stage="initial", params={**_dp,
                                                 "orientation": orientation}))
                    emitted = True
        elif ikind in ("state_open", "state_closed"):
            art = _role_for_ref(ip.get("articulated", ""), sources)
            if art:
                target = 1.0 if ikind == "state_open" else 0.0
                op = LayoutOp(
                    op="set_state", prop_role=art,
                    params=({"state": target} if ikind == "state_open" else
                            {"state": target,
                             "tol": float(ip.get("threshold", 0.1))}),
                    stage="initial")
                (state_ops if ikind == "state_open" else post_state_ops).append(op)
                emitted = True
        elif (ikind == "cluttered"
              and ip.get("mode") in {
                  "cluster", "mixed_cluster", "compact", "scatter_around"}):
            # The initial renderer builds the cluster; no op needed.
            emitted = True
        elif ikind in {"randomize_pose", "randomized_pose"}:
            # Applied by the initial renderer after seating; not a spatial relation.
            emitted = True
        if not emitted:
            print(f"[layout_solver] init_decl dropped kind={ikind!r} "
                  f"params={ip!r} (unresolved ref or non-contact kind) — "
                  f"initial degrades to plain scatter",
                  file=sys.stderr, flush=True)

    ops[:0] = state_ops
    ops.extend(post_state_ops)

    # A movable prop used only as a target (a tray holding a plate) would float
    # at the origin; place it on the base surface first. set_state does not
    # place its prop, so an opened-only microwave still needs grounding.
    subject_roles = {op.prop_role for op in ops if op.op != "set_state"}
    base_surface = next(
        (s.role for s in sources if getattr(s, "kind", "") == "preset"), None)
    if base_surface is not None:
        floating = [
            op.target_role for op in ops
            if op.target_role and op.target_role not in subject_roles
            and op.target_role != base_surface
            and getattr(src_by_role.get(op.target_role), "kind", "")
            in ("construct", "scene_native")
            # Scene fixtures (sink, microwave) are welded in place; a movable
            # scene_native bowl still needs grounding.
            and not _is_scene_fixture(plan, op.target_role, sources)
        ]
        for r in dict.fromkeys(floating):  # de-dup, keep order
            ops.insert(0, LayoutOp(op="on", prop_role=r,
                                   target_role=base_surface, stage="goal",
                                   params={"inferred_support": True}))
    # Set by recovery when re-seeding does not fix a packed layout: widen every
    # gap one notch.
    if bool((getattr(plan, "metadata", None) or {}).get("ir_delta_gap")):
        _WIDEN = {"touching": "safe", "safe": "one_footprint"}

        def _widened(op):
            if op.op == "scatter" and not op.gap:
                return dataclasses.replace(op, gap="safe")  # default is ~mm
            if op.gap in _WIDEN and op.op in ("scatter", "beside", "stack"):
                return dataclasses.replace(op, gap=_WIDEN[op.gap])
            return op

        ops = [_widened(op) for op in ops]
    return _order_support_first(ops)


def _is_scene_fixture(plan: TaskPlan, role: str, sources=()) -> bool:
    """True if ``role``'s plan asset is a welded scene fixture (``properties['scene_fixture']``)."""
    handle = next((getattr(source, "handle_name", "") for source in sources
                   if getattr(source, "role", "") == role), "")
    for a in getattr(plan, "assets", None) or ():
        if (getattr(a, "handle_name", "") in (role, handle)
                or getattr(a, "role", "") == role):
            return bool((getattr(a, "properties", None) or {})
                        .get("scene_fixture"))
    return False


def _order_support_first(ops: List[LayoutOp]) -> List[LayoutOp]:
    """Stable reorder so every op runs after the ops that place its target.

    Otherwise moving a support later would knock its load off. Raises
    SpecBuildError on a cyclic support graph.
    """
    placers: dict = {}
    for i, o in enumerate(ops):
        if o.op != "set_state" and o.prop_role:  # set_state does not place
            placers.setdefault(o.prop_role, set()).add(i)
    deps = [
        {j for j in placers.get(o.target_role or "", ()) if j != i}
        for i, o in enumerate(ops)
    ]
    out: List[LayoutOp] = []
    done: set = set()
    pending = list(range(len(ops)))
    while pending:
        i = next((k for k in pending if deps[k] <= done), None)
        if i is None:
            cyc = ", ".join(
                f"{ops[k].op} {ops[k].prop_role}->{ops[k].target_role}"
                for k in pending)
            raise SpecBuildError(
                f"layout: cyclic support dependency — supports cannot be "
                f"ordered before their dependents among [{cyc}]")
        pending.remove(i)
        done.add(i)
        out.append(ops[i])
    return out
