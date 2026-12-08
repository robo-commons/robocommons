"""Goal rendering for :class:`ManifestExpander`: goal declarations become
predicates with rendered check code, and the goal-state strategy is chosen."""
from __future__ import annotations

from typing import Any, Dict, List

from robocommons.core.compiler.constraint_templates import get_template, requires_goal_state
from robocommons.core.compiler.task_plan import (
    AssetDescriptor,
    GoalStateSpec,
    PredicateDescriptor,
)
# Circular import: manifest_expander imports this module after defining its helpers.
from robocommons.core.intake.manifest_expander import (
    _resolve_props_reference,
)


class _ConstraintExpansionMixin:
    def _expand_constraints(
        self,
        constraints: tuple,
        asset_descs: List[AssetDescriptor],
    ) -> List[PredicateDescriptor]:
        out: List[PredicateDescriptor] = []
        sequence_targets = set()
        # Repeated kinds are named kind, kind_2, kind_3, ... so the
        # duplicate-name check in TaskPlan.validate accepts them.
        name_counts: dict[str, int] = {}
        # A stacked_on bottom is the stack base unless another stacked_on puts it
        # on top of something. Stored in params so both renderers agree.
        from robocommons.core.compiler.constraint_templates import canon_ref as _canon
        _stack_tops = {
            _canon(d.params.get("top"))
            for d in constraints
            if d.kind == "stacked_on" and d.params.get("top")
        }
        for decl in constraints:
            if decl.kind == "stacked_on":
                from robocommons.core.compiler.constraint_templates import match_asset_instance
                top, top_i = match_asset_instance(decl.params.get("top"), asset_descs)
                bottom, bottom_i = match_asset_instance(
                    decl.params.get("bottom"), asset_descs)
                if top is bottom and top is not None and int(top.count or 1) > 1:
                    if top_i is None and bottom_i is not None:
                        decl.params["top"] = f"{top.handle_name}_1"
                    elif bottom_i is None and top_i is not None:
                        decl.params["bottom"] = f"{bottom.handle_name}_1"
            if (decl.kind == "stacked_on"
                    and _canon(decl.params.get("bottom")) in _stack_tops):
                decl.params["bottom_is_base"] = False
            try:
                template = get_template(decl.kind)
            except ValueError:
                # Unknown kind: a novel relation. Keep its params verbatim;
                # ir_builder sends the task to the free-form author.
                seen = name_counts.get(decl.kind, 0)
                name_counts[decl.kind] = seen + 1
                _nm = decl.kind if seen == 0 else f"{decl.kind}_{seen + 1}"
                from robocommons.core.compiler.constraint_templates import SpatialClass
                out.append(PredicateDescriptor(
                    name=_nm,
                    kind=decl.kind,
                    spatial_class=SpatialClass.NONE,
                    references=[v for v in decl.params.values()
                                if isinstance(v, str)],
                    rendered_code=(
                        f"    # NOVEL predicate kind {decl.kind!r} — no "
                        f"registered template. The free-form author must "
                        f"compose a MEASURED _success conjunct for it and "
                        f"declare it under novel_relations.\n"
                        f"    # intent params: {dict(decl.params)!r}\n"
                    ),
                    goal_invariant=f"{decl.kind}({dict(decl.params)!r})",
                    params=dict(decl.params),
                ))
                continue

            # Two sequences on one collection would both start at index 0 and
            # conflict; reject rather than invent an order.
            if template.sequence_params and decl.params.get("props"):
                target = (decl.kind, repr(decl.params["props"]))
                if target in sequence_targets:
                    raise ValueError(
                        f"duplicate {decl.kind!r} sequence for "
                        f"props={decl.params['props']!r}; use one ordered "
                        "word/text sequence, or express per-object identity "
                        "as distinct measured selectors"
                    )
                sequence_targets.add(target)

            missing = [f for f in template.required_fields if f not in decl.params]
            if missing:
                raise ValueError(
                    f"manifest constraint {decl.kind!r} missing required "
                    f"fields: {missing}. Template requires: "
                    f"{template.required_fields}, optional: "
                    f"{template.optional_fields}"
                )

            from robocommons.core.compiler.constraint_templates import (
                _COLLECTION_HANDLE_FIELDS, _SINGLE_HANDLE_FIELDS,
            )
            _ref_fields = _COLLECTION_HANDLE_FIELDS | _SINGLE_HANDLE_FIELDS
            references: List[str] = []
            resolved_params: Dict[str, Any] = {}
            for key, val in decl.params.items():
                # Strings that resolve to a handle are asset references; the
                # rest pass through verbatim.
                if isinstance(val, str):
                    try:
                        ref = _resolve_props_reference(val, asset_descs)
                        resolved_params[key] = ref
                        references.append(val)
                        continue
                    except ValueError:
                        # Identifiers ("red_cubes") may name subgroups bound
                        # later; anything else would render invalid Python.
                        if key in _ref_fields and not str(val).isidentifier():
                            raise ValueError(
                                f"constraint {decl.kind!r} field {key!r}: "
                                f"reference {val!r} matches no declared asset "
                                f"(handles: {[a.handle_name for a in asset_descs]})"
                            )
                resolved_params[key] = val

            seen = name_counts.get(decl.kind, 0)
            name_counts[decl.kind] = seen + 1
            name = decl.kind if seen == 0 else f"{decl.kind}_{seen + 1}"

            rendered = self._render_predicate_template(
                template=template,
                resolved_params=resolved_params,
                asset_descs=asset_descs,
            )

            out.append(PredicateDescriptor(
                name=name,
                kind=decl.kind,
                spatial_class=template.spatial_class,
                references=references,
                rendered_code=rendered,
                goal_invariant=template.goal_invariant.format(
                    **{k: (v if not isinstance(v, str) else v) for k, v in decl.params.items()}
                ) if "{" in template.goal_invariant else template.goal_invariant,
                params=dict(decl.params),
            ))
        return out

    def _render_predicate_template(
        self,
        template,
        resolved_params: Dict[str, Any],
        asset_descs: List[AssetDescriptor],
    ) -> str:
        """The template's predicate code, filled from resolved params plus defaults.

        Deterministic. Must stay in step with constraint_render._fill_field,
        the compiler's renderer of the same templates. Raises ValueError for
        an unfilled placeholder.
        """
        # {table_ref}: the support fixture from the declared surface-role asset,
        # resolved as the compiler does; ``self.table`` only without one.
        try:
            from robocommons.core.compiler.constraint_templates import _resolve_table_ref
            _table_ref = _resolve_table_ref(resolved_params, asset_descs, template.kind)
        except Exception:
            # The framework names the surface-top accessor (RoboEval: "table_top").
            from robocommons.core.compiler.constraint_templates import _surface_top
            _table_ref = f"self.table.{_surface_top()}"
        # Numeric defaults share one source with _fill_field so they cannot drift.
        from robocommons.core.compiler.constraint_templates import (
            _NUMERIC_DEFAULTS, _numeric_default,
        )
        defaults = {
            **{k: _numeric_default(template.kind, k)
               for k in _NUMERIC_DEFAULTS},
            "table_ref": _table_ref,  # stacked_on / inside support fixture
            "any_prop": (
                asset_descs[0].handle_name if asset_descs else "cubes"
            ),
            "partition": resolved_params.get("partition_by", "color"),
        }
        params = {**defaults, **resolved_params}
        # The manifest says ``partition_by``; templates use ``{partition}``.
        if "partition_by" in params:
            params["partition"] = params["partition_by"]
        # {surface_ref}: the resolved surface handle itself, through the same
        # helper _fill_field uses.
        if "surface" in params and "surface_ref" not in params:
            from robocommons.core.compiler.constraint_templates import (
                canon_ref, resolve_surface_ref,
            )
            ref = str(params["surface"])
            bare = ref[5:] if ref.startswith("self.") else ref
            params["surface_ref"] = resolve_surface_ref(ref, canon_ref(bare), asset_descs)
        # {base_support}: the stack base must itself rest on the surface (a
        # knocked-off stack must not pass); empty for a mid-tower bottom.
        if ("{base_support}" in template.predicate_template
                and "base_support" not in params):
            if params.get("bottom_is_base", True) and "bottom" in params:
                from robocommons.core.compiler.constraint_templates import render_base_support
                params["base_support"] = render_base_support(
                    params["bottom"], params["table_ref"],
                )
            else:
                params["base_support"] = ""
        # {orientation}: a token or quaternion literal, from `orientation` or `target_quat`.
        if "{orientation}" in template.predicate_template:
            _o = params.get("orientation", params.get("target_quat"))
            if isinstance(_o, str):
                from robocommons.core.placement_ops import _norm_orientation_token
                params["orientation"] = repr(_norm_orientation_token(_o))
            else:
                params["orientation"] = repr(
                    [float(x) for x in (_o or ())])
        # {face_dir}: the reads view direction; +Z (from above) until lowering
        # stamps the real one.
        if "{face_dir}" in template.predicate_template:
            from robocommons.core.compiler.constraint_render import _quat_fill
            params["face_dir"] = _quat_fill(
                params.get("face_dir") or [0.0, 0.0, 1.0],
                template.kind, "face_dir")
        # {verify}/{labels}: the idiom method and labels stamped at provisioning.
        # If unstamped, use a placeholder instead of raising: reads tasks go to the
        # free-form author, so the placeholder is never emitted.
        if "{verify}" in template.predicate_template:
            from robocommons.core.compiler.constraint_render import _fill_field
            try:
                params["verify"] = _fill_field(
                    template.kind, "verify", params, asset_descs)
            except ValueError:
                params["verify"] = "reads_agent_authored"
        if "{labels}" in template.predicate_template:
            from robocommons.core.compiler.constraint_render import _fill_field
            try:
                params["labels"] = _fill_field(
                    template.kind, "labels", params, asset_descs)
            except ValueError:
                params["labels"] = params.get("labels") or ["_"]
        if "{check_opts}" in template.predicate_template \
                and "check_opts" not in params:
            # oriented/rotated: optional tol_deg/signed keywords, rendered the
            # same way compiler_render emits them for the compiled check.
            from robocommons.core.compiler.constraint_render import _fill_field
            params["check_opts"] = _fill_field(
                template.kind, "check_opts", params, asset_descs)
        if "{direction}" in template.predicate_template \
                and "direction" not in params:
            # No direction means any side (is_beside's own default).
            params["direction"] = None
        try:
            return template.predicate_template.format(**params)
        except KeyError as exc:
            raise ValueError(
                f"constraint template {template.kind!r} predicate_template "
                f"references missing placeholder {exc}. Resolved params: "
                f"{sorted(params.keys())}"
            ) from exc

    def _resolve_goal_state(
        self,
        predicates: List[PredicateDescriptor],
        *,
        override: Any,
        manifest_intent: str,
    ) -> GoalStateSpec:
        """The goal-state spec: ``override`` if given, else ``"on_reset_stage"`` when any
        predicate needs a goal layout (spatial or novel), else ``"none"``."""
        if override is not None:
            strategy = override
        else:
            strategy = (
                "on_reset_stage"
                if any(requires_goal_state(p.spatial_class)
                       or (p.params or {}).get("novel") is True
                       for p in predicates)
                else "none"
            )

        invariants = [p.goal_invariant for p in predicates if p.goal_invariant]
        return GoalStateSpec(
            strategy=strategy,
            invariants=invariants,
            description=(
                f"Goal layout: {manifest_intent}. Constraints all satisfied "
                f"({len(invariants)} invariants)."
            ),
        )
