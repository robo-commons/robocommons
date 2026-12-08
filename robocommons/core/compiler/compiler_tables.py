"""Shared pieces of the scene compiler, which turns a TaskSpec into task-class source.

The compiler is three modules. ``scene_compiler.emit_class`` assembles the
class, ``compiler_render`` renders its methods, and this module holds the
tables and small helpers both use. ``scene_compiler`` re-exports these names;
they start with ``_`` because they are internal to the compiler, not to this
file.

Each layout op (place on, stack, scatter, ...) is emitted along one of two
paths:

1. Framework verbs. The emitted code calls the framework's own placement
   method, such as ``self.cup.place_on(self.table)`` on RoboEval.
2. Measured placement. When the framework's ``placement_style()`` is
   ``"measured_raw"`` (LIBERO, MolmoSpaces), the code finds each body by name
   with ``measured_prop_for`` and places it with ``core.placement_ops``. The
   goal is then re-checked with the matching ``placement_ops`` read
   (``is_on``, ``is_inside``, ...). ``placement_verbs()`` can move single ops
   back to path 1.

Sections, in order: what the compiler returns; the tables for each path;
helpers that read the TaskSpec; goal checks; writing the class text; and the
final check that the emitted code parses and passes the codegen guards.
"""
from __future__ import annotations

import ast
from contextlib import suppress
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

from robocommons.core.compiler.task_spec import (
    SourceSpec,
    TaskSpec,
)
from robocommons.core.compiler.constraint_templates import (
    _extract_check_body,
    assert_safe_predicate_body,
    list_kinds,
    needs_partition_helper,
    render_check_body,
)


# ── What the compiler returns ────────────────────────────────────────────────


class CompileError(RuntimeError):
    """The compiler could not emit a correct task: the TaskSpec cannot be
    compiled (e.g. a predicate with no body), or the emitted code does not
    parse or trips a codegen guard (:func:`_enforce_postcondition`)."""


@dataclass(frozen=True)
class CompiledTask:
    """What ``emit_class`` returns: parseable, guard-clean task-class source
    plus the names and paths needed to load and save it."""

    code: str
    task_name: str
    class_name: str
    preset_path: str = ""
    module_imports: List[str] = field(default_factory=list)
    ep_meta: Dict[str, Any] = field(default_factory=dict)
    """The IR's resolved seed, preset, sources and layout ops
    (:func:`_build_ep_meta`), for episode metadata. The same dict is
    embedded in the code as the class constant ``_IR_PROVENANCE``, so later
    readers can take it from the class."""


# ── Path 1: the framework's own placement verbs (RoboEval) ───────────────────


# Prop-level relational primitives (called on a prop instance).
_PROP_OPS = {"on", "stack", "beside", "inside", "orient", "rotate"}


# Env-level batch primitives (called on self, take the whole prop list).
_ENV_OPS = {"scatter", "line", "grid", "cluster_by"}


# op -> (receiver, primitive method) for every emitted call on PlacementMixin
# ("prop") or GeometryMixin ("env").
_OP_PRIMITIVE_METHODS = {
    "on": ("prop", "place_on"),
    "stack": ("prop", "stack_on"),
    "beside": ("prop", "place_beside"),
    "inside": ("prop", "place_inside"),
    "scatter": ("env", "scatter_on"),
    "grid": ("env", "place_in_grid"),
    "line": ("env", "place_in_line"),
    "cluster_by": ("env", "arrange_clusters"),
    # "articulated": the framework's articulated prop base, not PlacementMixin.
    "set_state": ("articulated", "set_state"),
}


# RoboEval's env/metric/preset glue, as code fragments rather than names because
# the metric calls have framework-specific signatures (indents equal _IND). A
# framework's env_hooks() override must be complete, not merged per key, since
# inheriting RoboEval's engine calls would break another framework. "" opts out.
_ENV_HOOKS_DEFAULT = {
    "metric_init": (
        "self._metric_init(\n"
        "    track_slippage=True,\n"
        "    slip_objects=self._items(),\n"
        "    robot=self.robot,\n"
        "    track_collisions=True,\n"
        ")"
    ),
    "metric_step": "self._metric_step()",
    "metric_stage": "self._metric_stage({idx}, {cond})",
    "metric_finalize": (
        "self._final_metrics = self._metric_finalize(\n"
        "    success_flag={success}, target_distance={{}},\n"
        ")"
    ),
    "reset_super": "super()._on_reset()",
    "preset_get": "self._preset.get_props({cls})[{index}]",
    "mojo_handle": "self._mojo",
}


# Lifecycle entrypoint names, overridable per framework like env_hooks. Defined
# in robocommons.core.framework and re-exported for the compiler modules.
from robocommons.core.framework import _LIFECYCLE_DEFAULT  # noqa: F401  (re-export)


# ── Path 2: measured placement with placement_ops (LIBERO, MolmoSpaces) ──────


# Sentinel for an op the harness places itself (measured_prop_for + placement_ops)
# instead of a framework verb. Raw-capable frameworks default every op to it;
# their placement_verbs move individual ops back to framework verbs.
_MEASURED = ("measured", None)


# op-kind → robocommons.core.placement_ops verb for the measured_raw body.
_RAW_OPS = {"on": "place_on", "stack": "stack_on", "beside": "place_beside",
            "inside": "place_inside", "orient": "place_oriented",
            "rotate": "place_rotated"}


# multi-prop op-kind → placement_ops arrangement verb. cluster_by is not supported
# raw: its partition reads asset attributes a raw body name does not carry.
_RAW_GROUP_OPS = {"scatter": "scatter_on", "grid": "place_in_grid",
                  "line": "place_in_line"}


# goal-op kind → the measured check _render_checks_raw emits (a stack is on its
# base; an arrangement has every instance on it).
_RAW_CHECKS = {"on": "is_on", "stack": "is_on", "scatter": "is_on",
               "grid": "is_on", "line": "is_on", "inside": "is_inside",
               "beside": "is_beside", "orient": "is_oriented",
               "rotate": "is_rotated"}


# predicate kind → the ``_detail`` key prefixes _render_checks_raw emits for it,
# for its parity gate (op folding can leave a predicate with no read). Keys are
# f"{op}:{p}->{t}" or, for special branches, f"{op}:{p}". Unlisted kinds
# (reads, cluttered, groups_*) have no raw read.
_RAW_CHECK_PREFIXES = {
    "on_surface": ("on:", "scatter:", "grid:", "line:"),
    "oriented": ("orient:",),
    "rotated": ("rotate:",),
    "inside": ("inside:",),
    "beside": ("beside:",),
    "stacked_on": ("stack:",),
    "state_open": ("set_state:",),
    "state_closed": ("set_state:",),
    "released": ("released:",),
}


# Canonical parameter holding each predicate's judged subject(s).  The
# expander's references list omits list-valued fields, including ``props``.
_RAW_SUBJECT_FIELDS = {
    "on_surface": "props",
    "oriented": "prop",
    "rotated": "prop",
    "inside": "prop",
    "beside": "prop",
    "stacked_on": "top",
    "state_open": "articulated",
    "state_closed": "articulated",
    "released": "props",
}


def _raw_names(ir: TaskSpec, role: str) -> List[str]:
    """Unique per-instance body names for a raw role across all sources.

    A second role of the same class continues the numbering, so two ``Plate``
    roles bind ``Plate`` and ``Plate_1`` rather than the same body.

    Assumes copies are named ``<base>_<i>``; a scene named otherwise
    fails loudly in measured_prop_for."""
    src = ir.source_for(role)
    base = (src.cls if src is not None and getattr(src, "cls", None) else role)
    n = int(getattr(src, "count", 1) or 1) if src is not None else 1
    offset = 0
    for other in getattr(ir, "sources", ()):
        if other is src:
            break
        if other.cls == base:
            offset += int(getattr(other, "count", 1) or 1)
    return [base if i == 0 else f"{base}_{i}"
            for i in range(offset, offset + n)]


def _raw_name(ir: TaskSpec, role: str) -> str:
    """The first (or only) instance name of a raw role."""
    return _raw_names(ir, role)[0]


def _raw_ctx_line(ir: TaskSpec, env_expr: str) -> str:
    """The ``_ctx = raw_scene_context(...)`` preamble, once per raw layout, with the manifest workspace."""
    try:
        ws = dict((getattr(ir.plan, "metadata", None) or {})
                  .get("workspace") or {}) or None
    except Exception:
        ws = None
    return (f"_ctx = raw_scene_context(active_framework(), {env_expr}, "
            f"workspace={ws!r})")


def _raw_cosettle_lines(ir: TaskSpec, env_expr: str) -> List[str]:
    """Stage-closing co-settle for raw movables.

    Repeated settle passes (a late drop disturbs settled props), then
    ``quiesce_props``, since nonconvex meshes can chatter in contact indefinitely."""
    movable_names = [nm for s in (getattr(ir, "sources", None) or [])
                     if s.kind in ("construct", "scene_native")
                     for nm in _raw_names(ir, s.role)]
    if not movable_names:
        return []
    return [
        f"_movables = [measured_prop_for(active_framework(), {env_expr}, "
        f"_nm, context=_ctx) for _nm in {movable_names!r}]",
        "for _pass in range(3):",
        "    for _p in _movables:",
        "        _p.settle_until_static()",
        "    if all(_p.is_static() for _p in _movables):",
        "        break",
        "quiesce_props(_movables)",
    ]


# ── Reading the TaskSpec ───────────────────────────────────────────────────────


def _stage_ops(ir: TaskSpec, stage: Optional[str]):
    return [o for o in ir.layout if stage is None or o.stage == stage]


def _style_stages(ir: TaskSpec) -> List:
    """The stages to emit: ``ir.effective_stages()``."""
    return ir.effective_stages()


def _staged_predicate_names(ir: TaskSpec) -> List[str]:
    """The goal-predicate names referenced by the effective stages, in first-seen
    order (deduped). emit_class emits a _check_<name> for each."""
    out: List[str] = []
    for st in _style_stages(ir):
        if st.predicate_name not in out:
            out.append(st.predicate_name)
    return out


def _ir_seed(ir) -> int:
    """The IR's determinism seed for emitted stochastic draws."""
    try:
        return int(getattr(ir, "seed", 0) or 0)
    except Exception:
        return 0


def _prop_target_expr(ir: TaskSpec, role: str, index: Optional[int] = None) -> str:
    """``self.<handle>`` for a role, or ``self.<handle>[i]`` when an index is
    given (a single instance of a multi-count role)."""
    src = ir.source_for(role)
    handle = src.handle_name if src else role
    if index is not None:
        return f"self.{handle}[{int(index)}]"
    return f"self.{handle}"


def _is_list_role(ir: TaskSpec, role: str, index: Optional[int] = None) -> bool:
    """True if the role is a list: count > 1 and no index given."""
    if index is not None:
        return False
    src = ir.source_for(role)
    return bool(src and src.count > 1)


def _primary_surface_role(ir: TaskSpec) -> Optional[str]:
    """The surface a default initial-scatter should target: the target of the
    first goal ``on``/``scatter`` op, else the first preset-kind source."""
    for op in ir.layout:
        if op.stage == "goal" and op.op in ("on", "scatter") and op.target_role:
            return op.target_role
    for s in ir.sources:
        if s.kind == "preset":
            return s.role
    return None


def _base_surface_role(ir: TaskSpec) -> Optional[str]:
    """The preset surface for the default initial scatter, else the goal target.

    Not a movable goal target such as a tray: too small, and it would pre-satisfy the goal."""
    for s in ir.sources:
        if s.kind == "preset":
            return s.role
    return _primary_surface_role(ir)


def _movable_handles(ir: TaskSpec) -> List[SourceSpec]:
    """Movable sources: constructed props plus name-bound scene props (``scene_native``)."""
    return [s for s in ir.sources if s.kind in ("construct", "scene_native")]


def _is_factory_source(s: SourceSpec) -> bool:
    """True for a factory-built source (e.g. SemanticCube) constructed from a content kwarg."""
    return bool((getattr(s, "construction_recipe", None) or {}).get(
        "is_factory_constructed")) and bool(
        (s.construction_recipe or {}).get("driver_kwargs"))


def _factory_content(s: SourceSpec) -> List[str]:
    """Per-instance driver content for a factory source (e.g. a word's letters) from the plan.

    Raises CompileError when the plan gives none; the core never invents content."""
    if s.content:
        content = [str(c) for c in s.content][: s.count]
        if content:
            return content
    raise CompileError(
        f"factory source {s.role!r} has no plan-supplied content — the neutral "
        f"core cannot invent per-instance content (an uppercase-letter default "
        f"only holds for one asset family); diverting to the free-form lane")


def _partition_dim_for_role(ir: TaskSpec, role: str) -> Optional[str]:
    """The dim (e.g. ``color``) a ``cluster_by`` op groups ``role`` by, or None."""
    for op in ir.layout:
        if op.op == "cluster_by" and op.prop_role == role:
            d = str((op.params or {}).get("partition_by", "")).strip()
            if d.isidentifier():
                return d
    return None


# ── Goal checks ──────────────────────────────────────────────────────────────


#: The canonical constraint kinds, from the template registry.
_CANONICAL_KINDS = frozenset(list_kinds())


#: Canonical kinds whose body calls the generated self._partition_by_<dim>() helper.
_PARTITION_KINDS = frozenset(k for k in _CANONICAL_KINDS if needs_partition_helper(k))


def _assert_pure_body(body: str, name: str) -> None:
    """``assert_safe_predicate_body``, raising CompileError instead of ValueError."""
    try:
        assert_safe_predicate_body(body, name)
    except ValueError as exc:
        raise CompileError(str(exc)) from exc


def _predicate_body(p, asset_descs, *, native_orientation=False) -> str:
    """The ``_check`` body for one predicate.

    Canonical kinds render from the curated template; other kinds use the
    predicate's rendered_code. Raises CompileError if neither works."""
    kind = (p.kind or "").strip()
    if kind in _CANONICAL_KINDS:
        # partition kinds also get a _partition_by_<dim>() helper from _render_checks.
        try:
            params = getattr(p, "params", {}) or {}
            template = None
            if native_orientation:
                from robocommons.core.compiler.native_bindings import orientation_predicate_template
                template = orientation_predicate_template(kind, params)
            return render_check_body(kind, params, asset_descs, predicate_template=template)
        except ValueError as exc:
            raise CompileError(
                f"could not render canonical predicate {p.name!r} "
                f"(kind={kind!r}): {exc}"
            ) from exc
    raw = (p.rendered_code or "").strip()
    if not raw:
        raise CompileError(
            f"predicate {p.name!r} has neither a canonical kind nor rendered_code "
            f"— nothing to emit. Canonical kinds: {sorted(_CANONICAL_KINDS)}."
        )
    return _extract_check_body(raw, p.name)


def _render_partition_helpers(ir: TaskSpec, asset_descs) -> List[str]:
    """One ``_partition_by_<dim>(self)`` helper per dim used by a staged groups_* predicate.

    Groups the first multi-count prop's instances by ``get_<dim>()``, else the
    ``<dim>`` attribute (e.g. ``target_label``)."""
    pred_by_name = {p.name: p for p in ir.plan.predicates}
    if not asset_descs:
        # with no assets the helper would reference a handle that does not exist.
        raise CompileError(
            "partition helper requires at least one asset descriptor")
    container = next(
        (a.handle_name for a in asset_descs if getattr(a, "count", 1) > 1),
        asset_descs[0].handle_name,
    )
    dims: List[str] = []
    for name in _staged_predicate_names(ir):
        p = pred_by_name.get(name)
        if p is None or (p.kind or "").strip() not in _PARTITION_KINDS:
            continue
        pb = (getattr(p, "params", {}) or {}).get("partition_by", "color")
        if not (isinstance(pb, str) and pb.isidentifier()):
            raise CompileError(
                f"groups predicate {name!r}: partition_by must be an identifier, "
                f"got {pb!r}"
            )
        if pb not in dims:
            dims.append(pb)
    methods: List[str] = []
    for dim in dims:
        # A direct p.get_<dim>() call, not getattr, so the observability gate can
        # see the identity read statically; falls back to the <dim> attribute.
        body = (
            "groups = {}\n"
            f"for p in self.{container}:\n"
            f"    key = p.get_{dim}() if hasattr(p, 'get_{dim}') "
            f"else getattr(p, '{dim}', None)\n"
            "    groups.setdefault(key, []).append(p)\n"
            "return groups"
        )
        methods.append(f"def _partition_by_{dim}(self):\n" + _indent(body, 1))
    return methods


# ── Writing the class text ───────────────────────────────────────────────────


_IND = "    "  # 4-space indent unit


def _indent(body: str, levels: int = 1) -> str:
    """Indent every non-empty line of ``body`` by ``levels`` units."""
    pad = _IND * levels
    out = []
    for line in body.splitlines():
        out.append(pad + line if line.strip() else "")
    return "\n".join(out)


def _bool(v: bool) -> str:
    return "True" if v else "False"


def _preset_path_expr(ir: TaskSpec) -> str:
    """``PRESETS_PATH / "<sub>" / "<name>.yaml"`` for the preset; '' when there is none.

    Keeps the subdirectory so the name is unambiguous, and no absolute path."""
    name = (ir.preset or "").strip()
    if not name:
        return ""
    parts = [seg for seg in name.replace("\\", "/").split("/") if seg]
    if parts and not parts[-1].endswith(".yaml"):
        parts[-1] = parts[-1] + ".yaml"
    return " / ".join(["PRESETS_PATH"] + [repr(p) for p in parts])


def _build_ep_meta(ir: TaskSpec) -> Dict[str, Any]:
    """The IR's resolved seed, preset, sources and layout ops as plain literals, empty fields dropped."""
    return {
        "compiler": "scene_compiler.emit_class",
        "seed": int(ir.seed),
        "preset": ir.preset or "",
        "sources": [
            {"role": s.role, "cls": s.cls, "count": int(s.count),
             "kind": s.kind}
            for s in ir.sources
        ],
        "layout": [
            {k: v for k, v in (
                ("op", op.op), ("prop_role", op.prop_role),
                ("target_role", op.target_role), ("direction", op.direction),
                ("gap", op.gap), ("stage", op.stage),
                ("prop_index", op.prop_index),
                ("target_index", op.target_index),
                ("params", dict(op.params or {})),
            ) if v not in ("", None, {})}
            for op in ir.layout
        ],
    }


# ── Checking the output ──────────────────────────────────────────────────────


def _enforce_postcondition(code: str, ir: TaskSpec) -> None:
    """Raise CompileError unless ``code`` parses and passes every codegen guard.

    Parses first because the guard scan returns [] on a SyntaxError."""
    try:
        tree = ast.parse(code)
    except SyntaxError as exc:
        raise CompileError(
            f"emit_class produced unparseable code at line {exc.lineno}: "
            f"{exc.msg}\n--- emitted ---\n{code}"
        ) from exc

    # No duplicate methods: a later def would shadow the compiler's own (e.g. an
    # _on_reset without the _metric_init call).
    for cls_node in tree.body:
        if not isinstance(cls_node, ast.ClassDef):
            continue
        seen_methods: dict = {}
        for m in cls_node.body:
            if isinstance(m, (ast.FunctionDef, ast.AsyncFunctionDef)):
                if m.name in seen_methods:
                    raise CompileError(
                        f"emit_class produced a DUPLICATE method {m.name!r} in "
                        f"class {cls_node.name} — a later def would shadow the "
                        f"compiler's own."
                    )
                seen_methods[m.name] = True

    from robocommons.validation.codegen_guards import (
        scan_for_anti_patterns,
        format_findings_for_fix_prompt,
    )

    # Inputs for the data-driven guards. preset_provided comes from the
    # instantiation pattern, not `kind`, so a wrong kind cannot hide a violation.
    from robocommons.core.compiler.task_spec import _is_preset_pattern
    preset_provided = frozenset(
        s.cls for s in ir.sources
        if s.cls and _is_preset_pattern(s.instantiation_pattern)
    )
    registered_modules = {
        s.cls: s.import_path for s in ir.sources if s.cls and s.import_path
    }
    # Trust the descriptor's own framework_imports() roots in the import-root
    # guard; the pseudo-name keys never match a class, only the values matter.
    with suppress(Exception):
        from robocommons.core.framework import active_framework
        _fwi = getattr(active_framework(), "framework_imports", None)
        if callable(_fwi):
            for _i, _line in enumerate(_fwi()):
                _toks = str(_line).replace(",", " ").split()
                if _toks[:1] in (["from"], ["import"]) and len(_toks) > 1:
                    registered_modules.setdefault(
                        f"__fw_import_{_i}", _toks[1])
    findings = scan_for_anti_patterns(
        code,
        task_name=ir.plan.task_name,
        emit_telemetry=False,
        preset_provided=preset_provided,
        registered_modules=registered_modules,
    )
    if findings:
        raise CompileError(
            "emit_class output tripped codegen_guards (NOT correct-by-"
            "construction — a template or compiler bug):\n"
            + format_findings_for_fix_prompt(findings)
            + f"\n--- emitted ---\n{code}"
        )
