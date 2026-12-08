"""Renders the methods of a compiled task class for :mod:`scene_compiler`.

``scene_compiler.emit_class`` assembles the class and calls the
``_render_*`` functions here for its imports, ``_initialize_env``, the layout
of each reset stage, the checks and ``_success``. Shared tables and helpers
come from :mod:`compiler_tables`.

Every read of the active framework goes through ``_sc().active_framework()``,
which looks up the ``scene_compiler`` module at call time. Import ``scene_compiler``
before calling a renderer; ``_sc`` raises KeyError otherwise. Layout ops take
one of the two paths described in :mod:`compiler_tables`: framework verbs,
or measured placement with ``core.placement_ops``. ``_render_layout_block``
picks the path for a whole stage and ``_render_op`` for a single op.

Sections, in order:

- The active framework's overrides: placement style and op verbs, env glue
  fragments and the env handle, lifecycle names, required stub methods.
- Imports and props: the import lines, ``_initialize_env`` and the list of
  movable props.
- Layout ops with framework verbs: one stage's ops as a method body, and
  each op as a framework verb call.
- Layout ops with measured placement: the same with ``measured_prop_for``
  and ``placement_ops``, plus the per-episode rng.
- The initial stage: the default scatter or authored ops, pre-completed
  subgoals, and named identities aimed at the policy view at t0.
- Goal checks and success: one check method per staged predicate
  (``_check_<name>`` by default) and ``_success``.
- Companion code: the framework's code emitted beside the task, and
  ``splice_companions`` for code the authoring model wrote.
"""
from __future__ import annotations

import dataclasses
import re
from typing import Dict, List, Optional

from robocommons.core.compiler.task_spec import (
    LayoutOp,
    SourceSpec,
    TaskSpec,
)
import sys as _sys_facade


from robocommons.core.compiler.compiler_tables import (
    CompileError,
    _ENV_HOOKS_DEFAULT,
    _ENV_OPS,
    _IND,
    _MEASURED,
    _OP_PRIMITIVE_METHODS,
    _PROP_OPS,
    _RAW_CHECK_PREFIXES,
    _RAW_SUBJECT_FIELDS,
    _RAW_CHECKS,
    _RAW_GROUP_OPS,
    _RAW_OPS,
    _assert_pure_body,
    _base_surface_role,
    _bool,
    _factory_content,
    _indent,
    _is_factory_source,
    _is_list_role,
    _movable_handles,
    _partition_dim_for_role,
    _predicate_body,
    _prop_target_expr,
    _raw_cosettle_lines,
    _raw_ctx_line,
    _raw_name,
    _raw_names,
    _render_partition_helpers,
    _stage_ops,
    _staged_predicate_names,
    _style_stages,
)


from robocommons.core.compiler.constraint_templates import _fill_field


# ── The active framework's overrides ─────────────────────────────────────────


def _sc():
    """Return the loaded ``scene_compiler`` module at call time."""
    return _sys_facade.modules["robocommons.core.compiler.scene_compiler"]


def _placement_style():
    """The framework's placement style, or None.

    ``'measured_raw'`` makes layout ops emit against the harness's raw placement
    (measured_prop_for + robocommons.core.placement_ops) instead of framework
    prop verbs, for frameworks with raw handles but no placement API."""
    try:
        fn = getattr(_sc().active_framework(), "placement_style", None)
        v = fn() if callable(fn) else None
        return str(v) if v else None
    except Exception:
        return None


def _op_methods() -> dict:
    """Map each op kind to its emitted (receiver, method).

    Under ``placement_style() == 'measured_raw'`` every op defaults to
    ``_MEASURED``. A framework's ``placement_verbs()`` overrides individual ops;
    a malformed override raises CompileError."""
    base = ({k: _MEASURED for k in (*_OP_PRIMITIVE_METHODS, "orient", "rotate")}
            if _placement_style() == "measured_raw" else _OP_PRIMITIVE_METHODS)
    fw = _sc().active_framework()
    getter = getattr(fw, "placement_verbs", None)
    try:
        override = getter() if callable(getter) else None
    except Exception:
        override = None
    if not override:
        return base
    # A bare-string value would index to a single char and emit `prop.l(...)`.
    for op, val in override.items():
        if not (isinstance(val, (tuple, list)) and len(val) == 2
                and all(isinstance(x, str) for x in val)):
            raise CompileError(
                f"placement_verbs()[{op!r}] must be a (receiver, method) pair of "
                f"two strings; got {val!r}. Declare it like {{'on': ('prop', 'place')}}."
            )
    return {**base, **override}


def _op_measured(op_kind: str) -> bool:
    """True when the harness places this op kind itself (measured raw
    placement) instead of calling a framework verb."""
    return _op_methods().get(op_kind) is _MEASURED


def _all_ops_measured(ir: TaskSpec, stage: Optional[str] = None) -> bool:
    """True when every op (of the stage) is measured; vacuously True with no ops."""
    return all(_op_measured(o.op) for o in _stage_ops(ir, stage))


def _any_ops_measured(ir: TaskSpec, stage: Optional[str] = None) -> bool:
    return any(_op_measured(o.op) for o in _stage_ops(ir, stage))


def _verb(op_kind: str) -> str:
    """The method name emitted for one IR op kind (framework-overridable)."""
    return _op_methods()[op_kind][1]


def _env_hooks() -> dict:
    """The env/metric glue fragments for the active framework.

    A non-None override must be complete: the defaults are RoboEval engine
    calls, and inheriting them into another framework compiles but breaks at
    rollout. A partial override or a raising getter is a CompileError."""
    fw = _sc().active_framework()
    getter = getattr(fw, "env_hooks", None)
    if getter is None:
        return _ENV_HOOKS_DEFAULT
    try:
        override = getter()
    except Exception as exc:
        raise CompileError(
            f"env_hooks() raised {type(exc).__name__}: {exc} — a "
            f"declared override that fails is a registration defect; "
            f"silently inheriting RoboEval's engine calls is not a "
            f"fallback (return None to BE RoboEval)."
        )
    if not override:
        return _ENV_HOOKS_DEFAULT
    missing = set(_ENV_HOOKS_DEFAULT) - set(override)
    if missing:
        raise CompileError(
            f"env_hooks() override is PARTIAL — missing {sorted(missing)}. Unspecified "
            f"keys would silently inherit RoboEval's engine calls; declare the COMPLETE "
            f"set so your framework's ABI is explicit (or return None to BE RoboEval)."
        )
    return {**_ENV_HOOKS_DEFAULT, **override}


def env_ref() -> str:
    """The emitted expression for the framework's env handle; it never raises.

    ``env_hooks()["mojo_handle"]`` is an attribute path such as ``self._env``
    (empty means ``self._env``). Emitted bare, it raises AttributeError on a
    framework where the task is the env and has no such attribute. So a
    ``self.<attr>`` handle is emitted as ``getattr(self, '<attr>', self)``:
    without the attribute, the task itself is the env. Every emitter reads
    the handle through here; a direct ``_env_hooks()["mojo_handle"]`` read in
    a new emit site brings the AttributeError back.

    Only the ``self.<attr>`` shape is wrapped, which is what every
    descriptor in the tree declares; another expression is emitted as is.
    The cost is fail-open: a mis-declared or renamed handle does not raise on
    first read but drives the task object. If that ever hides a real
    miss, emit an ``_env_of(self)`` helper that raises when the framework
    declared a handle the instance lacks.
    """
    expr = _env_hooks()["mojo_handle"] or "self._env"
    m = re.fullmatch(r"self\.(\w+)", expr.strip())
    return f"getattr(self, {m.group(1)!r}, self)" if m else expr


def _construct_expr(pattern: str) -> str:
    """A registry ``instantiation_pattern`` with its env handle read through :func:`env_ref`.

    Patterns bake the handle in (e.g. ``ColoredCube(self._mojo)``), but the
    handle is only known at emit time. The active framework's handle and the
    default ``self._mojo`` are substituted; the rest of the pattern is kept verbatim.
    """
    handles = {(_env_hooks()["mojo_handle"] or "").strip(),
               (_ENV_HOOKS_DEFAULT["mojo_handle"] or "").strip()} - {""}
    if not handles:
        return pattern
    alt = "|".join(re.escape(h) for h in sorted(handles, key=len, reverse=True))
    return re.sub(rf"(?<!\w)(?:{alt})(?!\w)", lambda _m: env_ref(), pattern)


def _hook(key: str, **fmt) -> str:
    """One filled env-glue fragment; an empty (opted-out) one becomes ``pass`` so the body parses."""
    t = _env_hooks()[key]
    filled = t.format(**fmt) if fmt else t
    return filled if filled.strip() else "pass"


def _lifecycle() -> dict:
    """The framework's lifecycle template merged per key over the defaults.

    A raising getter falls back to the defaults. An unknown key raises (from
    ``_merged_lifecycle``, outside the try), since a typo would compile and
    dispatch nothing.
    """
    from robocommons.core.framework import _merged_lifecycle
    fw = _sc().active_framework()
    getter = getattr(fw, "lifecycle_template", None)
    try:
        override = getter() if getter else None
    except Exception:
        override = None
    return _merged_lifecycle(override)


def _lc(key: str) -> str:
    return _lifecycle()[key]


def _required_task_methods() -> list:
    """Stub sources for abstract methods the framework's task base requires.

    Emitted into the class body so the task can be instantiated (e.g. MolmoSpaces
    ``BaseMujocoTask`` needs get_reward). Absent or failing getter gives []."""
    try:
        fn = getattr(_sc().active_framework(), "required_task_methods", None)
        out = fn() if callable(fn) else None
        return [str(m) for m in out] if out else []
    except Exception:
        return []


# ── Imports and props ────────────────────────────────────────────────────────


def _render_imports(ir: TaskSpec) -> List[str]:
    """The framework imports plus one import per asset class from its recorded import_path."""
    imports = ["import numpy as np"]
    fw = _sc().active_framework()
    fw_imports = getattr(fw, "framework_imports", None)
    if not callable(fw_imports):
        # No fallback: RoboEval's imports would be wrong for another framework.
        raise CompileError(
            f"active framework {type(fw).__name__} does not implement "
            f"framework_imports() — the FrameworkDescriptor contract is required."
        )
    imports.extend(list(fw_imports()))
    seen = set()
    seen_imports = set()
    deduped: List[str] = []
    for line in imports:
        if line in seen_imports:
            continue
        seen_imports.add(line)
        deduped.append(line)
    imports = deduped
    if _placement_style() == "measured_raw":
        # raw sources are body names resolved at reset, not importable classes.
        return imports
    for s in ir.sources:
        if not s.cls or not s.import_path:
            continue
        key = (s.import_path, s.cls)
        if key in seen:
            continue
        seen.add(key)
        imports.append(f"from {s.import_path} import {s.cls}")
    return imports


def _render_init(ir: TaskSpec) -> str:
    """``_initialize_env`` body: construct or fetch props, then the ``_metric_init`` call."""
    if _placement_style() == "measured_raw":
        # the framework builds the scene; raw ops resolve bodies by name at reset.
        return "pass"
    lines: List[str] = []
    for s in ir.sources:
        if s.kind == "preset":
            # fetch, never construct: that would duplicate the body.
            lines.append(
                f"self.{s.handle_name} = "
                + _hook("preset_get", cls=s.cls, index=s.preset_index)
            )
        elif _is_factory_source(s):
            lines.append(_render_factory_construct(s))
        elif s.count > 1:
            lines.append(
                f"self.{s.handle_name} = "
                f"[{_construct_expr(s.instantiation_pattern)} "
                f"for _ in range({s.count})]"
            )
            # Apply each instance's variant (e.g. cube color) via ``set_<dim>``;
            # otherwise all instances look alike and a sort is trivially satisfied.
            _dim = _partition_dim_for_role(ir, s.role)
            if s.content and _dim:
                lines.append(
                    f"for _obj, _val in zip(self.{s.handle_name}, "
                    f"{list(s.content)!r}):"
                )
                # No try/except: emit_class rejects silent broad excepts, and a
                # value the asset cannot take should fail for the validator to see.
                lines.append(
                    f"{_IND}if hasattr(_obj, 'set_{_dim}'): _obj.set_{_dim}(_val)"
                )
        else:
            lines.append(
                f"self.{s.handle_name} = "
                f"{_construct_expr(s.instantiation_pattern)}")
    # Direction tokens ('+y') resolve via prop._env, and not every constructor
    # accepts env=, so set it after construction.
    for s in ir.sources:
        if s.kind == "preset":
            continue
        if s.count > 1 or _is_factory_source(s):
            lines.append(
                f"for _obj in (self.{s.handle_name} "
                f"if isinstance(self.{s.handle_name}, list) "
                f"else [self.{s.handle_name}]): _obj._env = self"
            )
        else:
            lines.append(f"self.{s.handle_name}._env = self")
    lines.append(_metric_init_call())
    return "\n".join(lines)


def _render_factory_construct(s: SourceSpec) -> str:
    """Construct a factory source as ``<cls>(<env>, <driver>=<content>)``; the asset runs the factory."""
    driver = s.construction_recipe["driver_kwargs"][0]
    content = _factory_content(s)
    mojo = env_ref()
    if s.count > 1:
        return (f"self.{s.handle_name} = [{s.cls}({mojo}, {driver}=_c) "
                f"for _c in {content!r}]")
    return f"self.{s.handle_name} = {s.cls}({mojo}, {driver}={content[0]!r})"


def _metric_init_call() -> str:
    """The metric-config call, from ``env_hooks()['metric_init']``."""
    return _hook("metric_init")


def _render_items(ir: TaskSpec) -> str:
    if _placement_style() == "measured_raw":
        # no constructed handles; raw bodies resolve by name.
        return "return []"
    movers = _movable_handles(ir)
    parts: List[str] = []
    for s in movers:
        parts.append(f"*self.{s.handle_name}" if s.count > 1 else f"self.{s.handle_name}")
    return f"return [{', '.join(parts)}]"


# ── Layout ops with framework verbs ──────────────────────────────────────────


def _render_layout_block(ir: TaskSpec, stage: str, only_subgoals=None) -> str:
    """All ops for one reset stage as a method body (or ``pass``).

    Consecutive ``on`` ops sharing a target, singletons included, become one
    ``scatter_on(target, [props])``. ``place_on`` centre-pins and is not
    collision-aware, so co-placed props overlap and a later placement lands on
    whatever already sits at the centre; scatter_on treats existing props as
    obstacles and samples the target's free region."""
    if only_subgoals is None and _all_ops_measured(ir, stage):
        # Every op measured: whole-stage raw body. With a subgoal filter the
        # per-op path below handles it and still emits the _ctx preamble.
        return _render_layout_block_raw(ir, stage)
    ops = [op for op in ir.layout if op.stage == stage]
    if only_subgoals is not None:
        # Partial init: the satisfied subgoals' ops plus the support ops
        # (subgoal_idx None) up to the last of them, since a subgoal's grounding
        # (`on bowl->counter` for `inside apple->bowl`) comes before it.
        # May also ground a sibling prop; harmless, a grounding satisfies no goal.
        _sat = [i for i, op in enumerate(ops) if op.subgoal_idx in only_subgoals]
        _last = max(_sat) if _sat else -1
        ops = [op for i, op in enumerate(ops)
               if i <= _last and (op.subgoal_idx is None
                                  or op.subgoal_idx in only_subgoals)]
    # A `stack` runs right after the group placing its base, never inside it
    # (splitting a group brings back the centre-pin pile), so the top claims
    # the base centre before later placements can slide something there.
    stacks_by_base: dict = {}
    for op in ops:
        if op.op == "stack" and op.target_role:
            stacks_by_base.setdefault(op.target_role, []).append(op)
    emitted_stacks: set = set()

    def _emit_stacks_for(roles) -> List[str]:
        out: List[str] = []
        for r in roles:
            for s in stacks_by_base.pop(r, []):
                if id(s) in emitted_stacks:
                    continue
                emitted_stacks.add(id(s))
                out.extend(_render_op(ir, s))
        return out

    lines: List[str] = []
    # Measured ops in a mixed stage need the _ctx preamble once.
    if _any_ops_measured(ir, stage):
        lines.append(_raw_ctx_line(ir, env_ref()))
    readable = [op for op in ops if op.op == "line"
                and (op.params or {}).get("readable")]
    stacked_readable_roles = {
        op.prop_role for op in ops
        if op.op == "stack" and op.prop_role == op.target_role
        and any(read.prop_role == op.prop_role for read in readable)
    }
    i = 0
    while i < len(ops):
        op = ops[i]
        if op.op == "stack" and id(op) in emitted_stacks:
            i += 1
            continue  # already emitted right after the group placing its base
        if (op.op in ("on", "inside") and op.prop_index is None
                and not (op.params or {}).get("flat")
                and not _op_measured(op.op) and not _op_measured("scatter")):
            # Grouping emits self.<scatter verb>(...), so both this op and
            # 'scatter' must be framework verbs; measured ops are placed one by one.
            j = i
            while (j < len(ops) and ops[j].op == op.op
                   and not (ops[j].params or {}).get("flat")
                   and ops[j].prop_index is None
                   and ops[j].target_role == op.target_role
                   and ops[j].target_index == op.target_index
                   and (ops[j].gap or "safe") == (op.gap or "safe")
                   and ops[j].settle == op.settle):
                j += 1
            group_roles = [g.prop_role for g in ops[i:j]]
            if op.op == "inside" and j - i == 1:
                # A lone containment keeps place_inside: a real cavity
                # (microwave) needs the cavity-centre z, not a surface scatter.
                lines.extend(_render_op(ir, op))
            else:
                # `on` and multi-`inside` use the joint collision-aware sampler
                # (see docstring); on a shallow rimmed tray it samples the interior floor.
                target = _prop_target_expr(ir, op.target_role, op.target_index)
                parts = []
                for g in ops[i:j]:
                    pe = _prop_target_expr(ir, g.prop_role)
                    parts.append(f"*{pe}" if _is_list_role(ir, g.prop_role) else pe)
                lines.append(f"self.{_verb('scatter')}({target}, [{', '.join(parts)}], "
                             f"gap={op.gap or 'safe'!r}, settle={_bool(op.settle)})")
                for grouped in ops[i:j]:
                    lines.extend(_native_seat_extras(ir, grouped))
            lines.extend(_emit_stacks_for(group_roles))
            i = j
            continue
        rendered = (dataclasses.replace(
            op, params={**(op.params or {}), "place_only": True})
            if op in readable and op.prop_role not in stacked_readable_roles
            else op)
        lines.extend(_render_op(ir, rendered))
        if op.op == "stack":
            emitted_stacks.add(id(op))
        lines.extend(_emit_stacks_for([op.prop_role]))
        i += 1
    # Settle every spatial relation first; readable orientation is the final
    # pose edit so a later stack/scatter cannot torque the verified face away.
    for op in readable:
        if op.prop_role not in stacked_readable_roles:
            lines.extend(_render_op(ir, dataclasses.replace(
                op, params={**(op.params or {}), "orient_only": True})))
            continue
        params = op.params or {}
        labels = [str(v) for v in params.get("labels", ())]
        orient, identity = str(params.get("orient") or ""), str(
            params.get("identity") or "")
        top_indices = dict.fromkeys(
            stack.prop_index for stack in ops
            if stack.op == "stack" and stack.prop_role == op.prop_role
            and stack.target_role == op.prop_role
            and stack.prop_index is not None)
        for index in top_indices:
            if index >= len(labels):
                continue
            prop = _prop_target_expr(ir, op.prop_role, index)
            label = labels[index]
            key = f"{prop}.{identity}({label!r})" if identity else repr(label)
            lines.extend([
                "_read_dir = self._robocommons_readable_face_dir()",
                f"_q = {prop}.{orient}({key}, _read_dir)",
                f"set_quaternion_in_place({prop}, "
                "list(getattr(_q, 'elements', _q)))",
            ])
    if not lines:
        return "pass"
    return "\n".join(lines)


def _render_op(ir: TaskSpec, op: LayoutOp) -> List[str]:
    """Render one LayoutOp to source lines; gap and direction are string tokens, never coordinates."""
    if _op_measured(op.op):
        # measured op in a mixed framework; the caller emits the _ctx preamble.
        return _render_op_raw(ir, op)
    if op.op == "on" and (op.params or {}).get("flat"):
        from robocommons.core.compiler.native_bindings import uses_native_orientation
        if uses_native_orientation(ir):
            if not op.settle:
                raise CompileError("Native flat initialization requires settle=True")
            prop = _prop_target_expr(ir, op.prop_role, op.prop_index)
            surface = _prop_target_expr(ir, op.target_role, op.target_index)
            items = prop if _is_list_role(ir, op.prop_role, op.prop_index) else f"[{prop}]"
            return [f"for _p in {items}:", f"    self._orientation_flat(_p, {surface})", *_native_seat_extras(ir, op)]
    if op.op in {"orient", "rotate"}:
        from robocommons.core.compiler.native_bindings import orientation_bindings
        if orientation_bindings(_sc().active_framework()) is None:
            raise CompileError(f"Native orientation lowering unavailable for {op.op!r}: "
                               "descriptor must declare orientation_codegen(); use native authoring.")
        if not op.settle:
            raise CompileError("Native orientation lowering requires settle=True to verify candidates.")
        prop = _prop_target_expr(ir, op.prop_role, op.prop_index)
        surface = _prop_target_expr(ir, op.target_role, op.target_index)
        from robocommons.core.compiler.native_bindings import orientation_controls
        controls = orientation_controls(ir, op)
        request = (op.params or {}).get("orientation" if op.op == "orient" else "degrees")
        items = prop if _is_list_role(ir, op.prop_role, op.prop_index) else f"[{prop}]"
        lines = []
        if op.stage == "initial":
            lines += ["if not getattr(self, '_orientation_refs', None):",
                      f"    self._orientation_capture(self.{_lc('items_entrypoint')}())"]
        lines += [f"for _p in {items}:",
                  f"    self._orientation_place(_p, {surface}, {request!r}, "
                  f"rotated={op.op == 'rotate'}, tolerance={controls['tolerance']!r}, "
                  f"signed={controls['signed']!r})"]
        return lines
    extras = _native_seat_extras(ir, op)
    return _render_op_native(ir, op) + extras


def _render_op_native(ir: TaskSpec, op: LayoutOp) -> List[str]:
    prop_expr = _prop_target_expr(ir, op.prop_role, op.prop_index)
    is_list = _is_list_role(ir, op.prop_role, op.prop_index)
    settle = _bool(op.settle)
    # Always one instance: the validator rejects a list target without an index.
    target_expr = _prop_target_expr(ir, op.target_role, op.target_index) if op.target_role else ""
    if op.op in ("on", "inside") and op.gap:
        raise CompileError(f"Native individual {op.op} has no gap parameter; use a scatter placement")

    if op.op in _PROP_OPS:
        # Build the method-call suffix (everything after the receiver).
        if op.op == "on":
            if (op.params or {}).get("flat"):
                if is_list:
                    return [f"for _p in {prop_expr}:",
                            f"{_IND}place_flat(_p, {target_expr}, settle={settle})"]
                return [f"place_flat({prop_expr}, {target_expr}, settle={settle})"]
            call = f".{_verb('on')}({target_expr}, settle={settle})"
        elif op.op == "stack":
            gap = op.gap or "touching"
            call = f".{_verb('stack')}({target_expr}, gap={gap!r}, settle={settle})"
        elif op.op == "beside":
            gap = op.gap or "touching"
            call = (f".{_verb('beside')}({target_expr}, "
                    f"{op.direction!r}, gap={gap!r}, settle={settle})")
        else:  # inside
            call = f".{_verb('inside')}({target_expr}, settle={settle})"

        if is_list:
            return [f"for _p in {prop_expr}:", f"{_IND}_p{call}"]
        return [f"{prop_expr}{call}"]

    if op.op == "scatter":
        gap = op.gap or "safe"
        props = prop_expr if is_list else f"[{prop_expr}]"
        return [f"self.{_verb('scatter')}({target_expr}, "
                f"{props}, gap={gap!r}, settle={settle})"]
    if op.op == "line":
        gap = op.gap or "touching"
        direction = op.direction or "+y"
        params = op.params or {}
        readable = bool(params.get("readable"))
        out = ([] if params.get("orient_only") else
               [f"self.{_verb('line')}({prop_expr}, direction={direction!r}, "
                f"spacing={gap!r}, settle={False if readable else settle})"])
        if readable and not params.get("place_only"):
            orient = str(params.get("orient") or "")
            identity = str(params.get("identity") or "")
            labels = [str(v) for v in params.get("labels", ())]
            if (not orient.isidentifier() or not labels
                    or (identity and not identity.isidentifier())):
                raise CompileError("readable line missing discovered idiom contract")
            key = f"_p.{identity}(_lbl)" if identity else "_lbl"
            out += [
                "_read_dir = self._robocommons_readable_face_dir()",
                f"for _p, _lbl in zip({prop_expr}, {labels!r}):",
                f"{_IND}_q = _p.{orient}({key}, _read_dir)",
                f"{_IND}set_quaternion_in_place("
                "_p, list(getattr(_q, 'elements', _q)))",
            ]
        return out
    if op.op == "grid":
        gap = op.gap or "touching"
        direction = op.direction or "+y"
        dims = op.params.get("dims")
        # dims default: a single column of N (N resolved at runtime via len()).
        if dims:
            dims_lit = f"({int(dims[0])}, {int(dims[1])})"
        else:
            dims_lit = f"(len({prop_expr}), 1)"
        return [f"self.{_verb('grid')}({prop_expr}, dims={dims_lit}, "
                f"axis_u={direction!r}, spacing={gap!r}, settle={settle})"]
    if op.op == "set_state":
        # Joint state as a fraction (0.0 closed .. 1.0 open) or a per-joint dict.
        st = (op.params or {}).get("state", 1.0)
        if isinstance(st, dict):
            arg = ("target_state={"
                   + ", ".join(f"{str(k)!r}: {float(v)}"
                               for k, v in st.items())
                   + "}")
        else:
            arg = f"{float(st)}"
        if (op.params or {}).get("if_articulated"):
            # implied opening; a no-op on a container without joints.
            _tgt = f"for _p in {prop_expr}:" if is_list else None
            _call = (f"_p.{_verb('set_state')}({arg})" if is_list
                     else f"{prop_expr}.{_verb('set_state')}({arg})")
            _pre = ["from robocommons.core.errors import "
                    "PrimitiveResolutionError as _PRE"]
            if is_list:
                return _pre + [_tgt,
                               f"{_IND}try:",
                               f"{_IND}{_IND}{_call}",
                               f"{_IND}except _PRE:",
                               f"{_IND}{_IND}pass  # not articulated"]
            return _pre + ["try:",
                           f"{_IND}{_call}",
                           "except _PRE:",
                           f"{_IND}pass  # not articulated"]
        if is_list:
            return [f"for _p in {prop_expr}:", f"{_IND}_p.{_verb('set_state')}({arg})"]
        return [f"{prop_expr}.{_verb('set_state')}({arg})"]
    if op.op == "cluster_by":
        # Piles come from the generated _partition_by_<dim>() helper; the paired
        # _check_groups_* predicate verifies them from measured poses.
        dim = str(op.params.get("partition_by", "color"))
        if not dim.isidentifier():
            raise CompileError(
                f"cluster_by partition_by {dim!r} must be an identifier "
                f"(it names the generated self._partition_by_<dim>() helper)."
            )
        gap = op.gap or "safe"
        surf = _prop_target_expr(ir, op.target_role)
        return [f"self.{_verb('cluster_by')}({surf}, "
                f"list(self._partition_by_{dim}().values()), "
                f"gap={gap!r}, settle={settle})"]

    raise CompileError(
        f"layout op {op.op!r} is not yet emittable by emit_class "
        f"(supported: {sorted(_PROP_OPS | _ENV_OPS)}). Use one of those or "
        f"extend the compiler."
    )


def _native_seat_extras(ir: TaskSpec, op: LayoutOp) -> List[str]:
    """Native seat options that grouping must preserve, or reject explicitly."""
    if op.op not in ("on", "inside", "scatter"):
        return []
    params = op.params or {}
    allowed = {"randomize", "jitter_frac"} | ({"flat"} if op.op == "on" else set())
    if set(params) - allowed or op.direction:
        raise CompileError(f"Native {op.op} has unsupported placement options: {params!r}, direction={op.direction!r}")
    if "flat" in params and type(params["flat"]) is not bool:
        raise CompileError("Native on requires a boolean flat option")
    degree = params.get("randomize", "none")
    if degree == "none" and "jitter_frac" not in params:
        return []
    if degree not in ("jitter", "yaw") or op.stage != "initial" or op.op == "inside":
        raise CompileError(f"Native {op.op} cannot preserve randomize={degree!r} at stage={op.stage!r}")
    import math
    fraction = params.get("jitter_frac", 0.5)
    if (isinstance(fraction, bool) or not isinstance(fraction, (int, float))
            or not math.isfinite(fraction) or fraction < 0):
        raise CompileError("jitter_frac must be finite and nonnegative")
    props = _prop_target_expr(ir, op.prop_role, op.prop_index)
    if not _is_list_role(ir, op.prop_role, op.prop_index):
        props = f"[{props}]"
    target = _prop_target_expr(ir, op.target_role, op.target_index)
    return ["from robocommons.core.placement_ops import jitter_pose",
            f"for _p in {props}:",
            f"{_IND}jitter_pose(_p, rng=self.np_random, "
            f"frac={float(fraction) if degree == 'jitter' else 0.0}, "
            f"yaw={degree == 'yaw'}, surface={target}, settle={_bool(op.settle)})"]


# ── Layout ops with measured placement ───────────────────────────────────────


def _render_layout_block_raw(ir: TaskSpec, stage: str) -> str:
    """Whole-stage raw body: the ``_ctx`` preamble, each op in order, then the co-settle."""
    env_expr = env_ref()
    ops = [o for o in ir.layout if o.stage == stage]
    if not ops:
        return "pass"
    lines: List[str] = [_raw_ctx_line(ir, env_expr)]
    for op in ops:
        lines.extend(_render_op_raw(ir, op))
    lines.extend(_raw_cosettle_lines(ir, env_expr))
    return "\n".join(lines)


def _render_op_raw(ir: TaskSpec, op: LayoutOp) -> List[str]:
    """Emit one measured-raw op.

    Both parties resolve through measured_prop_for and placement runs through
    robocommons.core.placement_ops, so no framework placement API is needed.
    Assumes ``_ctx`` is in scope (see _raw_ctx_line). Unsupported op kinds
    raise CompileError."""
    env_expr = env_ref()
    lines: List[str] = []
    if op.op == "set_state":
        # state is a scalar or a {joint: fraction} dict.
        st = (getattr(op, "params", None) or {}).get("state", 1.0)
        if isinstance(st, dict):
            arg = ("target_state={"
                   + ", ".join(f"{str(k)!r}: {float(v)}"
                               for k, v in st.items()) + "}")
        else:
            arg = f"{float(st)}"
        _ifart = bool((getattr(op, "params", None) or {}).get("if_articulated"))
        for nm in _raw_names(ir, op.prop_role):
            lines.append(f"_p = measured_prop_for(active_framework(), "
                         f"{env_expr}, {nm!r}, context=_ctx)")
            if _ifart:
                # Implied opening: a container without joints (a bowl) has
                # nothing to open, so set_state's error is ignored.
                lines.append("from robocommons.core.errors import "
                             "PrimitiveResolutionError as _PRE")
                lines.append("try:")
                lines.append(f"{_IND}_p.set_state({arg})")
                lines.append("except _PRE:")
                lines.append(f"{_IND}pass  # not articulated — nothing to open")
            else:
                lines.append(f"_p.set_state({arg})")
        return lines
    verb = _RAW_OPS.get(op.op)
    group_verb = _RAW_GROUP_OPS.get(op.op)
    # orient: a semantic token or selector quat, resolved against the prop's
    # measured stable poses at runtime.
    orient_lit = (repr((op.params or {}).get("orientation"))
                  if op.op == "orient" else None)
    # rotate: degrees of world-z yaw on top of the spawn pose.
    rotate_lit = (repr(float((op.params or {}).get("degrees", 0.0)))
                  if op.op == "rotate" else None)
    if verb is None and group_verb is None:
        raise CompileError(
            f"placement_style 'measured_raw' does not support op "
            f"{op.op!r} yet — supported: "
            f"{sorted(_RAW_OPS) + sorted(_RAW_GROUP_OPS) + ['set_state']}")
    p_names = _raw_names(ir, op.prop_role)
    flat = op.op == "on" and bool(
        (getattr(op, "params", None) or {}).get("flat"))
    t = _raw_name(ir, op.target_role)
    lines.append(f"_t = measured_prop_for(active_framework(), "
                 f"{env_expr}, {t!r}, context=_ctx)")
    if op.op == "on" and (op.params or {}).get("inferred_support"):
        # An inferred support may resolve to a welded fixture only at boot;
        # skip those, unlike an explicitly requested placement.
        for nm in p_names:
            lines.extend([
                f"_p = measured_prop_for(active_framework(), {env_expr}, {nm!r}, context=_ctx)",
                "if not _p.is_welded:",
                f"{_IND}place_on(_p, _t, settle=True)",
            ])
        return lines
    if group_verb is not None and _scatter_seats(ir, op):
        pass  # the default initial scatter already seated these props
    elif group_verb is not None:
        # The group verb samples and settles all props; see _stage_rng_expr for the rng.
        lines.append(f"_ps = [measured_prop_for(active_framework(), "
                     f"{env_expr}, _nm, context=_ctx) "
                     f"for _nm in {p_names!r}]")
        if group_verb == "scatter_on":
            # gap becomes a clearance from the props' measured footprints. The
            # sampler relaxes clearance x(1, .5, .25, 0), so a wide start cannot fail.
            _clr_kw = ""
            _op_gap = getattr(op, "gap", "") or ""
            if _op_gap == "safe":
                _clr_kw = ("clearance=0.5 * max(float(getattr(_pp, "
                           "'footprint_radius', 0.0) or 0.0) "
                           "for _pp in _ps), ")
            elif _op_gap == "one_footprint":
                _clr_kw = ("clearance=max(float(getattr(_pp, "
                           "'footprint_radius', 0.0) or 0.0) "
                           "for _pp in _ps), ")
            lines.append(f"scatter_on(_ps, _t, settle=True, {_clr_kw}"
                         f"require_reachable_view=True, "
                         f"rng={_stage_rng_expr(op)})")
        else:
            lines.append(f"{group_verb}(_ps, _t, settle=True)")
    elif len(p_names) == 1:
        lines.append(f"_p = measured_prop_for(active_framework(), "
                     f"{env_expr}, {p_names[0]!r}, context=_ctx)")
        if flat:
            lines.append("place_flat(_p, _t, settle=True)")
        elif op.op == "beside":
            # op.gap is ignored: 'one_footprint' over-separates long props (a knife)
            # and can push them out of the workspace. Fix: a per-axis gap in place_beside.
            lines.append(
                f"place_beside(_p, _t, {op.direction!r}, settle=True)")
        elif op.op == "orient":
            lines.append(
                f"place_oriented(_p, _t, {orient_lit}, settle=True)")
        elif op.op == "rotate":
            lines.append(
                f"place_rotated(_p, _t, {rotate_lit}, settle=True)")
        else:
            # Idempotency lives in the verbs (place_on skips a prop already on);
            # an emitted `if not is_on` guard would abort the layout if is_on raised.
            if not _scatter_seats(ir, op):
                lines.append(f"{verb}(_p, _t, settle=True)")
    else:
        # count > 1 on a single-prop verb: one call per instance.
        lines.append(f"for _nm in {p_names!r}:")
        lines.append(f"    _p = measured_prop_for(active_framework(), "
                     f"{env_expr}, _nm, context=_ctx)")
        if flat:
            lines.append("    place_flat(_p, _t, settle=True)")
        elif op.op == "beside":
            # op.gap ignored, as in the single-prop branch.
            lines.append(f"    place_beside(_p, _t, {op.direction!r}, "
                         f"settle=True)")
        elif op.op == "orient":
            lines.append(f"    place_oriented(_p, _t, {orient_lit}, "
                         f"settle=True)")
        elif op.op == "rotate":
            lines.append(f"    place_rotated(_p, _t, {rotate_lit}, "
                         f"settle=True)")
        else:
            # idempotency lives in the verbs, as in the single-prop branch.
            if not _scatter_seats(ir, op):
                lines.append(f"    {verb}(_p, _t, settle=True)")
    # An initial op with a randomize degree gets seeded jitter after placement.
    _deg = ((op.params or {}).get("randomize")
            if getattr(op, "stage", "goal") == "initial" else None)
    if _deg in ("jitter", "yaw") and group_verb in (None, "scatter_on"):
        _frv = (op.params or {}).get("jitter_frac")
        _fr = 0.5 if _frv is None else float(_frv)
        _kw = (f"frac={_fr if _deg == 'jitter' else 0.0}, "
               f"yaw={_deg == 'yaw'}, surface=_t")
        # _deg is initial-only, so the rng is per-episode.
        if group_verb == "scatter_on":
            lines.extend([
                "_jrng = self._robocommons_rng()",
                f"for _nm in {p_names!r}:",
                f"    _p = measured_prop_for(active_framework(), {env_expr}, _nm, context=_ctx)",
                f"    jitter_pose(_p, rng=_jrng, {_kw})",
            ])
        elif len(p_names) == 1:
            lines.append(f"jitter_pose(_p, rng=self._robocommons_rng(), "
                         f"{_kw})")
        else:
            # one shared rng so each instance draws a different jitter
            _fi = next(i for i, l in enumerate(lines)
                       if l.startswith("for _nm"))
            lines.insert(_fi, "_jrng = self._robocommons_rng()")
            lines.append(f"    jitter_pose(_p, rng=_jrng, {_kw})")
    return lines


def _scatter_seats(ir: TaskSpec, op: LayoutOp) -> bool:
    """True when the measured_raw initial scatter already seats this op's prop on its target.

    Placing it again would go through a centre-pinned place_on that can leave
    the prop outside the workspace; only jitter/yaw still applies on top."""
    return (getattr(op, "stage", "goal") == "initial"
            and op.op in ("on", "scatter")
            and not (op.params or {}).get("flat")
            and _placement_style() == "measured_raw"
            and op.target_role == _base_surface_role(ir)
            and op.prop_role in {m.role for m in _movable_handles(ir)})


def _stage_rng_expr(op) -> str:
    """The emitted rng for a raw random draw.

    Initial-stage draws are per-episode (``_robocommons_rng()``). Goal-stage draws
    reuse the authoring seed, since the goal layout was validated at one
    sample; the seed is a class attribute, so the fixed-seed check in
    ``run_g2_codegen_gate`` needs no exemption."""
    if getattr(op, "stage", "goal") == "initial":
        return "self._robocommons_rng()"
    return "default_rng(self._ROBOCOMMONS_SPEC_SEED)"


def _render_robocommons_rng_method(ir: TaskSpec) -> str:
    """Emit ``_robocommons_rng``, the raw lane's per-episode rng.

    Resolution order: a seed captured from ``reset(seed=k)`` (the only way to
    replay one episode of a framework that re-seeds every reset), the env's
    ``np_random``, the env's integer ``seed``, then the authoring spec_seed.
    Records a (source, value) tuple on ``self._robocommons_episode_seed``. The env
    handle is read through :func:`env_ref`, so a task that is its own env works."""
    env = env_ref()
    return "\n".join([
        "def _robocommons_rng(self):",
        f"{_IND}_o = getattr(self, '_robocommons_reset_seed', None)",
        f"{_IND}if _o is not None:",
        f"{_IND}{_IND}self._robocommons_episode_seed = ('reset_seed', int(_o))",
        f"{_IND}{_IND}return default_rng(int(_o))",
        f"{_IND}_h = {env}",
        f"{_IND}_r = getattr(_h, 'np_random', None)",
        f"{_IND}if _r is None:",
        f"{_IND}{_IND}_r = getattr(self, 'np_random', None)",
        f"{_IND}_s = getattr(_h, 'seed', None)",
        f"{_IND}if _s is None:",
        f"{_IND}{_IND}_s = getattr(self, 'seed', None)",
        f"{_IND}try:",
        f"{_IND}{_IND}_s = None if callable(_s) else int(_s)",
        f"{_IND}except (TypeError, ValueError):",
        f"{_IND}{_IND}_s = None",
        f"{_IND}if _r is not None:",
        f"{_IND}{_IND}self._robocommons_episode_seed = ('env.np_random', _s)",
        f"{_IND}{_IND}return _r",
        f"{_IND}if _s is not None:",
        f"{_IND}{_IND}self._robocommons_episode_seed = ('env.seed', _s)",
        f"{_IND}{_IND}return default_rng(_s)",
        f"{_IND}self._robocommons_episode_seed = "
        f"('spec_seed', self._ROBOCOMMONS_SPEC_SEED)",
        f"{_IND}return default_rng(self._ROBOCOMMONS_SPEC_SEED)",
    ])


# ── The initial stage ────────────────────────────────────────────────────────


def _render_initial_block(ir: TaskSpec) -> str:
    """The initial scatter, then pre-completed subgoals, then t0 identity orientation."""
    base = _render_initial_base(ir)
    partial = _render_partial_completions(ir)
    body = (base if not partial else
            partial if base.strip() == "pass" else base + "\n" + partial)
    identity = _render_initial_identity_block(ir)
    return (body if not identity else
            identity if body.strip() == "pass" else body + "\n" + identity)


def _render_initial_base(ir: TaskSpec) -> str:
    """Authored initial ops, or by default a scatter of the movables on the base surface.

    The default keeps the initial state from already satisfying the goal."""
    authored = [op for op in ir.layout if op.stage == "initial"]
    init_decls = ((getattr(ir.plan, "metadata", None) or {})
                  .get("init_decls") or ())
    compact = any(
        isinstance(d, dict) and d.get("kind") == "cluttered"
        and (d.get("params") or {}).get("mode") in {
            "cluster", "mixed_cluster", "compact", "scatter_around"}
        for d in init_decls)
    randomize_each = any(
        isinstance(d, dict) and d.get("kind") in {"randomized_pose", "randomize_pose"}
        and (d.get("params") or {}).get("per_episode") is True
        for d in init_decls)
    # On the raw lane the default scatter runs first and authored initial ops
    # arrange on top, so authoring only "food on plates" does not leave the
    # plates at their staging spawns.
    if _placement_style() == "measured_raw":
        # Props arrive at staging spawns; every movable must end on the base
        # surface inside the workspace. One joint scatter lands nothing on its
        # goal target and can backtrack across props, unlike per-role calls.
        surface = _base_surface_role(ir)
        movables = _movable_handles(ir)
        if surface is not None and movables:
            env_expr = env_ref()
            names = [nm for s in movables for nm in _raw_names(ir, s.role)]
            try:
                ws = dict((getattr(ir.plan, "metadata", None) or {})
                          .get("workspace") or {}) or None
            except Exception:
                ws = None
            t = _raw_name(ir, surface)
            lines = [
                f"_ctx = raw_scene_context(active_framework(), {env_expr}, "
                f"workspace={ws!r})",
                f"_t = measured_prop_for(active_framework(), {env_expr}, "
                f"{t!r}, context=_ctx)",
                f"_ps = [measured_prop_for(active_framework(), {env_expr}, "
                f"_nm, context=_ctx) for _nm in {names!r}]",
                # The scatter's own per-surface workspace window; a scene-native
                # prop can rest on the surface but outside it.
                "_wsb = _ctx.workspace_bounds_for(_t) "
                "or ((-1e9, 1e9), (-1e9, 1e9))",
                # Never scatter a welded fixture (a sink). is_welded, not
                # is_static: every settled prop is static.
                "_ps = [_p for _p in _ps "
                "if not getattr(_p, 'is_welded', False)]",
                # On goal re-entry (restage) keep props already on the surface,
                # in the window and in view/reach (None = unknown, keep). Not on
                # the initial stage: every movable is scattered every episode.
                "_ps = [_p for _p in _ps if not (restage and "
                "is_on(_p, _t)"
                " and _wsb[0][0] <= float(_p.body.get_position()[0])"
                " <= _wsb[0][1]"
                " and _wsb[1][0] <= float(_p.body.get_position()[1])"
                " <= _wsb[1][1]"
                " and in_view_in_reach(_ctx, _p) is not False)]",
                "if _ps:",
                # per-episode rng; a constant would shadow the framework's np_random.
            ]
            if compact:
                lines.extend([
                    "    if restage:",
                    "        scatter_on(_ps, _t, settle=True, "
                    "require_reachable_view=True, rng=self._robocommons_rng())",
                    "    else:",
                    "        arrange_clusters([_ps], _t, settle=True, "
                    "rng=self._robocommons_rng())",
                ])
            else:
                lines.append(
                    "    scatter_on(_ps, _t, settle=True, "
                    "require_reachable_view=True, rng=self._robocommons_rng())")
            if compact and randomize_each:
                lines.extend([
                    "if not restage:",
                    "    _rng = self._robocommons_rng()",
                    "    for _p in _ps:",
                    "        jitter_pose(_p, _rng, frac=0.5, yaw=True, "
                    "surface=_t, settle=False)",
                    "    quiesce_props(_ps)",
                ])
            # Drop authored `on <movable> -> <base surface>` ops without a degree:
            # the scatter above already seated them.
            rest = [op for op in ir.layout if op.stage != "initial" or not (
                _scatter_seats(ir, op)
                and (op.params or {}).get("randomize") not in ("jitter", "yaw"))]
            if any(op.stage == "initial" for op in rest):
                lines.append(_render_layout_block(
                    dataclasses.replace(ir, layout=rest), "initial"))
            lines.extend(_raw_cosettle_lines(ir, env_expr))
            return "\n".join(lines)
        return (_render_layout_block(ir, "initial") if authored else "pass")
    # Scatter onto the base surface, never the goal target: scattering onto a
    # movable tray can be infeasible and pre-satisfies the goal. Movables are
    # sampled jointly; place_on would pin the tray at the centre and leave no room.
    surface = _base_surface_role(ir)
    base = "pass"
    if surface is not None and _movable_handles(ir):
        if compact:
            base = (
                "if restage:\n"
                f"    self.{_verb('scatter')}"
                f"({_prop_target_expr(ir, surface)}, self._items(), "
                "gap='safe', settle=True)\n"
                "else:\n"
                f"    self.{_verb('cluster_by')}"
                f"({_prop_target_expr(ir, surface)}, [self._items()], "
                "gap='touching', settle=True)"
            )
            if randomize_each:
                base += (
                    "\nif not restage:\n"
                    "    _rng = getattr(self, 'np_random', "
                    "np.random.default_rng())\n"
                    "    for _p in self._items():\n"
                    "        jitter_pose(_p, _rng, frac=0.5, yaw=True, "
                    f"surface={_prop_target_expr(ir, surface)}, settle=False)\n"
                    "    quiesce_props(self._items())"
                )
        else:
            base = (f"self.{_verb('scatter')}({_prop_target_expr(ir, surface)}, "
                    f"self._items(), gap='safe', settle=True)")
    if not authored:
        return base
    # Only the leading plain seats are covered by the default joint scatter.
    # Stop at another operation: it may move a prop/support before a later seat.
    covered = set()
    if base != "pass" and not compact and not _op_measured("scatter"):
        movables = {source.role for source in _movable_handles(ir)}
        for op in authored:
            if not (op.op in ("on", "scatter") and not _op_measured(op.op)
                    and op.prop_role in movables and op.target_role == surface
                    and op.prop_index is None and op.target_index is None
                    and not op.params and not op.direction
                    and op.gap in ("", "safe") and op.settle):
                break
            covered.add(id(op))
    if covered:
        ir = dataclasses.replace(ir, layout=[op for op in ir.layout if id(op) not in covered])
    body = _render_layout_block(ir, "initial")
    return base if body == "pass" else body if base == "pass" else base + "\n" + body


def _render_partial_completions(ir: TaskSpec) -> str:
    """Initial-stage code seating pre-completed subgoals' props at their goal pose.

    Reuses the goal-stage ops filtered to ``plan.initial_state.subgoals_satisfied``;
    '' when none are pre-completed."""
    isp = getattr(ir.plan, "initial_state", None)
    satisfied = set(getattr(isp, "subgoals_satisfied", None) or [])
    if not satisfied:
        return ""
    from robocommons.core.compiler.native_bindings import uses_native_orientation
    if uses_native_orientation(ir):
        import dataclasses
        layout = []
        for op in ir.layout:
            if op.op in {"orient", "rotate"} and op.subgoal_idx in satisfied:
                pred = ir.plan.predicates[op.subgoal_idx]
                if pred.kind == "on_surface":
                    op = dataclasses.replace(op, op="on", params={})
            layout.append(op)
        ir = dataclasses.replace(ir, layout=layout)
    body = _render_layout_block(ir, "goal", only_subgoals=satisfied)
    return "" if body.strip() == "pass" else body


def _render_initial_identity_block(ir: TaskSpec) -> str:
    """Expose named identities at t0 without making visibility a goal condition."""
    specs = _initial_identity_specs(ir)
    if not specs:
        return ""
    lines = ["if not restage:",
             "    _read_dir = self._robocommons_readable_face_dir(adjacent=True)"]
    for source, labels, orient, identity in specs:
        props = (f"self.{source.handle_name}" if source.count > 1
                 else f"[self.{source.handle_name}]")
        lines.extend([
            f"    for _p, _lbl in zip({props}, {labels!r}):",
            f"        _q = _p.{orient}(_p.{identity}(_lbl), _read_dir)",
            "        set_quaternion_in_place(_p, "
            "list(getattr(_q, 'elements', _q)))",
        ])
    return "\n".join(lines)


def _initial_identity_specs(ir: TaskSpec):
    """Registered factory content whose identity can be aimed at the policy view."""
    if _placement_style() == "measured_raw":
        return []
    try:
        from robocommons.assets.capability import idiom_roles
        from robocommons.assets.resolve import resolve_prop_class
    except Exception:
        return []
    specs = []
    for source in ir.sources:
        labels = [str(x) for x in (source.content or ())]
        if not labels:
            continue
        cls, _ = resolve_prop_class(source.cls)
        roles = idiom_roles(cls) if cls is not None else {}
        orient, identity = roles.get("orientation"), roles.get("identity")
        if orient and identity:
            specs.append((source, labels[:source.count], orient, identity))
    return specs


# ── Goal checks and success ──────────────────────────────────────────────────


def _render_checks(ir: TaskSpec) -> List[str]:
    """One ``_check_<name>`` method per staged goal predicate, plus partition helpers.

    Bodies come from :func:`_predicate_body` and must be pure (no top-level def)."""
    if _placement_style() == "measured_raw":
        return _render_checks_raw(ir)   # measured reads, not templates
    pred_by_name = {p.name: p for p in ir.plan.predicates}
    asset_descs = list(ir.plan.assets)
    methods: List[str] = []
    if (any((p.kind or "").strip() == "reads" for p in ir.plan.predicates)
            or _initial_identity_specs(ir)):
        methods.append(
            "def _robocommons_readable_face_dir(self, adjacent=False):\n"
            "    from robocommons.core.direction_semantics import readable_face_direction\n"
            "    return readable_face_direction(self, grounded=True, adjacent=adjacent)"
        )
    for name in _staged_predicate_names(ir):
        p = pred_by_name.get(name)
        if p is None:  # validate() guarantees this, but fail loud if bypassed
            raise CompileError(f"stage references unknown predicate {name!r}")
        from robocommons.core.compiler.native_bindings import uses_native_orientation
        body = _predicate_body(p, asset_descs, native_orientation=uses_native_orientation(ir))
        if not body.strip():
            raise CompileError(f"predicate {name!r} rendered to an empty body")
        _assert_pure_body(body, name)
        methods.append(f"def {_lc('stage_check_prefix')}{name}(self) -> bool:\n" + _indent(body, 1))
    methods.extend(_render_partition_helpers(ir, asset_descs))
    return methods


def _render_checks_raw(ir: TaskSpec) -> List[str]:
    """Raw-lane check methods that re-verify the goal ops with measured geometry.

    Reads use placement_ops (is_on, is_inside, ...) over measured_prop_for.
    Per-op results go to ``self._raw_check_detail``; each method returns a
    strict bool over its own predicate's keys plus unclaimed ones. Raises
    CompileError for an unsupported goal op or a staged predicate left
    without a measured read."""
    env_expr = env_ref()
    body: List[str] = ["_detail = {}"]
    for op in (o for o in ir.layout if o.stage == "goal"):
        if op.op == "orient":
            # Re-resolve the same orientation token against the prop's stable
            # poses and measure up-axis tilt (yaw-invariant).
            _o = repr((getattr(op, "params", None) or {}).get("orientation"))
            _opts = _fill_field("oriented", "check_opts", op.params or {}, ())
            # The orient op absorbed the prop's on_surface predicate, so read
            # support here too.
            _t_role = (getattr(op, "target_role", "") or "").strip()
            if _t_role:
                t = _raw_name(ir, _t_role)
                body.append(f"_t = measured_prop_for(active_framework(), "
                            f"{env_expr}, {t!r}, context={env_expr})")
            for p in _raw_names(ir, op.prop_role):
                body.append(f"_p = measured_prop_for(active_framework(), "
                            f"{env_expr}, {p!r}, context={env_expr})")
                body.append(f"_detail[{f'orient:{p}'!r}] = "
                            f"bool(is_oriented(_p, {_o}{_opts}))")
                if _t_role:
                    body.append(f"_detail[{f'on:{p}->{t}'!r}] = "
                                f"bool(is_on(_p, _t))")
            continue
        if op.op == "rotate":
            # world-z yaw relative to the orientation at episode reset.
            _d = repr(float((getattr(op, "params", None) or {})
                            .get("degrees", 0.0)))
            _opts = _fill_field("rotated", "check_opts", op.params or {}, ())
            # as with orient, the op absorbed the prop's on_surface predicate.
            _t_role = (getattr(op, "target_role", "") or "").strip()
            if _t_role:
                t = _raw_name(ir, _t_role)
                body.append(f"_t = measured_prop_for(active_framework(), "
                            f"{env_expr}, {t!r}, context={env_expr})")
            for p in _raw_names(ir, op.prop_role):
                body.append(f"_p = measured_prop_for(active_framework(), "
                            f"{env_expr}, {p!r}, context={env_expr})")
                body.append(f"_detail[{f'rotate:{p}'!r}] = "
                            f"bool(is_rotated(_p, {_d}{_opts}))")
                if _t_role:
                    body.append(f"_detail[{f'on:{p}->{t}'!r}] = "
                                f"bool(is_on(_p, _t))")
            continue
        if op.op == "set_state":
            # the joints must still rest at the state the goal op wrote.
            st = (getattr(op, "params", None) or {}).get("state", 1.0)
            _ifart = bool((getattr(op, "params", None) or {}).get("if_articulated"))
            if isinstance(st, dict):
                arg = ("{" + ", ".join(f"{str(k)!r}: {float(v)}"
                                       for k, v in st.items()) + "}")
            else:
                arg = f"{float(st)}"
            for p in _raw_names(ir, op.prop_role):
                body.append(f"_p = measured_prop_for(active_framework(), "
                            f"{env_expr}, {p!r}, context={env_expr})")
                tol = (getattr(op, "params", None) or {}).get("tol")
                tol_arg = f", tol={float(tol)}" if tol is not None else ""
                if _ifart:
                    body.append("if _p.get_state():")
                    body.append(f"{_IND}_detail[{f'set_state:{p}'!r}] = "
                                f"bool(is_at_state(_p, {arg}{tol_arg}))")
                else:
                    body.append(f"_detail[{f'set_state:{p}'!r}] = "
                                f"bool(is_at_state(_p, {arg}{tol_arg}))")
            continue
        pred = _RAW_CHECKS.get(op.op)
        if pred is None:
            raise CompileError(
                f"measured_raw checks support {sorted(_RAW_CHECKS)} goal ops "
                f"+ set_state only (got {op.op!r}) — add the measured read "
                f"to placement_ops first")
        t = _raw_name(ir, op.target_role)
        body.append(f"_t = measured_prop_for(active_framework(), "
                    f"{env_expr}, {t!r}, context={env_expr})")
        for p in _raw_names(ir, op.prop_role):
            body.append(f"_p = measured_prop_for(active_framework(), "
                        f"{env_expr}, {p!r}, context={env_expr})")
            # beside reads its direction token, or a swapped layout would pass.
            _dir = getattr(op, "direction", None) if op.op == "beside" else None
            _args = f"_p, _t, direction={_dir!r}" if _dir else "_p, _t"
            # A prop can resolve to a welded fixture (a sink) at runtime; the
            # robot cannot move it, so skip its key. set_state above is not
            # guarded: welded fixtures' joints (a microwave door) do move.
            body.append("if not getattr(_p, 'is_welded', False):")
            body.append(f"{_IND}_detail[{f'{op.op}:{p}->{t}'!r}] = "
                        f"bool({pred}({_args}))")
    # `released` predicates have no LayoutOp, so read them per predicate:
    # the prop is static and not touching the robot.
    from robocommons.core.compiler.spec_builder import _role_for_ref
    _plan_preds = getattr(getattr(ir, "plan", None), "predicates", None) or []
    _by_name = {p.name: p for p in _plan_preds}
    for _pred_name in (_staged_predicate_names(ir) if _by_name else []):
        _pd = _by_name.get(_pred_name)
        if _pd is None or (_pd.kind or "").strip() != "released":
            continue
        _refs = (_pd.params or {}).get("props", [])
        _refs = list(_refs) if isinstance(_refs, (list, tuple)) else [_refs]
        for _ref in _refs:
            _role = _role_for_ref(_ref, list(ir.sources))
            if _role is None:
                raise CompileError(
                    f"released predicate {_pred_name!r} references "
                    f"{_ref!r}, which resolves to no source role — cannot "
                    f"emit its measured is_released read")
            for p in _raw_names(ir, _role):
                body.append(f"_p = measured_prop_for(active_framework(), "
                            f"{env_expr}, {p!r})")
                body.append(f"_detail[{f'released:{p}'!r}] = "
                            f"bool(is_released(_p))")
    # Per-op detail goes in a side channel; callers assert the return `is True`.
    body.append("self._raw_check_detail = _detail")
    block = "\n".join(body)  # shared reads; per-method verdict appended below
    # Parity gate: reads come from goal ops, not predicates, and op folding can
    # leave a staged predicate with no read (a silently weaker judge). Each
    # predicate with a raw read contract must contribute a _detail key.
    _kind_by_name = {p.name: (getattr(p, "kind", "") or "").strip()
                     for p in _plan_preds}
    _heads_by_name: Dict[str, List[str]] = {}
    for _name in _staged_predicate_names(ir):
        _kind = _kind_by_name.get(_name, "")
        _prefixes = _RAW_CHECK_PREFIXES.get(_kind)
        if _prefixes is None:
            if _kind == "reads":
                # reads always diverts to free-form; one reaching here would
                # ship a judge that never checks the label.
                raise CompileError(
                    f"parity_uncovered: staged predicate {_name!r} (reads) "
                    f"has no measured raw read — reads diverts to free-form "
                    f"self-authoring, where the agent authors the check.")
            continue   # no raw read contract (cluttered/partition)
        _refs = list(getattr(_by_name.get(_name), "references", None)
                     or []) if _by_name else []
        if not any(f"_detail['{_pfx}" in block for _pfx in _prefixes):
            raise CompileError(
                f"parity_uncovered: staged predicate {_name!r} ({_kind}, "
                f"props {_refs}) contributes NO measured read to the judge — "
                f"expected a _detail key prefixed {list(_prefixes)}; goal-op "
                f"folding starved it. Declining to free-form instead of "
                f"shipping a weakened judge.")
        # Per-prop parity: a sibling's read can satisfy the kind check, so each
        # subject instance must head a key, delimited by '->' or the closing
        # quote ('Plate' must not match 'Plate_2'). Unresolvable subject: kind check only.
        _pd = _by_name.get(_name)
        _params = getattr(_pd, "params", None) or {}
        _raw_subjects = _params.get(_RAW_SUBJECT_FIELDS[_kind])
        _subject_refs = (list(_raw_subjects)
                         if isinstance(_raw_subjects, (list, tuple))
                         else [_raw_subjects] if _raw_subjects else _refs[:1])
        if _subject_refs:
            try:
                _snames = []
                for _ref in _subject_refs:
                    _srole = _role_for_ref(_ref, list(ir.sources))
                    if _srole:
                        _snames.extend(_raw_names(ir, _srole))
            except Exception:
                _snames = []
            _heads_by_name[_name] = [f"{_pfx}{_sn}" for _pfx in _prefixes
                                     for _sn in _snames]
            for _sn in _snames:
                if not any(f"_detail['{_pfx}{_sn}->" in block
                           or f"_detail['{_pfx}{_sn}'" in block
                           for _pfx in _prefixes):
                    raise CompileError(
                        f"parity_uncovered: staged predicate {_name!r} "
                        f"({_kind}) names prop {_sn!r} but contributes no "
                        f"measured read for it (a same-kind sibling's read "
                        f"satisfied the kind — op folding starved this "
                        f"instance). Declining to free-form instead of "
                        f"shipping a weakened judge.")
    # Each method judges its own keys plus unclaimed ones, so a failure names its
    # predicate; a method with no heads judges the full conjunction.
    _all_claimed = sorted({h for hs in _heads_by_name.values() for h in hs})
    out = []
    for name in _staged_predicate_names(ir):
        _heads = _heads_by_name.get(name) or []
        if _heads:
            tail = (
                f"_own = [k for k in _detail if any(k == _h or "
                f"k.startswith(_h + '->') for _h in {_heads!r})]\n"
                f"_orphan = [k for k in _detail if not any(k == _h or "
                f"k.startswith(_h + '->') for _h in {_all_claimed!r})]\n"
                f"return all(_detail[k] for k in _own + _orphan)"
            )
        else:
            tail = "return all(_detail.values())"
        out.append(f"def {_lc('stage_check_prefix')}{name}(self) -> bool:\n"
                   + _indent(block + "\n" + tail, 1))
    return out


def _render_success(ir: TaskSpec) -> str:
    """``_success``: evaluate each stage (honouring ``negate``), record it with a
    bare ``_metric_stage`` statement, then return ``all(conditions)``."""
    stages = _style_stages(ir)
    lines: List[str] = ["self._success_check = True"]
    cond_vars: List[str] = []
    for st in stages:
        var = f"cond_{st.stage_idx}"
        cond_vars.append(var)
        expr = f"self.{_lc('stage_check_prefix')}{st.predicate_name}()"
        if st.negate:
            expr = f"not {expr}"
        lines.append(f"{var} = {expr}")
    for st in stages:
        # a bare statement: its None return must not be consumed.
        frag = _hook("metric_stage", idx=st.stage_idx, cond=f"cond_{st.stage_idx}")
        if frag != "pass":   # opted-out sentinel is dead code mid-body
            lines.append(frag)
    lines.append(f"conditions = [{', '.join(cond_vars)}]")
    frag = _hook("metric_finalize", success="all(conditions)")
    if frag != "pass":       # opted-out sentinel is dead code mid-body
        lines.append(frag)
    lines.append("self._success_check = all(conditions)")
    lines.append("return self._success_check")
    return "\n".join(lines)


# ── Companion code ───────────────────────────────────────────────────────────


def _companions(task_name: str) -> str:
    """The framework's companion code emitted beside the task; '' when none or on error."""
    try:
        fn = getattr(_sc().active_framework(), "emit_companions", None)
        return str(fn(task_name) or "") if callable(fn) else ""
    except Exception:
        return ""


COMPANION_MARK = "# --- robocommons companion:"
"""Header prefix for sections of ``emit_companions`` output. A descriptor
with several independent companion sections starts each with a line
beginning with this prefix, so :func:`splice_companions` can add only the
sections a draft is missing."""


def splice_companions(code: str, task_name: str) -> str:
    """Append the active framework's companion code to model-authored ``code``.

    ``emit_class`` adds companions itself; this is for code the authoring
    model wrote. Each section is appended only if ``code`` lacks it
    (:func:`_block_present`) and the result still parses; a section that
    would not parse is skipped. With no companion code (RoboEval), ``code``
    is returned unchanged.

    Splicing per section matters: keying on the companion's top-level names
    would skip the alias-map section, which defines no name, whenever a
    draft already wrote the config class. Keep independent obligations
    (class definition, registration, aliases) in separate marked sections,
    since a class name cannot prove its registry assignment.
    """
    import ast
    comp = _companions(task_name)
    if not comp:
        return code
    out = code
    for block in _companion_blocks(comp):
        if _block_present(block, out):
            continue
        candidate = out.rstrip() + "\n\n" + block.rstrip("\n") + "\n"
        try:
            ast.parse(candidate)
        except SyntaxError:
            continue
        out = candidate
    return out


def _companion_blocks(comp: str) -> list:
    """Split companion code on ``COMPANION_MARK`` header lines; no header gives one block."""
    out: list = []
    cur: list = []
    for line in comp.splitlines(keepends=True):
        if line.startswith(COMPANION_MARK) and cur:
            out.append("".join(cur))
            cur = []
        cur.append(line)
    if cur:
        out.append("".join(cur))
    return out


def _block_present(block: str, code: str) -> bool:
    """True when ``code`` already carries this companion section, verbatim, without
    comments, or rewritten with the same definitions."""
    names = _top_names(block)
    if names & _top_names(code):
        return True                      # hand-rewritten: same definitions
    head = block.splitlines()[0] if block.splitlines() else ""
    if head.startswith(COMPANION_MARK):
        if head in code:
            return True                  # verbatim: the header is there
    body = _uncommented(block)
    return bool(body) and body in _uncommented(code)  # comment-compressed


def _top_names(src: str) -> set:
    """Top-level class/def names ``src`` binds. Unparseable → empty set."""
    import ast
    try:
        tree = ast.parse(src)
    except SyntaxError:
        return set()
    return {n.name for n in tree.body
            if isinstance(n, (ast.ClassDef, ast.FunctionDef,
                              ast.AsyncFunctionDef))}


def _uncommented(src: str) -> str:
    """``src`` with Python comments and blank lines dropped (preserving ``#`` inside string literals)."""
    import io
    import tokenize

    comment_spans: dict[int, int] = {}
    try:
        for tok in tokenize.generate_tokens(io.StringIO(src).readline):
            if tok.type == tokenize.COMMENT:
                comment_spans.setdefault(tok.start[0], tok.start[1])
    except (tokenize.TokenError, IndentationError):
        return "\n".join(t for t in (ln.split("#", 1)[0].rstrip()
                                     for ln in src.splitlines()) if t)
    out = []
    for lineno, ln in enumerate(src.splitlines(), start=1):
        col = comment_spans.get(lineno)
        cleaned = (ln[:col] if col is not None else ln).rstrip()
        if cleaned:
            out.append(cleaned)
    return "\n".join(out)
