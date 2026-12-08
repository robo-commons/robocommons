"""The scene compiler's entry point: turn a TaskSpec into the source of a task
class.

:func:`emit_class` renders the class for the active framework. Unless
``validate=False``, it first runs ``TaskSpec.validate``, then requires that the
code plus the framework's companion code parses and imports nothing from
RoboCommons outside ``robocommons.core``, and that the task code passes the
codegen guards. A template that would need such an import raises
CompileError, and the caller falls back to the authoring model.
``validate=False`` returns an unchecked scaffold for inspection only. These
checks are static; boot, physics and task meaning are validated elsewhere.

The compiler is three modules: this one assembles the class,
:mod:`compiler_render` renders its methods, and :mod:`compiler_tables` holds
the tables and helpers both use. Shared names are re-exported here, and the
renderers read ``active_framework`` from this module at call time.

Sections, in order:

- Compiling a TaskSpec: ``emit_class``.
- The harness version stamp: the checkout's git SHA, written into the
  emitted code as a ``# robocommons-emit-sha:`` line.
- Public names.
"""
from __future__ import annotations

import ast
import re
from typing import List

from robocommons.core.compiler.task_spec import (
    TaskSpec,
)
from robocommons.core.framework import active_framework
from robocommons.core.compiler.layout_solver import _is_scene_fixture

# Re-exported so existing import paths keep working.
from robocommons.core.compiler.compiler_tables import (  # noqa: F401
    CompileError,
    CompiledTask,
    _CANONICAL_KINDS,
    _ENV_HOOKS_DEFAULT,
    _ENV_OPS,
    _IND,
    _LIFECYCLE_DEFAULT,
    _MEASURED,
    _OP_PRIMITIVE_METHODS,
    _PARTITION_KINDS,
    _PROP_OPS,
    _RAW_CHECK_PREFIXES,
    _RAW_SUBJECT_FIELDS,
    _RAW_CHECKS,
    _RAW_GROUP_OPS,
    _RAW_OPS,
    _assert_pure_body,
    _base_surface_role,
    _bool,
    _build_ep_meta,
    _enforce_postcondition,
    _factory_content,
    _indent,
    _ir_seed,
    _is_factory_source,
    _is_list_role,
    _movable_handles,
    _partition_dim_for_role,
    _predicate_body,
    _preset_path_expr,
    _primary_surface_role,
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

# Re-exported render helpers.
from robocommons.core.compiler.compiler_render import (  # noqa: F401
    _all_ops_measured,
    _any_ops_measured,
    _companions,
    _env_hooks,
    _hook,
    env_ref,
    _lc,
    _lifecycle,
    _metric_init_call,
    _op_measured,
    _op_methods,
    _placement_style,
    _render_checks,
    _render_checks_raw,
    _render_factory_construct,
    _render_imports,
    _initial_identity_specs,
    _render_init,
    _render_initial_block,
    _render_items,
    _render_layout_block,
    _render_layout_block_raw,
    _render_robocommons_rng_method,
    _render_op,
    _render_op_raw,
    _render_success,
    _required_task_methods,
    _verb,
    splice_companions,
)


# ── Compiling a TaskSpec ───────────────────────────────────────────────────────


def emit_class(ir: TaskSpec, *, validate: bool = True) -> CompiledTask:
    """Compile ``ir`` to a :class:`CompiledTask` for the active framework.

    Raises CompileError, ``SpecValidationError`` or ``InfeasibleTaskError``
    when it cannot. ``validate=False`` skips the checks, for inspecting a
    scaffold; it does not get a task past validation.
    """
    if validate:
        ir.validate()

    # Stages, not predicates, set the substage count.
    n_stages = len(_style_stages(ir))
    class_name = ir.plan.task_name
    intent = (ir.plan.intent or "").strip().replace('"""', "'''")
    fw = active_framework()
    _eval_replays = callable(getattr(fw, "emit_episode_spec", None))
    from robocommons.core.intake.manifest_expander import ManifestExpander
    from robocommons.core.intake.manifest_input import ConstraintDecl
    invariants = ManifestExpander()._expand_invariants(
        tuple(ConstraintDecl(kind=p.kind, params=p.params)
              for p in ir.plan.invariant_predicates), ir.plan.assets)

    from robocommons.core.compiler.native_bindings import (
        uses_native_orientation, orientation_bindings, validate_orientation_bindings)
    native_orientation = uses_native_orientation(ir)
    orientation_api = None
    if native_orientation:
        orientation_api = orientation_bindings(fw)
        if orientation_api is None:
            raise CompileError("Native orientation lowering unavailable: descriptor must declare "
                               "orientation_codegen(); preserve the orientation goal and use native authoring.")
        validate_orientation_bindings(ir, orientation_api)
    imports = _render_imports(ir)
    if orientation_api:
        imports.append("import mujoco")
        imports.extend(orientation_api.get("imports", []))
    # Optional placement_ops imports, emitted only when the plan uses them.
    _kinds_present = {(getattr(p, "kind", "") or "").strip()
                      for p in ir.plan.predicates}
    _needs_orient = ("oriented" in _kinds_present
                     or any(o.op == "orient" for o in ir.layout))
    _needs_rotate = ("rotated" in _kinds_present
                     or any(o.op == "rotate" for o in ir.layout))
    _needs_flat = any((o.params or {}).get("flat") for o in ir.layout)
    _needs_released = "released" in _kinds_present
    _initial_decls = ((getattr(ir.plan, "metadata", None) or {})
                      .get("init_decls") or ())
    _compact_initial = any(
        isinstance(d, dict) and d.get("kind") == "cluttered"
        and (d.get("params") or {}).get("mode") in {
            "cluster", "mixed_cluster", "compact", "scatter_around"}
        for d in _initial_decls)
    _randomize_each = any(
        isinstance(d, dict) and d.get("kind") in {"randomized_pose", "randomize_pose"}
        and (d.get("params") or {}).get("per_episode") is True
        for d in _initial_decls)
    _needs_initial_identity = bool(_initial_identity_specs(ir))
    if _placement_style() == "measured_raw":
        _raw_imported = ["in_view_in_reach", "is_at_state", "is_beside",
                         "is_inside", "is_on",
                         "place_beside",
                         "place_inside", "place_on", "quiesce_props",
                         "scatter_on", "stack_on"]
        if _eval_replays:
            _raw_imported.append("recapture_episode_t0")
        if _compact_initial:
            _raw_imported.append("arrange_clusters")
        if _compact_initial and _randomize_each:
            _raw_imported.append("jitter_pose")
        if any(o.op in ("grid", "line") for o in ir.layout):
            _raw_imported += ["place_in_grid", "place_in_line"]
        if _needs_orient:
            _raw_imported += ["is_oriented", "place_oriented"]
        if _needs_rotate:
            _raw_imported += ["is_rotated", "place_rotated"]
        if _needs_flat:
            _raw_imported += ["place_flat"]
        if _needs_released:
            _raw_imported += ["is_released"]
        # Every emitted helper call needs its import, or the task ships a NameError.
        if any((o.params or {}).get("randomize") in ("jitter", "yaw")
               for o in ir.layout):
            _raw_imported += ["jitter_pose"]
        _fw_name = str(getattr(fw, "name", "") or "").strip()
        _self_activate_spec = ""
        if _fw_name and _fw_name != "roboeval":
            from robocommons.core.framework import _NAMED_DESCRIPTORS
            _self_activate_spec = (
                _fw_name if _fw_name.lower() in _NAMED_DESCRIPTORS
                else f"{type(fw).__module__}:{type(fw).__name__}"
            )
            if "import os" not in imports:
                imports.append("import os")
        imports += [
            "from numpy.random import default_rng",
            (
                "from robocommons.core.framework import active_framework, set_framework_by_name"
                if _self_activate_spec
                else "from robocommons.core.framework import active_framework"
            ),
            "from robocommons.core.measured_prop import measured_prop_for",
            "from robocommons.core.placement_ops import "
            + ", ".join(sorted(_raw_imported)),
            "from robocommons.core.scene_context import raw_scene_context",
        ]
        if _self_activate_spec:
            imports += [
                'if not os.environ.get("ROBOCOMMONS_FRAMEWORK") and active_framework().name == "roboeval":',
                f"    set_framework_by_name({_self_activate_spec!r})",
            ]
    else:
        _self_activate_spec = ""
        # Templates for framework verbs call the same measured placement_ops checks.
        imports.append("from robocommons.core.placement_ops import is_on"
                       + (", is_inside" if "inside" in _kinds_present else "")
                       + (", is_beside" if "beside" in _kinds_present else "")
                       + (", is_oriented" if _needs_orient and not native_orientation else "")
                       + (", is_released" if _needs_released else "")
                       + (", is_rotated" if _needs_rotate and not native_orientation else "")
                       + (", place_flat" if _needs_flat and not native_orientation else "")
                       + (", set_quaternion_in_place"
                          if "reads" in _kinds_present or _needs_initial_identity
                          else ""))
        if _compact_initial and _randomize_each:
            imports.append(
                "from robocommons.core.placement_ops import jitter_pose, quiesce_props")
    # A framework with scene_for_preset gets _ROBOCOMMONS_PRESET/_ROBOCOMMONS_ROBOT hints
    # instead of RoboEval's _PRESET_PATH.
    preset_name = (ir.preset or "").strip()
    preset_native = bool(preset_name) and callable(
        getattr(fw, "scene_for_preset", None))
    preset_expr = "" if preset_native else _preset_path_expr(ir)
    robot_name = (getattr(ir, "robot", "") or "").strip()
    # One donor pair per instance name (<cls>, <cls>_1, ...), as the layout reads them.
    donor_sources = tuple(
        (nm, s.xml_path) for s in ir.sources
        if getattr(s, "xml_path", "")
        for nm in _raw_names(ir, s.role))
    donor_rest_quats = {
        name: tuple(float(v) for v in s.rest_quat) for s in ir.sources
        if s.xml_path and s.rest_quat for name in _raw_names(ir, s.role)
    }
    _rest_arg = (f",\n                                   donor_rest_quats={donor_rest_quats!r}"
                 if donor_rest_quats else "")
    # scene_native props are bodies already in the preset scene, bound by name at boot.
    scene_native_props = tuple(
        s.cls for s in ir.sources
        if getattr(s, "kind", "") == "scene_native")
    # (alias, native_word) clone pairs; aliases must match _raw_names numbering.
    _clones: List[tuple] = []
    for s in ir.sources:
        if getattr(s, "kind", "") != "scene_native":
            continue
        _names = [s.cls] + [f"{s.cls}_{i}" for i in range(1, int(s.count or 1))]
        _word = getattr(s, "clone_of", "") or s.cls
        # clone_of clones every instance; a plain count>1 source keeps its first native.
        _clones += [(nm, _word) for nm in
                    (_names if getattr(s, "clone_of", "") else _names[1:])]
    clone_sources = tuple(_clones)
    # Explicit word -> scene body from the manifest; the boot never guesses by substring.
    scene_aliases = {s.cls: s.body for s in ir.sources
                     if getattr(s, "kind", "") == "scene_native"
                     and getattr(s, "body", "") and not s.clone_of}
    # No preset but donors and a surface fixture: boot from a synthesized
    # ground + surface-box scaffold sized from the workspace.
    _surface_src = next(
        (s for s in ir.sources if getattr(s, "kind", "") == "preset"), None)
    scaffold_native = (not preset_native and not preset_expr
                       and bool(donor_sources) and _surface_src is not None)
    # Native presets need their scene builder even for an empty investigation
    # shell. A preset hint alone does not register a native task config.
    composed_native = preset_native or scaffold_native

    parts: List[str] = []
    parts.append(f'"""Auto-compiled by scene_compiler.emit_class from a TaskSpec.\n\n'
                 f'Task: {class_name} — {intent}\n'
                 # Claim only what was checked here.
                 f'Emit-time checks: {"static guards passed" if validate else "skipped; diagnostic scaffold only"}. '
                 f'Boot, placement and seed-replay are judged by '
                 f'validate_task_draft, not here.\n"""')
    # Stamp the emitting tree's SHA so the validator can report version skew.
    parts.append(f"# robocommons-emit-sha: {harness_git_sha()}")
    imports_part = len(parts)
    parts.append("\n".join(imports))
    parts.append("")
    if preset_native:
        # Scene builder runs at boot, not import, so the module imports
        # without the framework installed. Preset fixtures are fetched by name
        # and must resolve to aliases.
        preset_fixtures = tuple(
            s.cls for s in ir.sources if getattr(s, "kind", "") == "preset")
        # Optional kwargs are omitted when empty.
        _scene_props_arg = (
            f",\n                                   "
            f"scene_props={scene_native_props!r}"
            if scene_native_props else "")
        _clone_arg = (
            f",\n                                   "
            f"clone_sources={clone_sources!r}"
            if clone_sources else "")
        _alias_arg = (
            f",\n                                   "
            f"aliases={scene_aliases!r}"
            if scene_aliases else "")
        _prune_arg = (
            ",\n                                   "
            "prune_native_clutter=True"
            if bool((getattr(ir.plan, "metadata", None) or {})
                    .get("prune_native_clutter")) else "")
        parts.append(
            "def _robocommons_scene():\n"
            '    """Resolve the preset via the active framework\'s '
            "scene_for_preset and\n"
            "    compose the manifest donor MJCFs into it (invoked at boot, "
            'not import)."""\n'
            "    from robocommons.core.scene_assembly import "
            "build_preset_env_kwargs\n"
            f"    return build_preset_env_kwargs({preset_name!r},\n"
            f"                                   robot={robot_name or None!r},\n"
            f"                                   donor_sources="
            f"{donor_sources!r},\n"
            f"                                   seed={int(ir.seed)},\n"
            f"                                   fixtures={preset_fixtures!r}"
            f"{_scene_props_arg}{_clone_arg}{_alias_arg}{_prune_arg}{_rest_arg})")
        parts.append("")
    elif scaffold_native:
        # Scaffold builder, also run at boot rather than import.
        _ws = dict((getattr(ir.plan, "metadata", None) or {})
                   .get("workspace") or {}) or None
        parts.append(
            "def _robocommons_scene():\n"
            '    """Synthesize a ground+table scaffold sized from the workspace '
            "and\n"
            "    compose the manifest donor MJCFs onto it (invoked at boot, "
            'not import)."""\n'
            "    from robocommons.core.scene_assembly import "
            "build_scaffold_env_kwargs\n"
            f"    return build_scaffold_env_kwargs({_surface_src.cls!r},\n"
            f"                                     workspace={_ws!r},\n"
            f"                                     donor_sources="
            f"{donor_sources!r},\n"
            f"                                     seed={int(ir.seed)}{_rest_arg})")
        parts.append("")

    base_decl_fn = getattr(fw, "base_class_decl", None)
    if not callable(base_decl_fn):
        raise CompileError(
            f"active framework {type(fw).__name__} does not implement "
            f"base_class_decl() — the FrameworkDescriptor contract is required."
        )
    base_decl = str(base_decl_fn())
    cls_lines: List[str] = [f"class {class_name}({base_decl}):"]
    cls_lines.append(_indent(f'"""{intent}"""', 1))
    cls_lines.append("")
    if robot_name:
        cls_lines.append(_indent(f"_ROBOCOMMONS_ROBOT = {robot_name!r}", 1))
    _robot_pose = (ir.plan.metadata or {}).get("robot_pose")
    if _robot_pose is not None:
        from robocommons.domains.manifest.schema import RobotPoseSpec
        _robot_pose = RobotPoseSpec.model_validate(_robot_pose).model_dump()
        cls_lines.append(_indent(f"_ROBOCOMMONS_ROBOT_POSE = {_robot_pose!r}", 1))
    _robot_config = (ir.plan.metadata or {}).get("robot_config")
    if _robot_config is not None:
        from robocommons.core.framework import validate_domain_options
        validate_domain_options({"robot_config": _robot_config})
        cls_lines.append(_indent(f"_ROBOCOMMONS_ROBOT_CONFIG = {_robot_config!r}", 1))
    if preset_expr:
        cls_lines.append(_indent(f"_PRESET_PATH = {preset_expr}", 1))
    elif preset_native:
        cls_lines.append(_indent(f"_ROBOCOMMONS_PRESET = {preset_name!r}", 1))
        cls_lines.append(_indent("_ROBOCOMMONS_SCENE = _robocommons_scene", 1))
        # Filled at boot from _ROBOCOMMONS_SCENE.
        cls_lines.append(_indent("ROBOCOMMONS_ENV_KWARGS = None", 1))
    elif scaffold_native:
        cls_lines.append(_indent("_ROBOCOMMONS_SCENE = _robocommons_scene", 1))
        cls_lines.append(_indent("ROBOCOMMONS_ENV_KWARGS = None", 1))
    # The robot base anchors to the chosen workspace fixture, not the settled
    # props. Without a body, the boot resolves the surface word after binding.
    _wb = dict((getattr(getattr(ir, "plan", None), "metadata", None) or {})
               .get("workspace_binding") or {})
    if not _wb.get("body"):
        # Anchor at the surface the props start on, else the goal surface, else
        # the preset surface; a generic surface can stand the robot metres away.
        _anchor_cls = None
        for _stage in ("initial", "goal"):
            for _op in (getattr(ir, "layout", None) or ()):
                _op_name = getattr(_op, "op", "")
                _anchor_role = (getattr(_op, "prop_role", "")
                                if _op_name == "set_state"
                                else getattr(_op, "target_role", ""))
                if (getattr(_op, "stage", "") == _stage
                        and _op_name in ("on", "inside", "scatter", "set_state")
                        and _anchor_role):
                    if (_op_name == "set_state"
                            and not _is_scene_fixture(
                                ir.plan, _anchor_role, ir.sources)):
                        continue
                    _asrc = next(
                        (s for s in (getattr(ir, "sources", None) or ())
                         if s.role == _anchor_role
                         and s.kind in ("scene_native", "preset")), None)
                    if _asrc is not None:
                        _anchor_cls = str(_asrc.cls)
                        break
            if _anchor_cls:
                break
        if _anchor_cls:
            _wb = {"word": _anchor_cls, "kind": "top"}
        elif _surface_src is not None:
            _wb = {"word": str(_surface_src.cls), "kind": "top"}
    # Carry a locative qualifier ("the counter next to the sink") on the binding
    # so base placement honours which counter the user meant.
    if _wb and "anchor" not in _wb:
        plan = getattr(ir, "plan", None)
        _cand_decls = [("initial", _d) for _d in (
            (getattr(plan, "metadata", None) or {}).get("init_decls") or ())]
        _cand_decls += [
            ("goal", {"params": (_p.get("params") if isinstance(_p, dict)
                                 else getattr(_p, "params", None)) or {}})
            for _p in (getattr(plan, "predicates", None) or ())]
        for _stg, _d9 in _cand_decls:
            pp = (_d9.get("params") if isinstance(_d9, dict) else None) or {}
            sa = pp.get("surface_anchor")
            if sa and str(pp.get("surface", _wb.get("word"))) == \
                    str(_wb.get("word")):
                _wb["anchor"] = str(sa)
                # A goal anchor steers the goal stance but must not narrow initial staging.
                _wb["anchor_stage"] = _stg
                break
    # Narrow the seat to the surface strip nearest the anchor, clipped to the
    # measured reachable rect in plan.metadata; no measurements means no clip.
    # Only an on/scatter op at the anchor's own stage is clipped.
    if _wb.get("anchor") and _wb.get("anchor_stage"):
        md = (getattr(getattr(ir, "plan", None), "metadata", None) or {})
        rows = [r for r in (md.get("measured_workspaces") or ())
                  if isinstance(r, dict)]
        stg = str(_wb["anchor_stage"])
        _op0 = None
        for _o in (getattr(ir, "layout", None) or ()):
            if (getattr(_o, "stage", "") == stg
                    and getattr(_o, "op", "") in ("on", "scatter")):
                _s = next(
                    (s for s in (getattr(ir, "sources", None) or ())
                     if s.role == getattr(_o, "target_role", "")), None)
                if _s is not None and str(_s.cls) == str(_wb.get("word")):
                    _op0 = _o
                    break
        row = next(
            (r for r in rows
             if str(_wb.get("word", "")).lower() in
             (str(r.get("name", "")) + " " + str(r.get("body", ""))).lower()),
            None) if _op0 is not None else None
        # Anchor word -> measured body XY; unresolved means no clip, never a guessed side.
        mbd = dict(md.get("measured_bodies") or {})
        axy = mbd.get(str(_wb["anchor"])) or next(
            (v for k, v in mbd.items()
             if str(_wb["anchor"]).lower() in str(k).lower()), None)
        srect = (row or {}).get("surface_rect_xy")
        if row is not None and axy is not None and srect:
            def _bounds0(cs):
                return ((float(cs["center"][0]) - float(cs["size_m"][0]) / 2,
                         float(cs["center"][0]) + float(cs["size_m"][0]) / 2),
                        (float(cs["center"][1]) - float(cs["size_m"][1]) / 2,
                         float(cs["center"][1]) + float(cs["size_m"][1]) / 2))

            def _isect0(a, b):
                x, _x = max(a[0][0], b[0][0]), min(a[0][1], b[0][1])
                y, _y = max(a[1][0], b[1][0]), min(a[1][1], b[1][1])
                return (((x, _x), (y, _y))
                        if x < _x and y < _y else None)

            sx, _sx = float(srect[0][0]), float(srect[0][1])
            sy, _sy = float(srect[1][0]), float(srect[1][1])
            ax, ay = float(axy[0]), float(axy[1])
            # Strip = the half of the surface nearest the anchor; use an
            # anchor-width band if a task needs finer than half the surface.
            edges = [
                (abs(ax - sx),
                 ((sx, (sx + _sx) / 2), (sy, _sy))),
                (abs(_sx - ax),
                 (((sx + _sx) / 2, _sx), (sy, _sy))),
                (abs(ay - sy),
                 ((sx, _sx), (sy, (sy + _sy) / 2))),
                (abs(_sy - ay),
                 ((sx, _sx), ((sy + _sy) / 2, _sy)))]
            strip = min(edges, key=lambda e: e[0])[1]
            rects = ([_bounds0(row["largest_reachable_rect"])]
                       if row.get("largest_reachable_rect") else [])
            rects += [_bounds0(_rr) for _rr in
                        (row.get("reachable_rects") or ())]
            clip = next((c for c in (_isect0(strip, r) for r in rects)
                           if c is not None), None)
            if clip is not None:
                # place_on clamps its default XY into this rect at runtime.
                _wb["seat_rect"] = [
                    [round(clip[0][0], 3), round(clip[0][1], 3)],
                    [round(clip[1][0], 3), round(clip[1][1], 3)]]
            else:
                from robocommons.core.compiler.task_spec import InfeasibleTaskError
                short = None
                for _r in rects:
                    gx = max(0.0, strip[0][0] - _r[0][1],
                               _r[0][0] - strip[0][1])
                    gy = max(0.0, strip[1][0] - _r[1][1],
                               _r[1][0] - strip[1][1])
                    g = (gx ** 2 + gy ** 2) ** 0.5
                    short = g if short is None else min(short, g)
                # Refuse at compile time with the gap, the rects and the alternatives.
                msg = (
                    "anchored seat strip along %r edge of %r "
                    "x[%.2f,%.2f] y[%.2f,%.2f] " % (
                        str(_wb["anchor"]), str(_wb.get("word")),
                        strip[0][0], strip[0][1],
                        strip[1][0], strip[1][1])
                    + (("lies %.2f m beyond the reachable rect "
                        "x[%.2f,%.2f] y[%.2f,%.2f]" % (
                            short, rects[0][0][0], rects[0][0][1],
                            rects[0][1][0], rects[0][1][1]))
                       if rects else
                       "has no measured reachable rect on this surface "
                       "at the probe stance"))
                err = InfeasibleTaskError(msg)
                err.alternatives = [
                    "%s: reachable rect center=(%.2f,%.2f) size=%.2fx%.2f m"
                    % (str(_r1.get("name") or _r1.get("body")),
                       float(_r1["largest_reachable_rect"]["center"][0]),
                       float(_r1["largest_reachable_rect"]["center"][1]),
                       float(_r1["largest_reachable_rect"]["size_m"][0]),
                       float(_r1["largest_reachable_rect"]["size_m"][1]))
                    for _r1 in rows
                    if _r1 is not row and _r1.get("largest_reachable_rect")
                ] + ["base retry (STANCE_RETRY_CAP walks ranked stances "
                     "at boot)"]
                raise err
    if _wb:
        cls_lines.append(_indent(f"_ROBOCOMMONS_WORKSPACE_BINDING = {_wb!r}", 1))
    ep_meta = _build_ep_meta(ir)
    cls_lines.append(_indent(f"_IR_PROVENANCE = {ep_meta!r}", 1))
    if _placement_style() == "measured_raw":
        # A class-attribute seed lets the fixed-seed check in
        # run_g2_codegen_gate reject any default_rng(<int>) in the class.
        # Raw lane only; the verb lane lacks it, like the default_rng import.
        cls_lines.append(_indent(f"_ROBOCOMMONS_SPEC_SEED = {_ir_seed(ir)}", 1))
    cls_lines.append(_indent("_success_check = True", 1))
    cls_lines.append(_indent("_final_metrics = {}", 1))
    cls_lines.append("")

    if invariants:
        cls_lines.append(_indent("_robocommons_invariants_active = False", 1))
        for index, predicate in enumerate(invariants):
            method = ast.parse(predicate.rendered_code.strip()).body[0]
            if not isinstance(method, ast.FunctionDef):
                raise CompileError(f"Invariant {predicate.kind!r} has no executable template")
            method.name = f"_robocommons_invariant_{index}"
            cls_lines.append(_indent(ast.unparse(method), 1))
        check = ["def _check_constraints(self):",
                 "    if not self._robocommons_invariants_active:",
                 "        return True"]
        if _placement_style() == "measured_raw":
            for source in ir.sources:
                names = _raw_names(ir, source.role)
                expressions = [f"measured_prop_for(active_framework(), {env_ref()}, {name!r}, context={env_ref()})"
                               for name in names]
                value = "[" + ", ".join(expressions) + "]" if source.count > 1 else expressions[0]
                check.append(f"    self.{source.handle_name} = {value}")
        for index, predicate in enumerate(invariants):
            key = f"{predicate.name}:{index}"
            check.extend([f"    if not self._robocommons_invariant_{index}():",
                          f"        self._robocommons_invariant_violations.add({key!r})"])
        check.append("    return not self._robocommons_invariant_violations")
        cls_lines.append(_indent("\n".join(check), 1))
        cls_lines.append(_indent("def _invariant_check_props(self):", 1))
        props = [f"*self.{s.handle_name}" if s.count > 1 else f"self.{s.handle_name}"
                 for s in ir.sources if s.kind != "preset"]
        cls_lines.append(_indent(f"return [{', '.join(props)}]", 2))
        cls_lines.append("")

    # Entrypoint names come from the framework lifecycle (RoboEval: _items, _initialize_env).
    cls_lines.append(_indent(f"def {_lc('items_entrypoint')}(self):", 1))
    cls_lines.append(_indent(_render_items(ir), 2))
    cls_lines.append("")

    cls_lines.append(_indent(f"def {_lc('init_entrypoint')}(self):", 1))
    if _robot_config is not None and not composed_native:
        raise CompileError("Native robot_config export requires composed-scene attachment")
    if _robot_pose is not None and not composed_native:
        import math
        pose_init = _env_hooks().get("robot_pose_init")
        if not pose_init:
            raise CompileError("Native task export does not support the declared robot_pose")
        half_yaw = math.radians(_robot_pose["yaw_deg"]) / 2
        cls_lines.append(_indent(pose_init.format(
            position=_robot_pose["position"],
            quaternion=[math.cos(half_yaw), 0., 0., math.sin(half_yaw)]), 2))
    cls_lines.append(_indent(_render_init(ir), 2))
    cls_lines.append("")

    # If the step hook is the framework's own ``step`` (robocasa), keep its
    # signature and delegate; a zero-arg override would break policy rollouts.
    _step_name = _lc("step_hook")
    if _step_name == "step":
        cls_lines.append(_indent("def step(self, *args, **kwargs):", 1))
        cls_lines.append(_indent(_hook("metric_step"), 2))
        if invariants:
            cls_lines.append(_indent("self._check_constraints()", 2))
            cls_lines.append(_indent("result = super().step(*args, **kwargs)", 2))
            cls_lines.append(_indent("self._check_constraints()", 2))
            cls_lines.append(_indent("return result", 2))
        else:
            cls_lines.append(_indent("return super().step(*args, **kwargs)", 2))
    else:
        cls_lines.append(_indent(f"def {_step_name}(self):", 1))
        cls_lines.append(_indent(_hook("metric_step"), 2))
        if invariants:
            cls_lines.append(_indent("self._check_constraints()", 2))
    cls_lines.append("")

    # Composed scenes boot without the framework base constructor, so
    # super().reset() would run on an unconstructed base.
    _reset_super = ("pass" if composed_native
                    else _hook("reset_super"))
    # Frameworks whose reset returns (obs, info) need it returned after layout,
    # except on the raw scene wrapper, whose reset returns None.
    _reset_return = (
        f"\nif not getattr({env_ref()}, '_robocommons_raw_scene', False):\n"
        f"{_IND}return super().{_lc('reset_entrypoint')}()"
        if _lifecycle().get("reset_returns_super") else ""
    )
    # An EpisodeSpec consumer owns the sampled initial poses. Ordinary reset
    # preserves them; explicit goal staging is handled separately below.
    _stage_frag = _hook("metric_stage", idx="idx", cond="False")
    if _eval_replays:
        _layout_frag = (
            f"if getattr({env_ref()}, '_robocommons_raw_scene', False):\n"
            f"{_IND}self._place_initial_layout()")
        if native_orientation:
            _layout_frag += (
                f"\nelse:\n"
                f"{_IND}self._orientation_capture(self.{_lc('items_entrypoint')}())")
        elif _placement_style() == "measured_raw":
            _replay_movables = [
                name for source in (getattr(ir, "sources", None) or ())
                if source.kind in ("construct", "scene_native")
                for name in _raw_names(ir, source.role)
            ]
            if _replay_movables:
                _layout_frag += (
                    f"\nelse:\n"
                    f"{_IND}_movables = [measured_prop_for(active_framework(), "
                    f"{env_ref()}, _nm, context={env_ref()}) for _nm in "
                    f"{_replay_movables!r}]\n"
                    f"{_IND}recapture_episode_t0(_movables)")
    else:
        _layout_frag = "self._place_initial_layout()"
    _reset_frags = [
        _reset_super,
        *(["self._orientation_refs = {}"] if native_orientation else []),
        _metric_init_call(),
        _layout_frag,
    ]
    if _stage_frag != "pass":
        _reset_frags.append(f"for idx in range(1, {n_stages + 1}):\n"
                            f"{_IND}{_stage_frag}")
    if invariants:
        _reset_frags.insert(0, "self._robocommons_invariants_active = False\nself._robocommons_invariant_violations = set()")
        _reset_frags.append("self._robocommons_invariants_active = True\nself._check_constraints()")
    reset_body = "\n".join(
        f for f in _reset_frags if f and f != "pass") + _reset_return
    cls_lines.append(_indent(f"def {_lc('reset_entrypoint')}(self, stage=None, **kwargs):", 1))
    # A goal probe transforms the current episode: never reset its references,
    # metrics, seed, or latched failures, including through a native super reset.
    goal_frags = []
    if _eval_replays and (_placement_style() == "measured_raw" or _any_ops_measured(ir)):
        goal_frags.append(
            f"if not getattr({env_ref()}, '_robocommons_raw_scene', False):\n"
            f"{_IND}raise NotImplementedError("
            "\"Native goal staging is unavailable for this generator-dependent "
            "scaffold; provide a task-local goal hook using native APIs.\")")
    if invariants:
        goal_frags.append("self._check_constraints()")
    goal_frags.append("self._place_goal_layout()")
    if invariants:
        goal_frags.append("self._check_constraints()")
    goal_frags.append("return None")
    cls_lines.append(_indent("if stage == 'goal':", 2))
    cls_lines.append(_indent("\n".join(goal_frags), 3))
    if _placement_style() == "measured_raw":
        # Capture reset(seed=k) so one episode can be replayed even when the
        # framework re-seeds itself every reset.
        cls_lines.append(_indent("_s = kwargs.get('seed')", 2))
        cls_lines.append(_indent("if _s is not None:", 2))
        cls_lines.append(_indent("self._robocommons_reset_seed = int(_s)", 3))
    cls_lines.append(_indent(reset_body, 2))
    cls_lines.append("")

    # Harness-owned entrypoints with fixed names, not framework lifecycle.
    # The goal layout transforms a valid initial layout; after reset every
    # movable is heaped at its XML spawn, so goal placements start from it.
    # Goal draws use the fixed _ROBOCOMMONS_SPEC_SEED over a per-episode
    # initial layout, so goals are reproducible only at seed 0 (what
    # validation probes); re-key goal draws on the episode seed to fix.
    cls_lines.append(_indent("def _place_goal_layout(self):", 1))
    # restage=True keeps correctly seated props in place; the initial stage redraws all.
    if native_orientation:
        # A direct goal probe transforms the current reset; replaying its scatter
        # would move props and invalidate the meaning of a relative rotation.
        cls_lines.append(_indent("if not getattr(self, '_orientation_refs', None):", 2))
        cls_lines.append(_indent("self._place_initial_layout()", 3))
    else:
        cls_lines.append(_indent("self._place_initial_layout(restage=True)", 2))
    cls_lines.append(_indent(_render_layout_block(ir, "goal"), 2))
    cls_lines.append("")
    cls_lines.append(
        _indent("def _place_initial_layout(self, restage=False):", 1))
    cls_lines.append(_indent(_render_initial_block(ir), 2))
    if native_orientation:
        cls_lines.append(_indent("if not restage or not getattr(self, '_orientation_refs', None):", 2))
        # Flip defaults need a measured flat working pose, not an imported
        # storage orientation. Preserve explicit initial orientation clauses.
        import dataclasses
        initial_ops = [op for op in ir.layout if op.stage == "initial"]
        for goal in ir.layout:
            if (goal.stage != "goal" or goal.op != "orient"
                    or str((goal.params or {}).get("orientation")).strip().lower()
                       .replace("-", "_").replace(" ", "_") != "upside_down"):
                continue
            initial = [op for op in initial_ops if op.prop_role == goal.prop_role
                       and (goal.prop_index is None or op.prop_index is None
                            or op.prop_index == goal.prop_index)]
            if goal.prop_index is None and any(op.prop_index is not None for op in initial):
                raise CompileError("Mixed per-instance initial poses require native authoring; "
                                   "preserve each instance's starting clause.")
            if any(op.op not in {"on", "scatter"} or (op.params or {}).get("flat")
                   for op in initial):
                continue
            if not orientation_api.get("height"):
                raise CompileError("Native flip initialization requires a collision-height binding; "
                                   "preserve the initial-state intent with native authoring.")
            completed = ir.plan.initial_state.subgoals_satisfied or []
            # Partial On goals are applied by the initial block too. Their
            # support is the current support, even without an initial LayoutOp.
            surface = (initial[-1] if initial else goal
                       if goal.subgoal_idx in completed else None)
            flat = dataclasses.replace(goal, op="on", stage="initial", params={"flat": True},
                target_role=surface.target_role if surface else _base_surface_role(ir),
                target_index=surface.target_index if surface else None)
            cls_lines.append(_indent("\n".join(_render_op(ir, flat)), 3))
        cls_lines.append(_indent(f"self._orientation_capture(self.{_lc('items_entrypoint')}())", 3))
        from robocommons.core.compiler.native_orientation import native_orientation_methods
        for method in [*native_orientation_methods(orientation_api), *orientation_api.get("helpers", [])]:
            cls_lines.append("")
            cls_lines.append(_indent(method, 1))
    cls_lines.append("")
    if _placement_style() == "measured_raw":
        # Per-episode rng for initial-stage draws; only the raw lane draws.
        cls_lines.append(_indent(_render_robocommons_rng_method(ir), 1))
        cls_lines.append("")

    for method in _render_checks(ir):
        cls_lines.append(_indent(method, 1))
        cls_lines.append("")

    cls_lines.append(_indent(f"def {_lc('success_entrypoint')}(self) -> bool:", 1))
    if invariants:
        cls_lines.append(_indent("if not self._check_constraints():\n    return False", 2))
    cls_lines.append(_indent(_render_success(ir), 2))
    cls_lines.append("")

    cls_lines.append(_indent(f"def {_lc('task_info_entrypoint')}(self):", 1))
    if invariants:
        cls_lines.append(_indent("return {**getattr(self, '_final_metrics', {}), 'invariant_violations': sorted(getattr(self, '_robocommons_invariant_violations', ()))}", 2))
    else:
        cls_lines.append(_indent("return getattr(self, '_final_metrics', {})", 2))

    if invariants:
        native_invariants = getattr(active_framework(), "invariant_task_methods", None)
        if callable(native_invariants):
            for method in native_invariants():
                cls_lines.append("")
                cls_lines.append(_indent(method, 1))

    # Stubs for the framework base's abstract methods. They are appended last,
    # so skip any name already emitted or the stub would shadow the real method.
    _emitted = set(re.findall(r"^\s{4}def\s+(\w+)\s*\(", "\n".join(cls_lines),
                              re.M))
    for _stub in _required_task_methods():
        _m = re.search(r"def\s+(\w+)\s*\(", _stub)
        if _m and _m.group(1) in _emitted:
            continue
        cls_lines.append("")
        cls_lines.append(_indent(_stub, 1))

    # Drop the verb lane's is_on import when nothing uses it.
    support_import = "from robocommons.core.placement_ops import is_on"
    if _placement_style() != "measured_raw" and support_import in imports:
        try:
            uses_support = any(isinstance(node, ast.Name) and node.id == "is_on"
                               for node in ast.walk(ast.parse("\n".join(cls_lines))))
        except SyntaxError:
            uses_support = True  # The ordinary syntax guard owns this failure.
        if not uses_support:
            imports.remove(support_import)
            parts[imports_part] = "\n".join(imports)
    parts.append("\n".join(cls_lines) + "\n")
    code = "\n".join(parts)
    task_code = code
    # Companions must meet the same syntax and import checks as the task.
    comp = _companions(class_name)
    if comp:
        code = code + "\n" + comp
        if validate:
            try:
                ast.parse(code)
            except SyntaxError as exc:
                raise CompileError(
                    f"emit_companions produced unparseable code at line "
                    f"{exc.lineno}: {exc.msg}") from exc

    if validate:
        from robocommons.validation.codegen_guards import scan_generator_imports
        generator_imports = scan_generator_imports(code)
        if generator_imports:
            details = "; ".join(f"{f.rule} at line {f.line}: {f.message}"
                                for f in generator_imports)
            raise CompileError(
                "IR scaffold requires the generator runtime; use the native-authoring "
                "fallback with host APIs and installed dependencies. " + details)
        _enforce_postcondition(task_code, ir)

    return CompiledTask(
        code=code,
        task_name=ir.plan.task_name,
        class_name=class_name,
        preset_path=ir.preset_path or "",
        module_imports=imports,
        ep_meta=ep_meta,
    )


# ── The harness version stamp ────────────────────────────────────────────────


def harness_git_sha() -> str:
    """Short git SHA of the checkout this module is in, cached. 'unknown' when
    git fails, so a sandbox without git can still emit."""
    global _HARNESS_SHA
    if _HARNESS_SHA is None:
        try:
            import pathlib
            import subprocess
            _HARNESS_SHA = subprocess.run(
                ["git", "rev-parse", "--short", "HEAD"],
                cwd=pathlib.Path(__file__).resolve().parent,
                capture_output=True, text=True, timeout=5,
            ).stdout.strip() or "unknown"
        except Exception:
            _HARNESS_SHA = "unknown"
    return _HARNESS_SHA


_HARNESS_SHA = None


# ── Public names ─────────────────────────────────────────────────────────────


__all__ = ["CompileError", "CompiledTask", "emit_class"]
