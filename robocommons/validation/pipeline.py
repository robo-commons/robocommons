"""The six deterministic validation phases every authored task must pass.

This module holds one check function per phase. ``run_validation_pipeline``
(defined in ``runner.py``, re-exported here) runs them in order through the
``_PHASE_CHECKS`` table and stops at the first failure. The checks are the
same whatever framework or provider authored the task. Lifecycle methods are
named by role, not literally: the active descriptor supplies the names
(``lifecycle_entrypoints()`` in ``robocommons/core/framework.py``, read by
``success_entrypoint()`` / ``stage_check_prefix()`` in
``robocommons/validation/success_traceability.py``). The authoring model can
read module docstrings through the inspect tool, so keep framework nouns and
method literals out of this one.

Flow:

    Author → validation (6 phases, deterministic)
                 │
                 ▼  first phase failure
            return typed evidence to the resumed author session
                 │
                 ▼  all phases pass
            ValidationOutcome(ok=True, ...) → commit

Phases
======

| # | id              | check |
|---|-----------------|-------|
| 1 | compile         | code parses; no forbidden patterns or AST guard findings |
| 2 | instantiate     | cls(...) constructs and resets; asset counts match |
| 3 | runtime_reset   | the reset entrypoint succeeds (reuses a passing phase 2 probe) |
| 4 | constraints     | geometric audit of the reset state; robot reach |
| 5 | success_check   | the success entrypoint is True at goal and holds; falsification |
| 6 | randomization   | seeds A, B, A vary and reproduce; success False at t0 |

Phases 2, 3, 5 and 6 run in a sandboxed probe handler. Phases 1 (static
checks) and 4 (a geometric audit of phase 3's payload) run in-process. Phase 6
also runs the phase 4 check on each seeded reset.

Each phase runs once, except that one phase 2 or 3 resource-limit failure
per run is retried with doubled limits; recovery happens in the author
session.

Telemetry
=========

``runner.py`` logs one line per phase and one per run:

  [validation_pipeline] phase=<id> attempt=<n> ok=<bool> elapsed_s=<n>
  [validation_pipeline] outcome ok=<bool> verdict=<verdict> phases_completed=<n> elapsed_s=<n>

Sections, in order:

- Helpers re-exported for the phase checks: names from ``types``,
  ``checks_static`` and ``checks_runtime``.
- Phase 1 to phase 6: one section each, starting with its ``_check_phase*``
  function, then the helpers only that phase uses.
- Snapshot checks shared by several phases: asset counts, initial-state
  integrity, fallen props and the reachability gate.
- The phase table and entry point: ``_PHASE_CHECKS`` and the re-exported
  ``run_validation_pipeline``.
"""
from __future__ import annotations

import ast
from contextlib import suppress
import functools
import logging
import re
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

from robocommons.tools.probing_tools import (
    _run_episode_handler,
    _simulate_goal_state_handler,
    _simulate_initial_state_handler,
)
from robocommons.core.gates.structural_gates import _constant_rng_sites


# ── Helpers re-exported for the phase checks ─────────────────────────────────


logger = logging.getLogger(__name__)


from robocommons.core.session.telemetry import emit_raw as _emit


# Helpers from types / checks_static / checks_runtime are re-exported here for
# the phase checks in this module.
from robocommons.validation.types import (
    ErrorKind,
    PhaseId,
    PhaseResult,
    ValidationOutcome,
    _p5_prop_digest,
    _register_default_hooks,
)


from robocommons.validation.checks_static import (
    _FORBIDDEN_PATTERNS,
    _declared_asset_classes,
    _declared_scene_bindings,
    _recipe_factory_callables,
    _schema_has_cavity_asset,
    _schema_intent_is_containment,
    _schema_intent_text,
    flip_start_error,
    invariant_history_error,
    interaction_endpoint_error,
    interaction_selector_error,
    interaction_witness_targets,
    unbound_articulation_obligation,
    reset_reference_error,
    relative_direction_staging_error,
    semantic_part_axis_error,
    schema_requires_invariant_history,
    schema_requires_tool_history,
    tool_history_error,
)


from robocommons.validation.checks_runtime import (
    _build_physics_instability_directive,
    _build_settle_directive,
    _dependency_import_failure,
    _g3_should_hard_fail,
    _is_physics_instability,
    _is_settle_non_convergence,
    _registry_known_classes,
    _resolve_constructed_classes,
    _resolve_preset_provided_classes,
    _resolve_registered_import_modules,
    _resolve_registered_prop_classes,
    _robot_pose_error,
    _goal_audit_summary,
    _workspace_from_schema,
)


_register_default_hooks()


# ── Phase 1: compile ─────────────────────────────────────────────────────────


def _missing_declared_asset_classes(
    code: str,
    schema: Optional[Dict[str, Any]],
    *,
    declared: Optional[List[str]] = None,
) -> List[str]:
    """Return declared asset class names that are not constructed, fetched, or bound in ``code``."""
    if not isinstance(schema, dict):
        return []
    declared_list = list(declared) if declared is not None else _declared_asset_classes(schema)
    if not declared_list:
        return []
    _tree = ast.parse(code)
    _constructed: set = set()
    _fetched: set = set()
    _called_attrs: set = set()
    _raw_bound: set = set()
    for _n in ast.walk(_tree):
        if not isinstance(_n, ast.Call):
            continue
        _fn_name = (_n.func.id if isinstance(_n.func, ast.Name)
                    else _n.func.attr
                    if isinstance(_n.func, ast.Attribute) else "")
        if _fn_name == "measured_prop_for":
            for _a in _n.args:
                if isinstance(_a, ast.Constant) and isinstance(_a.value, str):
                    _raw_bound.add(_a.value.lower())
        for _a in list(_n.args) + [_kw.value for _kw in _n.keywords]:
            _stack = [(_a, 0)]
            while _stack:
                _e, _d = _stack.pop()
                if isinstance(_e, (ast.List, ast.Tuple)) and _d < 3:
                    _stack.extend((_x, _d + 1) for _x in _e.elts)
                elif isinstance(_e, ast.Constant) and isinstance(_e.value, str):
                    _raw_bound.add(_e.value.lower())
        if isinstance(_n.func, ast.Name):
            _constructed.add(_n.func.id)
        elif isinstance(_n.func, ast.Attribute):
            _called_attrs.add(_n.func.attr)
            if _n.func.attr in ("get_props", "get_prop"):
                for _a in _n.args:
                    if isinstance(_a, ast.Name):
                        _fetched.add(_a.id)
    _covered = _constructed | _fetched | set(_resolve_preset_provided_classes())
    _covered.update(_declared_scene_bindings(schema))
    _all_called = _constructed | _called_attrs
    _covered |= {
        c for c, fn in _recipe_factory_callables(declared_list).items()
        if fn in _all_called
    }
    _reg_known = _registry_known_classes()
    _referenced: set = set()
    _has_preds = bool(schema.get("predicates"))
    if _reg_known and _has_preds:
        _handles = {str(a.get("handle_name", "")).lower(): str(a.get("cls", ""))
                    for a in (schema.get("assets") or [])
                    if isinstance(a, dict) and a.get("handle_name")}
        for _p in (schema.get("predicates") or []):
            if not isinstance(_p, dict):
                continue
            _txt = " ".join(
                [str(_r) for _r in (_p.get("references") or [])]
                + [str(_v) for _v in (_p.get("params") or {}).values()]
            ).lower()
            for _h, _c in _handles.items():
                if _h in _txt:
                    _referenced.add(_c)
    return [c for c in declared_list
            if c not in _covered and c.lower() not in _raw_bound
            and not (_reg_known and _has_preds
                     and c not in _reg_known
                     and c not in _referenced)]


def _check_phase1_compile(
    code: str,
    task_name: str,
    schema: Optional[Dict[str, Any]] = None,
) -> PhaseResult:
    t0 = time.monotonic()
    # Advisory only: code emitted at an older commit of this repo
    # (``# robocommons-emit-sha``) may call removed methods.
    with suppress(Exception):
        import re as _re
        _m = _re.search(r"# robocommons-emit-sha: (\S+)", code)
        if _m and _m.group(1) != "unknown":
            from robocommons.core.compiler.scene_compiler import harness_git_sha
            _now = harness_git_sha()
            if _now != "unknown" and _now != _m.group(1):
                import sys as _sys
                print(f"[validation][skew] task code was emitted at harness "
                      f"{_m.group(1)} but executes at {_now} — a mid-run "
                      f"harness edit can raise AttributeErrors; re-emit if "
                      f"phase2 fails oddly", file=_sys.stderr, flush=True)
    # 1a. ast.parse
    try:
        ast.parse(code)
    except SyntaxError as exc:
        return PhaseResult(
            phase=PhaseId.P1_COMPILE,
            ok=False,
            error_kind=ErrorKind.SYNTAX,
            error=f"SyntaxError: {exc}",
            trace=f"line={exc.lineno} col={exc.offset} msg={exc.msg}",
            elapsed_s=time.monotonic() - t0,
        )
    # Reuse the export writer's checks; never execute candidate or companion code here.
    from tempfile import TemporaryDirectory
    from robocommons.core.task_runtime import write_task_source
    from robocommons.validation.codegen_guards import (
        scan_for_anti_patterns,
        scan_generator_imports,
        format_findings_for_fix_prompt,
    )
    try:
        with TemporaryDirectory(prefix="robocommons-compile-") as scratch:
            root = Path(scratch)
            task_path = root / "task.py"
            write_task_source(task_path, code)
            for path in sorted(root.rglob("*")):
                if path == task_path or not path.is_file() or path.suffix.lower() != ".py":
                    continue
                name = str(path.relative_to(root))
                source = path.read_text(encoding="utf-8")
                try:
                    ast.parse(source, filename=name)
                except SyntaxError as exc:
                    return PhaseResult(
                        phase=PhaseId.P1_COMPILE, ok=False, error_kind=ErrorKind.SYNTAX,
                        error=f"Runtime companion {name}: SyntaxError: {exc}",
                        trace=f"line={exc.lineno} col={exc.offset} msg={exc.msg}",
                        elapsed_s=time.monotonic() - t0,
                    )
                findings = scan_generator_imports(source)
                if findings:
                    return PhaseResult(
                        phase=PhaseId.P1_COMPILE, ok=False,
                        error_kind=ErrorKind.FORBIDDEN_PATTERN,
                        error=f"Runtime companion {name}: generator_runtime_import",
                        trace=format_findings_for_fix_prompt(findings),
                        elapsed_s=time.monotonic() - t0,
                    )
    except (ValueError, TypeError, OSError) as exc:
        return PhaseResult(
            phase=PhaseId.P1_COMPILE, ok=False,
            error_kind=ErrorKind.ENVIRONMENT_ERROR if isinstance(exc, OSError) else ErrorKind.SYNTAX,
            error=f"ROBOCOMMONS_RUNTIME_FILES staging: {type(exc).__name__}: {exc}",
            elapsed_s=time.monotonic() - t0,
        )
    # 1b. forbidden patterns (plain substring match)
    for pat, msg in _FORBIDDEN_PATTERNS:
        if pat in code:
            return PhaseResult(
                phase=PhaseId.P1_COMPILE,
                ok=False,
                error_kind=ErrorKind.FORBIDDEN_PATTERN,
                error=f"forbidden pattern: {pat!r}",
                trace=msg,
                elapsed_s=time.monotonic() - t0,
            )
    # 1c. AST guards (codegen_guards.py) give a precise diagnosis instead of a
    # phase 2 traceback.
    findings = scan_for_anti_patterns(
        code, task_name=task_name,
        preset_provided=_resolve_preset_provided_classes(),
        registered_modules=_resolve_registered_import_modules(),
        constructed=_resolve_constructed_classes(),
        resolved_classes=_resolve_registered_prop_classes(),
        # Empty for a bare asset list, which keeps the unmeasured-conjunct rule off.
        declared_kinds=frozenset(
            str(p.get("kind") or "") for p in (
                list((schema or {}).get("predicates") or [])
                + list((schema or {}).get("invariant_predicates") or []))
            if isinstance(p, dict)),
    )
    if findings:
        return PhaseResult(
            phase=PhaseId.P1_COMPILE,
            ok=False,
            error_kind=ErrorKind.FORBIDDEN_PATTERN,
            error=(
                f"{len(findings)} codegen anti-pattern(s) caught by AST guards: "
                + "; ".join(f"{f.rule}@L{f.line}" for f in findings[:5])
            ),
            trace=format_findings_for_fix_prompt(findings),
            elapsed_s=time.monotonic() - t0,
        )
    _semantic_errors = [error for error in (
        interaction_endpoint_error(schema),
        interaction_selector_error(code, schema, check_code=False),
        invariant_history_error(code, schema),
        flip_start_error(code, schema),
        reset_reference_error(code, schema),
        relative_direction_staging_error(code, schema),
        semantic_part_axis_error(code, schema)) if error]
    if _semantic_errors:
        return PhaseResult(
            phase=PhaseId.P1_COMPILE,
            ok=False,
            error_kind=ErrorKind.ADVERSARIAL_WEAK,
            error=" ".join(_semantic_errors),
            elapsed_s=time.monotonic() - t0,
        )
    # 1c2. A success check anchored on author-chosen geometry passes phase 5 trivially.
    # ROBOCOMMONS_SUCCESS_TRACEABILITY: warn (default, telemetry only) | enforce | off.
    from robocommons.validation.success_traceability import scan_solution_anchored, traceability_mode
    _tmode = traceability_mode()
    if _tmode != "off":
        _tfindings = scan_solution_anchored(code)
        if _tfindings:
            _tmsg = "; ".join(
                f"L{f.line}: {f.detail}" for f in _tfindings[:3])
            _emit(
                f"[validation_pipeline] traceability_{'violation' if _tmode == 'enforce' else 'warning'} "
                f"n={len(_tfindings)} {_tmsg}"
            )
            if _tmode == "enforce":
                return PhaseResult(
                    phase=PhaseId.P1_COMPILE,
                    ok=False,
                    error_kind=ErrorKind.FORBIDDEN_PATTERN,
                    error=(
                        f"{len(_tfindings)} solution-anchored success "
                        f"parameter(s): success must be instruction/"
                        f"manifest-traceable or quantify over free "
                        f"parameters fit at check time"),
                    trace=_tmsg,
                    elapsed_s=time.monotonic() - t0,
                )
    # 1d. class-name presence
    if f"class {task_name}" not in code:
        return PhaseResult(
            phase=PhaseId.P1_COMPILE,
            ok=False,
            error_kind=ErrorKind.SYNTAX,
            error=f"class {task_name!r} not defined in code body",
            elapsed_s=time.monotonic() - t0,
        )
    # 1d2. Every plan asset must be constructed, fetched from the preset, built by
    # its registered factory, or bound by name. A dropped asset would otherwise
    # pass every later gate, since nothing references the missing handle.
    declared = _declared_asset_classes(schema)
    from robocommons.core.framework import active_framework
    # Frameworks with an asset_inventory are checked against the live model in phase 2.
    _runtime_inventory = callable(getattr(active_framework(), "asset_inventory", None))
    if declared and not _runtime_inventory:
        with suppress(SyntaxError):  # step 1a owns syntax errors
            _missing = _missing_declared_asset_classes(code, schema, declared=declared)
            if _missing:
                # Suggest bindable registry/preset classes; scene body names only
                # exist after boot, and the reset-time KeyError lists those.
                _hint = ""
                with suppress(Exception):
                    import difflib
                    from robocommons.validation.checks_runtime import _resolve_preset_provided_classes as _rppc
                    _reg_known = _registry_known_classes()
                    _pool = sorted(set(_reg_known or ()) | set(_rppc() or ()))
                    if _pool:
                        _nm_txt = "; ".join(
                            f"{_m} -> {_v}" for _m, _v in (
                                (_m, difflib.get_close_matches(
                                    _m, _pool, n=3, cutoff=0.4)
                                 or [p for p in _pool
                                     if _m.lower() in p.lower()][:3])
                                for _m in _missing) if _v)
                        if _nm_txt:
                            _hint = (f" Known bindable classes near-matches: "
                                     f"{_nm_txt}.")
                        _hint += f" Registry/preset pool head: {_pool[:12]}."
                return PhaseResult(
                    phase=PhaseId.P1_COMPILE,
                    ok=False,
                    error_kind=ErrorKind.INSTANTIATE_ERROR,
                    error=(
                        # Framework-neutral wording, so it does not steer the fix
                        # toward one framework's idiom.
                        f"plan-declared asset(s) never instantiated: {_missing} — "
                        f"every declared asset must be brought into the task: "
                        f"CONSTRUCTED, FETCHED from the framework scene/preset, or "
                        f"BOUND by name to a composed-scene body (measured tier). A "
                        f"declared asset the code omits silently breaks the task."
                        + _hint
                    ),
                    elapsed_s=time.monotonic() - t0,
                )
    # 1d2b. An explicit --preset must be the scene the code loads. Only adapters
    # that resolve preset files (preset_asset_types: RoboEval) accept --preset.
    _want = str(((schema or {}).get("metadata") or {}).get("preset_override") or "")
    _fw_p = active_framework()
    if _want and callable(getattr(_fw_p, "preset_asset_types", None)):
        # The file the task class boots: the last path string (source order) in
        # its _PRESET_PATH assignment, following one module-level name.
        import re as _re_suffix  # this function imports re locally further down
        _stem = Path(_want).name.removesuffix(".yaml")
        _loaded = set()
        with suppress(SyntaxError):  # step 1a owns syntax errors
            _tree = ast.parse(code)

            def _assigned(body, name):
                for _n in body:
                    _ts = (_n.targets if isinstance(_n, ast.Assign)
                           else [_n.target] if isinstance(_n, ast.AnnAssign) else [])
                    if _n.__dict__.get("value") is not None and any(
                            isinstance(t, ast.Name) and t.id == name for t in _ts):
                        yield _n.value

            for _cls in (n for n in _tree.body if isinstance(n, ast.ClassDef) and n.name == task_name):
                for _val in list(_assigned(_cls.body, "_PRESET_PATH"))[-1:]:  # the binding Python keeps
                    if isinstance(_val, ast.Name):  # e.g. _PRESET_PATH = STACK_PRESET
                        # its value when the class body runs: the last assignment above it
                        _before = [n for n in _tree.body if n.lineno < _cls.lineno]
                        _val = ([*_assigned(_before, _val.id)] or [_val])[-1]
                    _strs = [c.value for c in sorted(  # source order, not walk order
                        (c for c in ast.walk(_val) if isinstance(c, ast.Constant)
                         and isinstance(c.value, str)
                         and not _re_suffix.fullmatch(r"\.\w+", c.value)),  # e.g. ".yaml"
                        key=lambda c: (c.lineno, c.col_offset))]
                    if _strs:
                        _loaded.add(Path(_strs[-1]).name.removesuffix(".yaml"))
        if _loaded and _stem not in _loaded:
            return PhaseResult(
                phase=PhaseId.P1_COMPILE,
                ok=False,
                error_kind=ErrorKind.INSTANTIATE_ERROR,
                error=(f"the user chose preset {_want!r} with --preset, but the task code loads "
                       f"{sorted(_loaded)}; set _PRESET_PATH = PRESETS_PATH / '{_stem}.yaml'."),
                elapsed_s=time.monotonic() - t0,
            )
    # 1d3. A donor asset (unregistered class with an xml_path) enters the scene only
    # through the code's donor_sources pair. Without it phase 2 dies with an opaque
    # KeyError, so name the missing pair here. Fail-open.
    try:
        from robocommons.core.compiler.spec_builder import _registry_info
        _donors = []
        for _a in ((schema or {}).get("assets") or []):
            if not isinstance(_a, dict):
                continue
            _xp = str((_a.get("properties") or {}).get("xml_path")
                      or _a.get("xml_path") or "")
            _c = str(_a.get("cls") or _a.get("class") or "")
            if _xp and _c and _registry_info(_c) is None:
                _donors.append((_c, _xp))
        _viol = []
        if _donors:
            _sp_words: set = set()
            with suppress(SyntaxError):  # step 1a owns syntax errors
                for _n in ast.walk(ast.parse(code)):
                    if not isinstance(_n, ast.Call):
                        continue
                    for _kw in _n.keywords:
                        if _kw.arg != "scene_props":
                            continue
                        for _e in ast.walk(_kw.value):
                            if (isinstance(_e, ast.Constant)
                                    and isinstance(_e.value, str)):
                                _sp_words.add(_e.value.lower())
            for _c, _xp in _donors:
                if _xp in code:
                    continue  # the pair is in the code
                _mis = (" — and it is mis-filed under scene_props= (the "
                        "framework scene owns no such body)"
                        if _c.lower() in _sp_words else "")
                _viol.append(f"({_c!r}, {_xp!r}){_mis}")
    except Exception:
        _viol = []
    if _viol:
        return PhaseResult(
            phase=PhaseId.P1_COMPILE,
            ok=False,
            error_kind=ErrorKind.INSTANTIATE_ERROR,
            error=(
                "plan donor asset(s) not composed by the code: "
                + "; ".join(_viol)
            ),
            trace=(
                "Each (class, xml_path) pair must appear verbatim in the "
                "donor_sources=(...) tuple of the build_preset_env_kwargs / "
                "build_scaffold_env_kwargs call (_robocommons_scene) so the boot "
                "attaches its MJCF into the composed scene; a donor is never "
                "a scene_props entry — without the pair the composed model "
                "has no body of that name and reset raises KeyError."
            ),
            elapsed_s=time.monotonic() - t0,
        )
    # 1d4. Every .xml literal must be a manifest or schema xml_path, or a generated
    # asset; catches stale paths from earlier drafts. Matches whole path segments,
    # so 'cube.xml' never matches 'unique_colored_cube.xml'. Fail-open.
    viol: list = []
    try:
        import yaml as _yaml
        from robocommons.domains import DomainRegistry as _DR
        try:
            _active = _DR.get_active()
        except Exception:
            _active = None
        _mf = getattr(_active, "domain_root", None)
        _mf = (_mf / "manifest.yaml") if _mf else None
        _decl: dict = {}
        if _mf is not None and _mf.is_file():
            for _a in (_yaml.safe_load(_mf.read_text()) or {}).get(
                    "assets") or []:
                if isinstance(_a, dict) and _a.get("xml_path"):
                    _decl[str(_a["xml_path"])] = str(
                        _a.get("class") or _a.get("cls") or "?")
        _sch_paths = set()
        for _a in ((schema or {}).get("assets") or []):
            if isinstance(_a, dict):
                _xp = str((_a.get("properties") or {}).get("xml_path")
                          or _a.get("xml_path") or "")
                if _xp:
                    _sch_paths.add(_xp)
        if _decl:
            _allowed = set(_decl) | _sch_paths

            def _ok_path(cand: str) -> bool:
                # Absolute paths are machine-local; reject them before the
                # suffix/substring checks below, which would accept them.
                if os.path.isabs(cand) or cand.startswith("/"):
                    return False
                if "results/generated_assets" in cand:
                    return True  # session-generated donors (glyph cubes)
                return any(cand == a or cand.endswith("/" + a)
                           for a in _allowed)

            for _n in ast.walk(ast.parse(code)):
                if (isinstance(_n, ast.Constant)
                        and isinstance(_n.value, str)
                        and _n.value.endswith(".xml")
                        and not _ok_path(_n.value)):
                    viol.append(_n.value)
    except Exception:
        viol = []
    if viol:
        _decl_str = "; ".join(f"{c} -> {p}" for p, c in _decl.items())

        def _rel_hint(v: str) -> str:
            """The relative path this literal should have been."""
            _g = v.find("results/generated_assets")
            if _g >= 0:
                return v[_g:]
            _m = [a for a in sorted(_allowed) if v == a or v.endswith("/" + a)]
            return _m[0] if _m else ""

        return PhaseResult(
            phase=PhaseId.P1_COMPILE,
            ok=False,
            error_kind=ErrorKind.INSTANTIATE_ERROR,
            error=(
                "donor xml_path(s) not usable as written: "
                + "; ".join(
                    f"{_v} -> use {_h}" if (_h := _rel_hint(_v)) else _v
                    for _v in sorted(set(viol)))
                + f" — the manifest declares: {_decl_str}"
            ),
            trace=(
                "Use the manifest-declared xml_path verbatim and RELATIVE (a "
                "prior draft or stash may carry a stale or absolute path; an "
                "absolute one only resolves on the machine that authored it). "
                "Generated assets under results/generated_assets/ and "
                "schema-declared xml_paths are also accepted."
            ),
            elapsed_s=time.monotonic() - t0,
        )
    # 1d5. A camera-relative intent ("readable", "left to right") must not be met
    # with a hardcoded world direction; derive it from the live camera instead.
    # With a plan view_dir, literals within 30 deg of it pass. Fail-open.
    _viol5: list = []
    try:
        # The intent may sit in predicate/goal names rather than the instruction;
        # word boundaries keep "reads" from matching "breads".
        import re
        _typed_intent5 = " ".join(
            str((row or {}).get("kind")
                or (row or {}).get("name") or "")
            for _key in ("predicates", "goal_conditions", "novel_relations")
            for row in ((schema or {}).get(_key) or ())
            if isinstance(row, dict)
        )
        txt = " ".join([
            _schema_intent_text(schema), _typed_intent5,
        ]).lower().replace("_", " ")   # reads_dog → "reads dog" for \b
        _label_contracts = []
        for asset in (schema or {}).get("assets", []):
            props = (asset or {}).get("properties") or {}
            if (props.get("required_labels") or props.get("label_assignment")) \
                    and props.get("label_verifier"):
                _label_contracts.append(props)
        _camera_intent5 = bool(re.search(
                r"\breadable\b|\breads\b|facing the camera|"
                r"toward the camera|left[ -]to[ -]right|visible from",
                txt))
        if _label_contracts or _camera_intent5:

            def _vec3(node):
                # Unwrap np.array([...]) / np.asarray([...]).
                if (isinstance(node, ast.Call) and node.args
                        and isinstance(node.func, ast.Attribute)
                        and node.func.attr in ("array", "asarray")):
                    return _vec3(node.args[0])
                if not (isinstance(node, (ast.List, ast.Tuple))
                        and len(node.elts) == 3):
                    return None
                vals = []
                for _e in node.elts:
                    if (isinstance(_e, ast.UnaryOp)
                            and isinstance(_e.op, ast.USub)
                            and isinstance(_e.operand, ast.Constant)
                            and isinstance(_e.operand.value, (int, float))):
                        vals.append(-float(_e.operand.value))
                    elif (isinstance(_e, ast.Constant)
                          and isinstance(_e.value, (int, float))
                          and not isinstance(_e.value, bool)):
                        vals.append(float(_e.value))
                    else:
                        return None
                return vals

            # Horizontal axis names count as world literals; up/down stay exempt
            # because facing down does not depend on the camera.
            _HORIZ_ALIASES = {
                "front": [1.0, 0.0, 0.0], "forward": [1.0, 0.0, 0.0],
                "back": [-1.0, 0.0, 0.0], "backward": [-1.0, 0.0, 0.0],
                "left": [0.0, 1.0, 0.0], "right": [0.0, -1.0, 0.0],
                "+x": [1.0, 0.0, 0.0], "-x": [-1.0, 0.0, 0.0],
                "+y": [0.0, 1.0, 0.0], "-y": [0.0, -1.0, 0.0],
            }

            def _vec3_or_alias(node):
                if (isinstance(node, ast.Constant)
                        and isinstance(node.value, str)):
                    return _HORIZ_ALIASES.get(node.value.strip().lower())
                return _vec3(node)

            tree = ast.parse(code)
            _label_methods5 = {
                str(props[key])
                for props in _label_contracts
                for key in ("label_verifier", "label_orienter")
                if props.get(key)
            }
            # Require the label verifier on the success path only when the task
            # asks for the label to be read or shown.
            if _label_contracts and _camera_intent5:
                from robocommons.validation.authoring_checks.observability_gate import success_result_methods
                _result_methods5 = success_result_methods(tree)
                for contract in _label_contracts:
                    verifier = str(contract["label_verifier"])
                    if verifier not in _result_methods5:
                        _viol5.append(
                            f"asset-declared label verifier {verifier}() "
                            "does not affect the returned success value")
            _lits: list = []  # (label, vec)
            _const_vecs: dict = {}
            for _n in ast.walk(tree):
                if isinstance(_n, ast.Call):
                    method = (_n.func.attr
                                if isinstance(_n.func, ast.Attribute) else "")
                    # Without camera intent only label orient/verify calls are camera-relative.
                    if not (_camera_intent5 or method in _label_methods5):
                        continue
                    for _kw in _n.keywords:
                        if _kw.arg in ("face_dir", "direction",
                                       "face_dir_world"):
                            # Placement `direction=` (place_beside) is in the workspace frame.
                            if (_kw.arg == "direction"
                                    and method not in _label_methods5):
                                continue
                            _v = _vec3_or_alias(_kw.value)
                            _vertical_label5 = (
                                not _camera_intent5 and _v is not None
                                and abs(_v[2]) > 0.99
                                and abs(_v[0]) + abs(_v[1]) < 0.01
                            )
                            if _v is not None and not _vertical_label5:
                                _lits.append((f"{_kw.arg}=", _v))
                            _ref = (_kw.value.id
                                    if isinstance(_kw.value, ast.Name)
                                    else _kw.value.attr
                                    if isinstance(_kw.value, ast.Attribute)
                                    else "")
                            if (_ref in _const_vecs
                                    and not (not _camera_intent5
                                             and abs(_const_vecs[_ref][2]) > 0.99
                                             and abs(_const_vecs[_ref][0])
                                             + abs(_const_vecs[_ref][1]) < 0.01)):
                                _lits.append((_ref, _const_vecs[_ref]))
                elif isinstance(_n, (ast.Assign, ast.AnnAssign)):
                    if _n.value is None:
                        continue
                    _v = _vec3_or_alias(_n.value)
                    if _v is None:
                        continue
                    _targets = (_n.targets if isinstance(_n, ast.Assign)
                                else [_n.target])
                    for _t in _targets:
                        if isinstance(_t, ast.Name):
                            _u = _t.id.upper()
                            if (_u.endswith("_DIR") or _u.endswith("_FRONT")
                                    or "_FACE" in _u):
                                _const_vecs[_t.id] = _v
            if _camera_intent5 and _const_vecs:
                for _n in ast.walk(tree):
                    # Match judge-like names by substring; frameworks name them differently.
                    if (isinstance(_n, (ast.FunctionDef, ast.AsyncFunctionDef))
                            and any(_k in _n.name.lower() for _k in
                                    ("success", "goal", "layout", "check",
                                     "reads", "judge"))):
                        for _m in ast.walk(_n):
                            # module constant (Name) or class constant (Attribute)
                            _id = (_m.id if isinstance(_m, ast.Name)
                                   else _m.attr if isinstance(_m, ast.Attribute)
                                   else None)
                            if _id in _const_vecs:
                                _lits.append((_id, _const_vecs.pop(_id)))
            if _lits:
                _vd = ((schema or {}).get("metadata") or {}).get("view_dir")
                if (isinstance(_vd, (list, tuple)) and len(_vd) == 3):
                    import math as _math

                    def _norm(v):
                        _m = _math.sqrt(sum(x * x for x in v)) or 1.0
                        return [x / _m for x in v]

                    _nvd = _norm([float(x) for x in _vd])
                    cos = _math.cos(_math.radians(30.0))
                    for _lbl, _v in _lits:
                        _dot = sum(a * b for a, b in zip(_norm(_v), _nvd))
                        if _dot < cos:
                            _viol5.append(
                                f"{_lbl}{_v} misaligned with plan view_dir "
                                f"{list(_vd)} (dot={_dot:.2f} < cos 30 deg)")
                else:
                    _viol5 = [f"{_lbl}{_v}" for _lbl, _v in _lits]
    except Exception:
        _viol5 = []
    if _viol5:
        return PhaseResult(
            phase=PhaseId.P1_COMPILE,
            ok=False,
            error_kind=ErrorKind.FORBIDDEN_PATTERN,
            error=(
                "camera-relative semantic contract violation(s): "
                + "; ".join(_viol5)
            ),
            trace=(
                "The intent is camera-relative (readable/left-to-right/"
                "facing the camera): direction must be MEASURED from the "
                "live camera, never a world-frame constant. Measure with "
                "mujoco_camera_state (readable_face_dir / viewer frame), "
                "then derive the direction AT RUNTIME inside the task from "
                "the env's own camera (data.cam_xmat of the observation "
                "camera / the state tool's direction_frames.viewer), so no "
                "constant appears in code — a runtime derivation cannot go "
                "stale when the base or camera moves. For labeled assets, "
                "the success call graph must invoke the verifier stamped in "
                "the schema; phase 5 then proves it true at the goal pose."
            ),
            elapsed_s=time.monotonic() - t0,
        )
    # 1e. run_g3_workspace_gate: a literal placement outside the workspace x/y
    # range is caught here with its line, rather than as an opaque settle/reset
    # failure in phase 2.
    from robocommons.core.gates import run_g3_workspace_gate
    from robocommons.validation.geometric_audit import lookup_workspace_from_schema
    x_range, y_range = lookup_workspace_from_schema(schema or {})
    g3ws = run_g3_workspace_gate(code, x_range=x_range, y_range=y_range)
    if not g3ws.ok:
        return PhaseResult(
            phase=PhaseId.P1_COMPILE,
            ok=False,
            error_kind=ErrorKind.GEOMETRIC_BOUNDS,
            error=(
                f"{len(g3ws.metadata.get('violations', []))} off-workspace "
                f"literal placement(s) caught by the workspace pre-gate"
            ),
            trace=g3ws.remedy,
            elapsed_s=time.monotonic() - t0,
        )
    # 1e2. run_g3b_literal_z_gate: Z has no workspace range, so it must be
    # measured (surface top + seat offset). Only literal Z values fail.
    from robocommons.core.gates import run_g3b_literal_z_gate
    g3bz = run_g3b_literal_z_gate(code)
    if not g3bz.ok:
        return PhaseResult(
            phase=PhaseId.P1_COMPILE,
            ok=False,
            error_kind=ErrorKind.GEOMETRIC_BOUNDS,
            error=(
                f"{len(g3bz.metadata.get('violations', []))} hardcoded drop-Z "
                f"placement(s) caught by the literal-Z pre-gate — seat Z on the "
                f"measured surface via place_on/place_inside/stack_on"
            ),
            trace=g3bz.remedy,
            elapsed_s=time.monotonic() - t0,
        )
    # 1f. run_g4_containment_gate: with a measured cavity and a "put inside"
    # intent, placement must use place_inside(); requiring both keeps false
    # positives near zero.
    from robocommons.core.gates import run_g4_containment_gate
    g4 = run_g4_containment_gate(
        code,
        has_cavity_asset=_schema_has_cavity_asset(schema),
        intent_is_containment=_schema_intent_is_containment(schema),
    )
    if not g4.ok:
        return PhaseResult(
            phase=PhaseId.P1_COMPILE,
            ok=False,
            error_kind=ErrorKind.GEOMETRIC_BOUNDS,
            error=(
                f"{len(g4.metadata.get('violations', []))} hand-computed "
                f"placement(s) into a measured cavity caught by the containment "
                f"pre-gate — use item.place_inside(container)"
            ),
            trace=g4.remedy,
            elapsed_s=time.monotonic() - t0,
        )
    return PhaseResult(
        phase=PhaseId.P1_COMPILE, ok=True, error_kind=ErrorKind.UNKNOWN,
        elapsed_s=time.monotonic() - t0,
        raw_probe={"semantic_review_obligations": messages} if (messages := [
            message for message in (interaction_selector_error(code, schema),
                                    tool_history_error(code, schema),
                                    unbound_articulation_obligation(schema)) if message]) else None,
    )


# ── Phase 2: instantiate ─────────────────────────────────────────────────────


def _check_phase2_instantiate(
    code: str, task_name: str, cpu_s: int, wall_s: float,
    task_plan_schema: Optional[Dict[str, Any]] = None,
    *, deadline_monotonic: Optional[float] = None,
) -> PhaseResult:
    # Probe with the same clamped workspace as phase 3, so phase 3 can reuse a
    # passing payload instead of re-booting the sandbox.
    _ws = _workspace_from_schema(task_plan_schema)
    t0 = time.monotonic()
    probe = _simulate_initial_state_handler(
        task_code=code, task_name=task_name,
        cpu_seconds=cpu_s, wall_timeout_seconds=wall_s,
        deadline_monotonic=deadline_monotonic,
        clamp_workspace=_ws,
        interaction_assets=interaction_witness_targets(task_plan_schema),
        scene_bindings=_declared_scene_bindings(task_plan_schema),
    )
    elapsed = time.monotonic() - t0
    if probe.get("ok"):
        binding = probe.get("workspace_binding") or {}
        word = str(binding.get("word") or "").strip()
        intent = _schema_intent_text(task_plan_schema).lower()
        explicit_surface = bool(word and re.search(
            rf"(?<!\w){re.escape(word.lower())}(?!\w)", intent))
        if binding.get("word_mismatch") and explicit_surface:
            return PhaseResult(
                phase=PhaseId.P2_INSTANTIATE, ok=False,
                error_kind=ErrorKind.PLACEMENT_ERROR,
                error=(
                    "workspace semantic mismatch: requested "
                    f"{binding.get('word')!r} but reach-aware co-selection "
                    f"bound {binding.get('body')!r}. Choose a reachable "
                    "surface that preserves the requested meaning, select a "
                    "compatible preset, or decline; do not relabel another "
                    "fixture to make validation pass."
                ),
                elapsed_s=elapsed, raw_probe=probe,
            )
        cardinality_error = _asset_cardinality_error(
            probe, task_plan_schema or {})
        if cardinality_error:
            return PhaseResult(
                phase=PhaseId.P2_INSTANTIATE, ok=False,
                error_kind=ErrorKind.INSTANTIATE_ERROR,
                error=cardinality_error,
                elapsed_s=elapsed, raw_probe=probe,
            )
        integrity_error = _initial_integrity_error(probe, task_plan_schema)
        if integrity_error:
            return PhaseResult(
                phase=PhaseId.P2_INSTANTIATE, ok=False,
                error_kind=ErrorKind.PLACEMENT_ERROR, error=integrity_error,
                elapsed_s=elapsed, raw_probe=probe,
            )
        return PhaseResult(
            phase=PhaseId.P2_INSTANTIATE, ok=True, error_kind=ErrorKind.UNKNOWN,
            elapsed_s=elapsed, raw_probe=probe,
        )
    phase_str = (probe.get("phase") or "").lower()
    # A settle non-convergence names the unstable prop, so report it as a placement error.
    if "reset" in phase_str and _is_settle_non_convergence(probe):
        return PhaseResult(
            phase=PhaseId.P2_INSTANTIATE, ok=False,
            error_kind=ErrorKind.PLACEMENT_ERROR,
            error=_build_settle_directive(probe),
            trace=probe.get("trace") or "",
            elapsed_s=elapsed, raw_probe=probe,
        )
    # A MuJoCo NaN/Inf blow-up (mjWARN_BADQACC) is a scene problem, not a code bug.
    if _is_physics_instability(probe):
        _emit(f"[validation_pipeline] physics_instability reclassified "
              f"phase=phase2 from={phase_str!r}")
        return PhaseResult(
            phase=PhaseId.P2_INSTANTIATE, ok=False,
            error_kind=ErrorKind.PHYSICS_INSTABILITY,
            error=_build_physics_instability_directive(probe),
            trace=probe.get("trace") or "",
            elapsed_s=elapsed, raw_probe=probe,
        )
    # A missing third-party dependency is an environment problem the code cannot fix.
    _missing = _dependency_import_failure(probe)
    if _missing is not None:
        # Unless the draft imported another framework's stack: that is a code
        # defect, so check it before the environment verdict.
        tr = str(probe.get("trace") or "")
        try:
            from robocommons.core.framework import active_framework
            _fw_name = type(active_framework()).__name__.lower()
        except Exception:
            _fw_name = ""
        _foreign = _cross_framework_root(tr, _fw_name)
        if _foreign:
            return PhaseResult(
                phase=PhaseId.P2_INSTANTIATE, ok=False,
                error_kind=ErrorKind.FORBIDDEN_PATTERN,
                error=(
                    f"cross-framework import: the draft imports the "
                    f"'{_foreign}' stack, but this lane runs a different "
                    f"framework (missing dep '{_missing}' belongs to that "
                    f"other stack, so it can never load here). Rewrite the "
                    f"task against THIS lane's base class and helpers from "
                    f"the injected facts — never import another framework's "
                    f"env/prop classes to reach a convenience API."
                ),
                trace=tr, elapsed_s=elapsed, raw_probe=probe,
            )
        _emit(f"[validation_pipeline] environment_error phase=phase2 "
              f"missing_dependency={_missing}")
        from robocommons.core.framework import framework_name as _fw_name
        return PhaseResult(
            phase=PhaseId.P2_INSTANTIATE, ok=False,
            error_kind=ErrorKind.ENVIRONMENT_ERROR,
            error=(
                f"Sandbox interpreter is missing third-party dependency "
                f"'{_missing}'. This is NOT a task-code defect — point "
                f"ROBOCOMMONS_SANDBOX_PYTHON at the provisioned {_fw_name()} "
                f"env (or `pip install {_missing.split('.')[0]}`). Code-fix loop skipped."
            ),
            trace=probe.get("trace") or "",
            elapsed_s=elapsed, raw_probe=probe,
        )
    # Resource limits first, matched exactly on the sandbox's tagged kind (free-text
    # errors may say 'timeout'); no code edit fixes them, so they skip the fix loop.
    _rk = str(probe.get("error_kind") or probe.get("kind") or "").lower()
    if _rk in ("cpu_limit", "timeout", "wall_timeout", "oom", "memory"):
        kind = ErrorKind.PHASE_TIMEOUT
    elif "compile" in phase_str:
        kind = ErrorKind.SYNTAX
    elif "lookup" in phase_str:
        kind = ErrorKind.API_SIGNATURE
    elif "instantiate" in phase_str:
        kind = ErrorKind.INSTANTIATE_ERROR
    elif "reset" in phase_str:
        kind = ErrorKind.RUNTIME_ERROR
    else:
        kind = ErrorKind.UNKNOWN
    return PhaseResult(
        phase=PhaseId.P2_INSTANTIATE, ok=False, error_kind=kind,
        error=(
            f"sandbox resource limit ({_rk}) during instantiate — NOT a "
            f"task-code defect; no code edit or replan changes the compute "
            f"budget (raise --cpu-seconds or lighten the scene/census)"
            if kind is ErrorKind.PHASE_TIMEOUT
            else probe.get("error") or f"probe failed at {phase_str}"
        ),
        trace=probe.get("trace") or "",
        elapsed_s=elapsed, raw_probe=probe,
    )


@functools.lru_cache(maxsize=1)
def _registered_module_roots() -> tuple:
    """(module_root, owner_name) pairs from every registered descriptor's ``project_namespaces()``.

    Excludes the shared ``robocommons`` root. A descriptor that fails to load
    contributes nothing. Cached."""
    import importlib
    from robocommons.core.framework import _NAMED_DESCRIPTORS
    pairs = []
    for owner, spec in _NAMED_DESCRIPTORS.items():
        try:
            mod, _, cls = spec.partition(":")
            fw = getattr(importlib.import_module(mod), cls)()
            fn = getattr(fw, "project_namespaces", None)
            ns = fn() if callable(fn) else ()
        except Exception:
            continue
        pairs.extend((r, owner) for r in (ns or ()) if r != "robocommons")
    return tuple(pairs)


def _cross_framework_root(trace: str, framework_name: str):
    """Another framework's module root if ``trace`` imports through it, else None.

    A hit means the draft was written for the wrong framework. None also when
    ``trace`` or ``framework_name`` is empty."""
    if not trace or not framework_name:
        return None
    for root, owner in _registered_module_roots():
        if f"/{root}/" in trace and owner not in framework_name:
            return root
    return None


# ── Phase 3: runtime reset ───────────────────────────────────────────────────


def _check_phase3_runtime_reset(
    code: str, task_name: str, cpu_s: int, wall_s: float,
    task_plan_schema: Optional[Dict[str, Any]] = None,
    prior_probe: Optional[Dict[str, Any]] = None,
    *, deadline_monotonic: Optional[float] = None,
) -> PhaseResult:
    # Phase 2 probes with the same clamped workspace, so a passing phase-2 payload
    # is reused; anything that would fail is re-probed fresh. Phase 4 audits this
    # probe's scene against the same workspace.
    if (isinstance(prior_probe, dict) and prior_probe.get("ok")
            and prior_probe.get("phase") == "reset_complete"):
        _emit("[validation_pipeline] phase3_probe_reused from=phase2")
        return PhaseResult(
            phase=PhaseId.P3_RUNTIME_RESET, ok=True, error_kind=ErrorKind.UNKNOWN,
            elapsed_s=0.0, raw_probe=prior_probe,
        )
    _ws = _workspace_from_schema(task_plan_schema)
    t0 = time.monotonic()
    probe = _simulate_initial_state_handler(
        task_code=code, task_name=task_name,
        cpu_seconds=cpu_s, wall_timeout_seconds=wall_s,
        deadline_monotonic=deadline_monotonic,
        clamp_workspace=_ws,
        interaction_assets=interaction_witness_targets(task_plan_schema),
    )
    elapsed = time.monotonic() - t0
    if probe.get("ok") and probe.get("phase") == "reset_complete":
        return PhaseResult(
            phase=PhaseId.P3_RUNTIME_RESET, ok=True, error_kind=ErrorKind.UNKNOWN,
            elapsed_s=elapsed, raw_probe=probe,
        )
    # A NaN/Inf blow-up is a scene problem, not a code bug.
    if _is_physics_instability(probe):
        _emit("[validation_pipeline] physics_instability reclassified phase=phase3")
        return PhaseResult(
            phase=PhaseId.P3_RUNTIME_RESET, ok=False,
            error_kind=ErrorKind.PHYSICS_INSTABILITY,
            error=_build_physics_instability_directive(probe),
            trace=probe.get("trace") or "",
            elapsed_s=elapsed, raw_probe=probe,
        )
    return PhaseResult(
        phase=PhaseId.P3_RUNTIME_RESET, ok=False,
        error_kind=ErrorKind.RUNTIME_ERROR,
        error=probe.get("error") or "reset did not complete",
        trace=probe.get("trace") or "",
        elapsed_s=elapsed, raw_probe=probe,
    )


# ── Phase 4: constraints ─────────────────────────────────────────────────────


def _check_phase4_constraints(
    code: str,
    task_name: str,
    schema: Dict[str, Any],
    prior_probe: Optional[Dict[str, Any]] = None,
    *,
    require_success_at_goal: bool = False,
) -> PhaseResult:
    """Require complete, settled, mechanically valid initial-state evidence."""
    from robocommons.validation.geometric_audit import run_geometric_audit, resolve_workspace_world
    t0 = time.monotonic()
    if not prior_probe:
        _emit(
            f"[phase4_audit] skipped task={task_name} reason=no_prior_probe"
        )
        return PhaseResult(
            phase=PhaseId.P4_CONSTRAINTS, ok=False,
            error_kind=ErrorKind.RUNTIME_ERROR,
            error="Initial physical snapshot was not measured",
            elapsed_s=time.monotonic() - t0,
        )
    # A table_top-relative workspace is anchored at the measured support surface's world XY.
    mount_error = _robot_pose_error(prior_probe, schema)
    if mount_error:
        return PhaseResult(phase=PhaseId.P4_CONSTRAINTS, ok=False,
            error_kind=ErrorKind.GEOMETRIC_BOUNDS, error=mount_error, raw_probe=prior_probe)
    try:
        x_range, y_range = resolve_workspace_world(schema, prior_probe)
    except ValueError as exc:
        return PhaseResult(phase=PhaseId.P4_CONSTRAINTS, ok=False,
            error_kind=ErrorKind.GEOMETRIC_BOUNDS, error=str(exc), raw_probe=prior_probe)
    result = run_geometric_audit(
        prior_probe,
        workspace_x_range=x_range,
        workspace_y_range=y_range,
        gate_settled=True,
    )
    elapsed = time.monotonic() - t0
    _emit(
        f"[phase4_audit] task={task_name} ok={result.ok} "
        f"{result.violation_summary()} elapsed_s={elapsed:.3f}"
    )
    if result.environment_errors:
        return PhaseResult(
            phase=PhaseId.P4_CONSTRAINTS, ok=False,
            error_kind=ErrorKind.ENVIRONMENT_ERROR,
            error=result.violation_text(), elapsed_s=elapsed, raw_probe=prior_probe,
        )
    # Kept for the outer review.
    _ik_probe = {"robot": prior_probe.get("robot") or {}}
    # frozen_config is captured at the end of super().reset(). If its poses differ
    # from the settled ones, layout ran after the freeze and replays are stale.
    # No freeze_check key means the framework reset never ran: no gate.
    _fz = (prior_probe.get("freeze_check")
           if isinstance(prior_probe, dict) else None) or {}
    if _fz and _fz.get("present") and _fz.get("compliant") is False:
        _emit(
            f"[phase4_freeze_gate] task={task_name} FAILED "
            f"mismatches: {_fz.get('mismatches')}")
        return PhaseResult(
            phase=PhaseId.P4_CONSTRAINTS, ok=False,
            error_kind=ErrorKind.PLACEMENT_ERROR,
            error=(
                "frozen_config poses diverge from the measured "
                "post-placement poses — the framework froze the episode "
                "BEFORE the layout was sampled. Layout placement must run "
                "before super().reset() so freeze_task_config captures the "
                "placed scene: " + "; ".join(_fz.get("mismatches") or [])
            ),
            elapsed_s=elapsed,
            raw_probe={"freeze_check": dict(_fz), **(_ik_probe or {})},
        )
    _gate = _feasibility_gate(PhaseId.P4_CONSTRAINTS, "INITIAL",
                              prior_probe, task_name, elapsed,
                              extra_probe=_ik_probe, schema=schema)
    if _gate is not None:
        return _gate
    if result.ok:
        if require_success_at_goal and prior_probe.get("success_at_initial") is True:
            declared_subgoals: list = []
            if isinstance(schema, dict):
                initial_state = schema.get("initial_state") or {}
                if isinstance(initial_state, dict):
                    ss = initial_state.get("subgoals_satisfied")
                    if isinstance(ss, list):
                        declared_subgoals = list(ss)
            msg = "Initial success must be evaluated False; True is pre-solved and missing/error is unverified"
            if declared_subgoals:
                msg += (
                    f". Note: schema declared subgoals_satisfied={declared_subgoals} "
                    f"but those should be PARTIAL invariants, not full success"
                )
            return PhaseResult(
                phase=PhaseId.P4_CONSTRAINTS, ok=False,
                error_kind=ErrorKind.SUBGOAL_INVARIANT,
                error=msg,
                elapsed_s=elapsed,
                raw_probe=prior_probe,
            )
        return PhaseResult(
            phase=PhaseId.P4_CONSTRAINTS, ok=True,
            error_kind=ErrorKind.UNKNOWN,
            elapsed_s=elapsed,
            raw_probe=_ik_probe,
        )
    # Classify the dominant violation type for ErrorKind routing.
    if result.separation_violations:
        kind = ErrorKind.CSP_COLLISION
    elif result.workspace_violations:
        kind = ErrorKind.GEOMETRIC_BOUNDS
    else:
        kind = ErrorKind.PLACEMENT_ERROR
    return PhaseResult(
        phase=PhaseId.P4_CONSTRAINTS, ok=False,
        error_kind=kind,
        error=result.violation_text(),
        elapsed_s=elapsed,
        raw_probe={
            "audit": {
                "workspace_violations": result.workspace_violations,
                "separation_violations": result.separation_violations,
                "z_sanity_violations": result.z_sanity_violations,
            },
            **(_ik_probe or {}),
        },
    )


# ── Phase 5: success check ───────────────────────────────────────────────────


def _check_phase5_success_check(
    code: str, task_name: str, cpu_s: int, wall_s: float, require_true: bool,
    task_plan_schema: Optional[Dict[str, Any]] = None,
    *, deadline_monotonic: Optional[float] = None,
) -> PhaseResult:
    t0 = time.monotonic()
    # Goal layouts use the manifest workspace too; the full table is wider and
    # dense piles spread out and jam on settle.
    _ws = _workspace_from_schema(task_plan_schema)
    # An intent the IR cannot express has only the success check to carry it,
    # so that check must also fail on a re-scattered goal scene.
    _inexpr = ((((task_plan_schema or {}).get("metadata") or {})
                .get("ir_expressibility") or {})
               .get("expressible", True) is False)
    # Relational goals must also fail after a re-scatter; on_surface/oriented goals
    # may legitimately stay True. SCRAMBLE_RELATIONAL=0 limits this to the case above.
    _relational = any(
        (p or {}).get("kind") in ("stacked_on", "inside", "beside",
                                  "groups_compact", "groups_separated")
        for p in (task_plan_schema or {}).get("predicates") or [])
    from robocommons.core.env import genv as _genv5
    if str(_genv5("SCRAMBLE_RELATIONAL", "1")).strip().lower() in (
            "0", "false", "off"):
        _relational = False
    _must_discriminate = _inexpr or _relational
    # The probe's held stage sets a large free-joint qvel, which a measured
    # is_released reads as still carried. Only checked when the plan declares it.
    _has_released = any(
        (p or {}).get("kind") == "released"
        for p in (task_plan_schema or {}).get("predicates") or [])
    _has_tool_history = schema_requires_tool_history(task_plan_schema)
    _has_invariant_history = schema_requires_invariant_history(task_plan_schema)
    _has_identity_assignment = any(
        isinstance(((asset or {}).get("properties") or {}).get(
            "partition_assignment"), list)
        for asset in (task_plan_schema or {}).get("assets") or []
        if isinstance(asset, dict)
    )
    probe = _simulate_goal_state_handler(
        task_code=code, task_name=task_name,
        cpu_seconds=cpu_s, wall_timeout_seconds=wall_s,
        deadline_monotonic=deadline_monotonic,
        clamp_workspace=_ws,
        intent_must_discriminate=_must_discriminate,
        goal_has_released=_has_released,
        goal_has_tool_history=_has_tool_history,
        goal_has_invariant_history=_has_invariant_history,
        eval_initial=(_has_invariant_history or _has_identity_assignment),
        interaction_assets=interaction_witness_targets(task_plan_schema),
    )
    elapsed = time.monotonic() - t0
    if not probe.get("ok"):
        # Resource limits, goal-layout failures and judge signature errors each get
        # their own kind; PREDICATE_RELATIONALITY is left for a genuine judge exception.
        _pk = str(probe.get("skind") or probe.get("error_kind")
                  or probe.get("error") or "").lower()
        # Only the sandbox's tagged kind marks a resource limit: error text can
        # say "timeout", and "no room to translate" contains "oom".
        _rk = str(probe.get("skind") or probe.get("error_kind") or "").lower()
        _resource = _rk in ("cpu_limit", "timeout", "wall_timeout", "oom", "memory")
        _placement = ("placementsampling" in _pk
                      or "collision-free pose" in _pk
                      # an exception while staging the goal layout is a placement defect
                      or str(probe.get("phase") or "") == "set_goal")
        # The judge takes no arguments in every framework.
        _err_blob = f"{probe.get('error') or ''}\n{probe.get('trace') or ''}"
        _api_sig = ("TypeError" in _err_blob
                    and ("positional argument" in _err_blob
                         or "argument" in _err_blob and "missing" in _err_blob))
        _kind = (ErrorKind.PHASE_TIMEOUT if _resource
                 else ErrorKind.PLACEMENT_ERROR if _placement
                 else ErrorKind.API_SIGNATURE if _api_sig
                 else ErrorKind.PREDICATE_RELATIONALITY)
        return PhaseResult(
            phase=PhaseId.P5_SUCCESS_CHECK, ok=False,
            error_kind=_kind,
            error=(
                f"goal-state probe hit a resource limit ({_pk}): the goal "
                f"simulation exceeded its {cpu_s}s CPU / {wall_s:.0f}s wall budget "
                f"— a heavy articulated / many-geom settle, NOT a predicate bug. "
                f"Raise the probe budget (--cpu-seconds) or lighten the goal scene."
                if _resource else
                probe.get("error") if _placement
                else (probe.get("error")
                      or f"{_succ_name()}() invocation raised")
            ),
            trace=probe.get("trace") or "",
            elapsed_s=elapsed, raw_probe=probe,
        )
    if require_true and probe.get("success_at_goal") is not True:
        # No goal hook fired, so the probe judged the initial layout; the hook is the defect.
        if probe.get("goal_hook_called") is False:
            return PhaseResult(
                phase=PhaseId.P5_SUCCESS_CHECK, ok=False,
                error_kind=ErrorKind.PREDICATE_FALSE,
                error=(
                    "goal_hook_missing: no goal-staging hook fired — the reset "
                    "entrypoint has no 'stage' parameter and neither "
                    "_set_goal_state nor _place_goal_layout exists, so the "
                    "probe judged the INITIAL layout, not the goal. Restore "
                    "the goal hook (reset(stage='goal') realizing the goal "
                    "layout, or keep the compiler's _place_goal_layout) — do "
                    "NOT rewrite the success predicate."
                ),
                trace=_p5_prop_digest(probe),
                elapsed_s=elapsed, raw_probe=probe,
            )
        return PhaseResult(
            phase=PhaseId.P5_SUCCESS_CHECK, ok=False,
            error_kind=ErrorKind.PREDICATE_FALSE,
            error=_p5_predicate_false_error(probe, code),
            trace=_p5_prop_digest(probe),
            elapsed_s=elapsed, raw_probe=probe,
        )

    hold = probe.get("goal_hold") or {}
    try:
        import math
        from robocommons.core.env import genv
        required_hold = float(genv("GOAL_HOLD_SECONDS", "1.0"))
        measured_hold = float(hold.get("sim_duration_s", 0.0))
        hold_complete = (math.isfinite(required_hold) and required_hold > 0
                         and math.isfinite(measured_hold)
                         and measured_hold + 1e-6 >= required_hold)
    except (TypeError, ValueError):
        hold_complete = False
    if require_true and (hold.get("ok") is not True or not hold.get("samples") or not hold_complete):
        return PhaseResult(phase=PhaseId.P5_SUCCESS_CHECK, ok=False,
            error_kind=ErrorKind.PLACEMENT_ERROR,
            error="Goal hold was not verified: " + str(hold.get("error") or "missing timed native physics evidence"),
            elapsed_s=elapsed, raw_probe=probe)

    _identity_mismatches = _identity_assignment_mismatches(
        probe, task_plan_schema)
    if _identity_mismatches:
        return PhaseResult(
            phase=PhaseId.P5_SUCCESS_CHECK, ok=False,
            error_kind=ErrorKind.ADVERSARIAL_WEAK,
            error=("runtime identity disagrees with task schema: "
                   + "; ".join(_identity_mismatches)
                   + ". Align constructed instance identities, predicate "
                     "references, and partition_assignment before retrying."),
            trace=_p5_prop_digest(probe),
            elapsed_s=elapsed, raw_probe=probe,
        )

    _anchor_mismatches = _goal_anchor_motion_mismatches(
        probe, task_plan_schema)
    if _anchor_mismatches:
        return PhaseResult(
            phase=PhaseId.P5_SUCCESS_CHECK, ok=False,
            error_kind=ErrorKind.ADVERSARIAL_WEAK,
            error=("goal staging moved relation anchor(s): "
                   + "; ".join(_anchor_mismatches)
                   + ". Transform the current episode by moving only goal "
                     "subjects; preserve anchors and distractors."),
            trace=_p5_prop_digest(probe),
            elapsed_s=elapsed, raw_probe=probe,
        )

    if _has_tool_history:
        _history = probe.get("tool_history_probe") or {}
        if not _history.get("ran"):
            return PhaseResult(
                phase=PhaseId.P5_SUCCESS_CHECK, ok=False,
                error_kind=ErrorKind.ADVERSARIAL_WEAK,
                error=("tool-use history could not be falsified on the exact "
                       "goal physics: " + str(_history.get("error") or
                                               "probe returned no evidence")),
                elapsed_s=elapsed, raw_probe=probe,
            )
        if _history.get("success_without_history") is True:
            return PhaseResult(
                phase=PhaseId.P5_SUCCESS_CHECK, ok=False,
                error_kind=ErrorKind.ADVERSARIAL_WEAK,
                error=("tool-use predicate accepted the exact goal after "
                       "episode history was cleared; it judges only the "
                       "endpoint, not which tool caused it"),
                elapsed_s=elapsed, raw_probe=probe,
            )

    if _has_invariant_history:
        _history = probe.get("invariant_history_probe") or {}
        if not _history.get("ran"):
            return PhaseResult(
                phase=PhaseId.P5_SUCCESS_CHECK, ok=False,
                error_kind=ErrorKind.ADVERSARIAL_WEAK,
                error=("episode invariants could not be tested on the exact "
                       "goal physics: " + str(_history.get("error") or
                                                "probe returned no evidence")),
                elapsed_s=elapsed, raw_probe=probe,
            )
        if (_history.get("constraints_at_initial") is not True
                or _history.get("constraints_at_goal") is not True):
            return PhaseResult(
                phase=PhaseId.P5_SUCCESS_CHECK, ok=False,
                error_kind=ErrorKind.ADVERSARIAL_WEAK,
                error=("episode constraints are not true at both authored "
                       "endpoints; fix initial/goal staging or the measured "
                       "constraint checks"),
                elapsed_s=elapsed, raw_probe=probe,
            )
        if _history.get("latches_cleared_by_goal"):
            return PhaseResult(
                phase=PhaseId.P5_SUCCESS_CHECK, ok=False,
                error_kind=ErrorKind.ADVERSARIAL_WEAK,
                error=("goal staging cleared episode-invariant history "
                       f"{_history['latches_cleared_by_goal']}; stage='goal' "
                       "must transform the current episode, not reset it. "
                       "Clear violation latches only in the real initial "
                       "reset, never in the synthetic goal branch."),
                elapsed_s=elapsed, raw_probe=probe,
            )
        # Field changes alone are diagnostic; only the violate/restore controls fail here.
        if (_history.get("success_during_violation") is True
                or _history.get("success_after_restore") is True):
            return PhaseResult(
                phase=PhaseId.P5_SUCCESS_CHECK, ok=False,
                error_kind=ErrorKind.ADVERSARIAL_WEAK,
                error=("episode invariant accepted a violate-then-restore "
                       "control; latch the constraint failure permanently "
                       "for the current episode and require that latch in "
                       "success"),
                elapsed_s=elapsed, raw_probe=probe,
            )
    # Scramble gate: when required, the judge must reject the re-scattered goal
    # scene, or the requested arrangement was never encoded.
    _scr = probe.get("scramble_probe") or {}
    if _scr.get("ran") and _scr.get("success_after_scramble") is True:
        return PhaseResult(
            phase=PhaseId.P5_SUCCESS_CHECK, ok=False,
            error_kind=ErrorKind.PREDICATE_RELATIONALITY,
            error=(
                f"success predicate is state-blind: {_succ_name()}() stayed "
                f"True after perturbing {_scr.get('n_scrambled')} goal props on "
                f"EVERY testable dimension (stages={_scr.get('stages')} — "
                "position re-scatter, orientation re-yaw, and non-robot "
                "articulated joints randomized where present). "
                + ("This intent was declared inexpressible-as-measured, so "
                   "its semantics exist ONLY in your success predicate — "
                   "surface/containment/released conditions alone cannot "
                   "encode it. "
                   if _inexpr else
                   "This goal constrains RELATIVE prop geometry (stack/"
                   "containment/adjacency/clustering) — a re-scattered scene "
                   "cannot still satisfy it, so a judge that stayed True "
                   "never measured the relation. ")
                + "Add a measured "
                "check on the dimension(s) the intent actually constrains: "
                "pairwise offsets / fit residuals for arrangements, measured "
                "face-orientation checks for label/facing intents, joint-"
                "position reads for articulated states — derived from the "
                "same measured quantities the layout used. Do NOT store "
                "absolute coordinates."
            ),
            trace=_p5_prop_digest(probe),
            elapsed_s=elapsed, raw_probe=probe,
        )

    # Advisory only: a judge that rejects the same arrangement shifted in-workspace
    # is tied to an absolute position, which some instructions do ask for.
    _inv = probe.get("invariance_probe") or {}
    if _inv.get("ran") and _inv.get("success_after_shift") is False:
        _emit(
            f"[phase5_invariance_advisory] task={task_name} judge rejected "
            f"the intact arrangement translated {_inv.get('shift_xy')} m — "
            f"over-anchored to absolute position; advisory only, not gating"
        )

    # run_g3_phase5_gate fails hard when the TaskPlan requires a goal hook (spatial
    # predicates and a goal_state strategy); otherwise it is advisory.
    from robocommons.core.gates import run_g3_phase5_gate
    g3 = run_g3_phase5_gate(
        code=code,
        goal_hook_fired=bool(probe.get("goal_hook_called")),
        success_at_goal=probe.get("success_at_goal"),
    )
    g3_advisory = {
        "ok": g3.ok,
        "reason": g3.reason,
        "metadata": g3.metadata,
    }

    g3_strict = _g3_should_hard_fail(task_plan_schema)
    g3_advisory["strict_mode"] = g3_strict

    if not g3.ok:
        _emit(
            f"[validation_pipeline] g3_{'hard_fail' if g3_strict else 'advisory'} "
            f"phase=phase5 reason={g3.reason!r} "
            f"primitives={g3.metadata.get('primitives')}"
        )
        if g3_strict:
            return PhaseResult(
                phase=PhaseId.P5_SUCCESS_CHECK, ok=False,
                error_kind=ErrorKind.PREDICATE_RELATIONALITY,
                error=(
                    f"Goal-state check failed: {g3.reason}. "
                    f"TaskPlan goal_state.strategy expected the LLM to "
                    f"author goal-state repositioning, but no goal hook "
                    f"fired. Spatial primitives: "
                    f"{g3.metadata.get('primitives')}."
                ),
                trace=f"g3_advisory={g3_advisory}",
                elapsed_s=elapsed,
                raw_probe={**probe, "g3_advisory": g3_advisory},
            )

    # Audit the goal state like phase 4 audits the initial one: every object
    # settled, inside the workspace and z-sane, so a pass is reproducible rather
    # than a momentarily true relation.
    from robocommons.validation.geometric_audit import (
        run_geometric_audit as _run_audit,
        resolve_workspace_world as _ws,
    )
    # A table_top-relative workspace anchors at the surface that best fits the goal placements.
    mount_error = _robot_pose_error(probe, task_plan_schema)
    if mount_error:
        return PhaseResult(phase=PhaseId.P5_SUCCESS_CHECK, ok=False,
            error_kind=ErrorKind.GEOMETRIC_BOUNDS, error=mount_error, raw_probe=probe)
    try:
        gx, gy = _ws(task_plan_schema or {}, probe, props_key="props_at_goal")
    except ValueError as exc:
        return PhaseResult(phase=PhaseId.P5_SUCCESS_CHECK, ok=False,
            error_kind=ErrorKind.GEOMETRIC_BOUNDS, error=str(exc), raw_probe=probe)
    goal_audit = _run_audit(
        probe, workspace_x_range=gx, workspace_y_range=gy,
        props_key="props_at_goal",
    )
    if goal_audit.environment_errors:
        return PhaseResult(
            phase=PhaseId.P5_SUCCESS_CHECK, ok=False,
            error_kind=ErrorKind.ENVIRONMENT_ERROR,
            error=goal_audit.violation_text(), elapsed_s=elapsed, raw_probe=probe,
        )

    def _n_goal_props(p: Dict[str, Any]) -> int:
        props = p.get("props_at_goal") if isinstance(p, dict) else None
        if not isinstance(props, dict):
            return 0
        # Same filter as the audit: props with a footprint.
        return sum(
            1 for s in props.values()
            if isinstance(s, dict) and s.get("footprint_radius") is not None
        )

    _emit(
        f"[phase5_goal_validity] task={task_name} ok={goal_audit.ok} "
        f"{goal_audit.violation_summary()} "
        f"[goal_audit] {_goal_audit_summary(goal_audit, _n_goal_props(probe))}"
    )
    # Only centroid reach gates here; part/grasp/transport evidence goes to the outer review.
    _gate = _feasibility_gate(PhaseId.P5_SUCCESS_CHECK, "GOAL",
                              probe, task_name, elapsed,
                              extra_probe=probe, schema=task_plan_schema)
    if _gate is not None:
        return _gate

    # Never reseat here: validation must judge the authored goal; the author repairs it.

    if not goal_audit.ok:
        # A moving or ejected object is a placement problem, not a wrong predicate.
        kind = (
            ErrorKind.PLACEMENT_ERROR if goal_audit.settled_violations
            else ErrorKind.GEOMETRIC_BOUNDS if goal_audit.workspace_violations
            else ErrorKind.PLACEMENT_ERROR
        )
        return PhaseResult(
            phase=PhaseId.P5_SUCCESS_CHECK, ok=False,
            error_kind=kind,
            error=(
                f"{_succ_name()}() is True but the GOAL state is not a reproducible, "
                "in-workspace, settled scene:\n" + goal_audit.violation_text()
            ),
            elapsed_s=elapsed,
            raw_probe={**probe, "g3_advisory": g3_advisory,
                       "goal_validity": goal_audit.violation_summary()},
        )

    # Fail when goal staging silently relocated a prop by >= 2 footprint radii through
    # settle drift or recovery: the goal scene is then not the authored arrangement.
    # Gap clamps keep the relation and are not gated.
    _HARD_RELOC = ("settle_drift", "recovery_resample", "recovery_center_reseat")
    _reloc = [r for r in (probe.get("placement_relocations") or [])
              if r.get("reason") in _HARD_RELOC
              and float(r.get("delta_m") or 0.0)
              >= 2.0 * float(r.get("footprint_radius") or 0.0) > 0.0]
    if _reloc:
        _digest = "; ".join(
            f"{r['prop']}: {r['reason']} moved {r['delta_m']:.3f}m "
            f"(requested {r['requested_xy']} → landed {r['final_xy']})"
            for r in _reloc[:6]
        )
        _emit(
            f"[phase5_placement_fidelity] task={task_name} "
            f"relocated={len(_reloc)} — {_digest}"
        )
        return PhaseResult(
            phase=PhaseId.P5_SUCCESS_CHECK, ok=False,
            error_kind=ErrorKind.PLACEMENT_ERROR,
            error=(
                f"goal layout infidelity: {len(_reloc)} prop(s) did NOT stay "
                f"where the goal layout placed them — the physics/recovery "
                f"layer silently relocated them, so the shipped goal scene is "
                f"not the authored arrangement. {_digest}. Inspect the recorded "
                f"placement_relocations, native support region and landed poses "
                f"to distinguish placement, settling and recovery causes. Preserve "
                f"the requested relations and separations when choosing a repair."
            ),
            elapsed_s=elapsed,
            raw_probe={**probe, "g3_advisory": g3_advisory},
        )

    # A settled goal prop can sit wedged below its support plane; phase 2 runs
    # the same check on the initial state.
    from robocommons.core.snapshot_integrity import penetration_convictions
    pen = penetration_convictions(probe.get("props_at_goal") or {})
    if pen:
        return PhaseResult(
            phase=PhaseId.P5_SUCCESS_CHECK, ok=False,
            error_kind=ErrorKind.PLACEMENT_ERROR,
            error=(
                "goal snapshot integrity: prop(s) recorded PENETRATING in "
                "the settled goal scene: " + ", ".join(pen)
                + " — a goal seat must rest ON its support plane, never "
                "wedged into or below it. Re-seat the goal op inside the "
                "free-region interior (a 'touching' pair against a "
                "re-oriented reference is order-fragile: re-seat the "
                "reference FIRST, then park the tool beside its final pose)"
            ),
            elapsed_s=elapsed,
            raw_probe={**probe, "g3_advisory": g3_advisory},
        )
    return PhaseResult(
        phase=PhaseId.P5_SUCCESS_CHECK, ok=True, error_kind=ErrorKind.UNKNOWN,
        elapsed_s=elapsed,
        raw_probe={**probe, "g3_advisory": g3_advisory},
    )


def _succ_name() -> str:
    """The active framework's success method name, for phase-5 error text.

    Naming another framework's method in the error leads the model to invent a
    hybrid method name."""
    from robocommons.validation.success_traceability import success_entrypoint
    return success_entrypoint()


def _p5_predicate_false_error(probe, code: str) -> str:
    """The phase-5 error for a False success: the observed False checks, no guessing from source."""
    _fc = probe.get("failed_conditions") or []
    _fc_line = (f"observed False checks: {', '.join(map(str, _fc))}. "
                if _fc else "")
    _rcd = probe.get("raw_check_detail") or {}
    _false_keys = sorted(k for k, v in _rcd.items() if v is False)
    _rcd_line = f"FALSE relation keys: {_false_keys}. " if _false_keys else ""
    return (
        f"{_rcd_line}{_fc_line}"
        f"{_succ_name()}() returned False at the authored goal; "
        f"goal_hook_called={probe.get('goal_hook_called')}. "
        + ("No false check was captured: attribution is missing, not proof of "
           "a placement failure. " if not (_fc or _false_keys) else "")
        + "Read the captured check_observations, state and actual judge dataflow. "
        "An observed False helper may be incidental or in an OR. Distinguish "
        "an unsatisfied endpoint from missing goal-history staging or a wrong "
        "binding before repairing; preserve the requested runtime semantics."
    )


def _identity_assignment_mismatches(
    probe: Dict[str, Any], schema: Optional[Dict[str, Any]],
) -> List[str]:
    """Mismatches between each asset's planned partition_assignment and its live observers."""
    initial = (probe or {}).get("props_at_initial") or {}
    out: List[str] = []

    def _order(item):
        match = re.search(r"\[(\d+)\]$", item[0])
        return int(match.group(1)) if match else -1

    for asset in (schema or {}).get("assets", []):
        if not isinstance(asset, dict):
            continue
        expected = (asset.get("properties") or {}).get(
            "partition_assignment")
        if not isinstance(expected, list) or not expected:
            continue
        rows = sorted(
            ((name, state) for name, state in initial.items()
             if (state or {}).get("class_name") == asset.get("cls")),
            key=_order,
        )
        if len(rows) != len(expected):
            continue
        observers = set.intersection(*(
            set(((state or {}).get("observations") or {}).keys())
            for _, state in rows
        )) if rows else set()
        candidates = []
        for observer in sorted(observers):
            actual = [state["observations"][observer] for _, state in rows]
            if all(value in expected for value in actual):
                candidates.append((observer, actual))
        if candidates and not any(actual == expected for _, actual in candidates):
            observer, actual = candidates[0]
            out.append(
                f"{asset.get('cls')} {observer} observed {actual!r}, "
                f"schema declares {expected!r}")
    return out


def _goal_anchor_motion_mismatches(
    probe: Dict[str, Any], schema: Optional[Dict[str, Any]],
) -> List[str]:
    """Anchor props that moved between initial and goal state (beyond tolerance), as messages.

    Goal staging must move the subjects of a relation, not its anchors."""
    initial = (probe or {}).get("props_at_initial") or {}
    goal = (probe or {}).get("props_at_goal") or {}
    assets = [a for a in (schema or {}).get("assets", [])
              if isinstance(a, dict)]
    if not initial or not goal or not assets:
        return []
    from robocommons.core.compiler.constraint_templates import canon_ref

    def _runtime_name(ref: Any) -> Optional[str]:
        match = re.fullmatch(r"(.+?)_(\d+)", str(ref or ""))
        base, index = (match.group(1), int(match.group(2)) - 1) \
            if match else (str(ref or ""), 0)
        asset = next((a for a in assets if any(
            canon_ref(base) == canon_ref(a.get(key, ""))
            for key in ("cls", "handle_name", "role"))), None)
        if asset is None:
            return None
        rows = sorted(
            (name for name, state in initial.items()
             if (state or {}).get("class_name") == asset.get("cls")),
            key=lambda name: int(re.search(r"\[(\d+)\]$", name).group(1))
            if re.search(r"\[(\d+)\]$", name) else -1,
        )
        return rows[index] if 0 <= index < len(rows) else None

    def _refs(value: Any) -> List[str]:
        if isinstance(value, str):
            return [value]
        if isinstance(value, (list, tuple)):
            return [ref for item in value for ref in _refs(item)]
        return []

    subject_keys = {"prop", "props", "top", "articulated",
                    "subject", "actor", "object", "tool"}
    anchor_keys = {"references", "reference", "target", "bottom",
                   "container", "surface", "anchor", "destination",
                   "below", "support"}
    subjects, anchors = set(), set()
    for pred in (schema or {}).get("predicates", []):
        params = (pred or {}).get("params") or {}
        for key, value in params.items():
            bucket = subjects if key in subject_keys else (
                anchors if key in anchor_keys else None)
            if bucket is None:
                continue
            bucket.update(name for ref in _refs(value)
                          if (name := _runtime_name(ref)))

    out = []
    for name in sorted(anchors - subjects):
        before, after = initial.get(name) or {}, goal.get(name) or {}
        p0 = before.get("position") or before.get("pos")
        p1 = after.get("pos") or after.get("position")
        if not (p0 and p1):
            continue
        delta = sum((float(p1[i]) - float(p0[i])) ** 2
                    for i in range(3)) ** 0.5
        tolerance = max(0.002, 0.25 * float(
            after.get("footprint_radius") or 0.0))
        if delta > tolerance:
            out.append(f"{name} moved {delta:.4f} m (limit {tolerance:.4f} m)")
    return out


# ── Phase 6: randomization ───────────────────────────────────────────────────


def _check_phase6_randomization(
    code: str, task_name: str, cpu_s: int, wall_s: float, max_steps: int,
    schema: Optional[Dict[str, Any]] = None,
    *, deadline_monotonic: Optional[float] = None,
) -> PhaseResult:
    """Phase 6: per-episode randomization and initial-state checks.

    The run_episode probe boots seeds A, B, A and settles the A boot. The gate
    uses the seed verdict (_p6_seed_verdict), success_at_t0 (must be False) and,
    for declared initial_state.subgoals_satisfied, subgoal_at_t0 (must be True).
    success_trajectory is telemetry only.
    """
    t0 = time.monotonic()
    declared_subgoals: list = []
    if isinstance(schema, dict):
        initial_state = schema.get("initial_state") or {}
        if isinstance(initial_state, dict):
            ss = initial_state.get("subgoals_satisfied")
            if isinstance(ss, list):
                declared_subgoals = list(ss)
    _emit(
        f"[randomization][subgoals] declared={declared_subgoals} "
        f"task={task_name}"
    )
    # Subgoals are 0-based predicate indices; the probe checks each by name at t0.
    _subgoal_names: list = []
    if declared_subgoals and isinstance(schema, dict):
        _preds = schema.get("predicates") or []
        for _k in declared_subgoals:
            if isinstance(_k, int) and 0 <= _k < len(_preds):
                _nm = (_preds[_k] or {}).get("name")
                if _nm:
                    _subgoal_names.append(_nm)

    # Same workspace (and so the same robot base) as the phase 3 and 5 probes.
    _ws = _workspace_from_schema(schema)
    # Three boots, so three times the budget.
    probe = _run_episode_handler(
        task_code=code, task_name=task_name,
        clamp_workspace=_ws,
        max_steps=max_steps,
        cpu_seconds=cpu_s * 3,
        wall_timeout_seconds=wall_s * 3,
        deadline_monotonic=deadline_monotonic,
        subgoal_checks=_subgoal_names,
        interaction_assets=interaction_witness_targets(schema),
        scene_bindings=_declared_scene_bindings(schema),
    )
    elapsed = time.monotonic() - t0
    if not probe.get("ok"):
        _skind = str(probe.get("sandbox_kind") or probe.get("error_kind") or "")
        if _skind in ("cpu_limit", "timeout", "wall_timeout", "oom", "memory"):
            return PhaseResult(phase=PhaseId.P6_RANDOMIZATION, ok=False,
                error_kind=ErrorKind.PHASE_TIMEOUT,
                error=f"Seed validation incomplete: sandbox resource limit ({_skind})",
                elapsed_s=elapsed, raw_probe=probe)
        return PhaseResult(
            phase=PhaseId.P6_RANDOMIZATION, ok=False,
            error_kind=ErrorKind.RUNTIME_ERROR,
            error=probe.get("error") or "episode probe raised",
            trace=probe.get("trace") or "",
            elapsed_s=elapsed, raw_probe=probe,
        )
    if failed := _seed_physical_failure(probe, code, task_name, schema, _subgoal_names):
        return failed

    # Full success at t=0 leaves the robot nothing to do, even when some subgoals
    # are declared pre-satisfied.
    if probe.get("success_at_t0") is not False:
        msg = "Initial success must be evaluated False; True is pre-solved and missing/error is unverified"
        if declared_subgoals:
            msg += (
                f". Note: schema declared subgoals_satisfied={declared_subgoals} "
                f"but those should be PARTIAL invariants, not full success"
            )
        return PhaseResult(
            phase=PhaseId.P6_RANDOMIZATION, ok=False,
            error_kind=ErrorKind.SUBGOAL_INVARIANT,
            error=msg,
            elapsed_s=elapsed, raw_probe=probe,
        )
    # Every declared pre-satisfied subgoal must actually hold at t0.
    if _subgoal_names:
        _checks = probe.get("subgoal_at_t0") or {}
        _verified = {_nm: _checks.get(_nm) for _nm in _subgoal_names}
        _unmet = [_nm for _nm in _subgoal_names if _checks.get(_nm) is not True]
        _emit(
            f"[randomization][subgoals] verified_at_t0={_verified} "
            f"unmet={_unmet} task={task_name}"
        )
        if _unmet:
            return PhaseResult(
                phase=PhaseId.P6_RANDOMIZATION, ok=False,
                error_kind=ErrorKind.SUBGOAL_INVARIANT,
                error=(
                    f"declared subgoals_satisfied={declared_subgoals} but these "
                    f"predicates are NOT satisfied at t=0: {_unmet}. The partial-init "
                    f"steer seats a subgoal's props at their goal pose during reset; a "
                    f"declared subgoal False/None at t0 means the seat did not hold "
                    f"(the op lowered for that predicate did not land, or it settled "
                    f"off-target). subgoal_at_t0={_checks}"
                ),
                elapsed_s=elapsed, raw_probe=probe,
            )
    # Randomization verdict; the seed and any soft probe failure are always logged.
    _sp = probe.get("seed_probe") or {}
    if _schema_requires_episode_randomness(schema):
        _sp["require_each"] = True
    _emit(
        f"[randomization][seed_probe] ran={_sp.get('ran')} "
        f"episode_seed={_sp.get('episode_seed')} "
        f"error={_sp.get('error')!r} task={task_name}"
    )
    _seed_fail = _p6_seed_verdict(probe, schema)
    if _seed_fail is not None and _seed_fail.startswith("VARIES failed"):
        # Only a call of the rng resolver means a draw reaches the episode rng; the
        # def alone is always emitted.
        # Substring match, not AST; the emitter writes exactly these forms.
        _has_rng_site = any(site in code for site in _P6_RNG_SITES)
        # Check the rng site first: a task that calls the episode rng but stays
        # frozen is broken plumbing and must stay red, not be demoted to the weaker
        # constant-seed verdict.
        _const = None if _has_rng_site else _constant_rng_sites(ast.parse(code))
        if _const:
            _sp["verdict"] = "constant_rng_frozen"
            _sp["sites"] = [{"function": m, "literal_seed": lit, "lineno": ln}
                            for m, lit, ln in _const]
            _seed_fail = (
                f"VARIES failed: "
                f"{', '.join(f'{m}() calls default_rng({lit})' for m, lit, _ln in _const)}"
                f" with an integer literal — the "
                f"initial state is identical across seeds and the fix is "
                f"one line PER SITE: drop the rng= argument (the placement "
                f"funnel resolves the episode np_random)."
            )
            _emit(f"[randomization][seed_probe] FAILED "
                  f"verdict=constant_rng_frozen task={task_name} — "
                  f"{_seed_fail}")
        elif not _has_rng_site:
            _sp["verdict"] = "deterministic_by_design"
            _emit(
                f"[randomization][seed_probe] FAILED "
                f"verdict=deterministic_by_design task={task_name} — "
                f"{_seed_fail}"
            )
        else:
            # A real rng site can still miss the 0.25*footprint threshold by chance
            # (~20% for one frac=0.5 jitter); one retry with seeds (0,2) cuts that to ~4%.
            _emit(
                f"[randomization][seed_probe] VARIES miss with live rng site "
                f"— retrying once with seed pair (0,2) task={task_name}"
            )
            probe_r = _run_episode_handler(
                task_code=code, task_name=task_name,
                clamp_workspace=_ws,
                max_steps=max_steps,
                cpu_seconds=cpu_s * 3,
                wall_timeout_seconds=wall_s * 3,
                deadline_monotonic=deadline_monotonic,
                subgoal_checks=_subgoal_names,
                p6_seed_b=2,
                interaction_assets=interaction_witness_targets(schema),
                scene_bindings=_declared_scene_bindings(schema),
            )
            if probe_r.get("ok"):
                if failed := _seed_physical_failure(probe_r, code, task_name, schema, _subgoal_names):
                    return failed
                if probe_r.get("success_at_t0") is not False:
                    return PhaseResult(phase=PhaseId.P6_RANDOMIZATION, ok=False,
                        error_kind=ErrorKind.SUBGOAL_INVARIANT,
                        error="Retry initial success was not evaluated False", raw_probe=probe_r)
                unmet = [name for name in _subgoal_names
                         if (probe_r.get("subgoal_at_t0") or {}).get(name) is not True]
                if unmet:
                    return PhaseResult(phase=PhaseId.P6_RANDOMIZATION, ok=False,
                        error_kind=ErrorKind.SUBGOAL_INVARIANT,
                        error=f"Retry declared initial subgoals were not satisfied: {unmet}",
                        raw_probe=probe_r)
                if _schema_requires_episode_randomness(schema):
                    (probe_r.get("seed_probe") or {})["require_each"] = True
                _fail_r = _p6_seed_verdict(probe_r, schema)
                probe = probe_r  # the retry's verdict wins
                _seed_fail = _fail_r
            # If the retry did not run, keep the first verdict. Either way the
            # phase time includes the retry.
            elapsed = time.monotonic() - t0
    if _seed_fail is not None:
        return PhaseResult(
            phase=PhaseId.P6_RANDOMIZATION, ok=False,
            error_kind=ErrorKind.RANDOMIZATION_DETERMINISTIC,
            error=_seed_fail,
            elapsed_s=elapsed, raw_probe=probe,
        )
    return PhaseResult(
        phase=PhaseId.P6_RANDOMIZATION, ok=True, error_kind=ErrorKind.UNKNOWN,
        elapsed_s=elapsed, raw_probe=probe,
    )


# Calls that read the per-episode seeded rng.
_P6_RNG_SITES = ("self._robocommons_rng()", "self.np_random.")


def _schema_requires_episode_randomness(schema: Optional[Dict[str, Any]]) -> bool:
    """True when a predicate, goal or init declaration sets a per-episode resample flag."""
    if not isinstance(schema, dict):
        return False
    rows = list(schema.get("predicates") or []) + list(
        schema.get("goal_conditions") or [])
    rows += list((schema.get("metadata") or {}).get("init_decls") or [])
    return any(
        isinstance(row, dict)
        and any((row.get("params") or {}).get(key) is True for key in (
            "resample_per_episode", "per_episode_resampled", "per_episode",
        ))
        for row in rows
    )


def _p6_seed_verdict(probe: Dict[str, Any], schema=None) -> Optional[str]:
    """Randomization verdict over the seed probe's three boots (seeds A, B, A).

    Returns None on pass, else a message naming the failed property:
      VARIES          some movable moves between A and B by more than a quarter
                      of its footprint radius, or rotates more than 5 deg (a pure
                      yaw draw has zero positional change; two draws land within
                      5 deg with probability ~2.8%).
      VARIES/partial  a declared movable stays put while a declared sibling moves.
      REPRODUCIBLE    the two A boots agree per prop within 1e-3 of its footprint
                      radius and 0.5 deg (physics micro-drift).

    A failed probe is missing evidence, not a pass. Fixture-only tasks skip the
    variation check unless randomness is explicitly required.
    Pose only; articulated joint-state randomization is not judged.
    Add a joint_state capture if such tasks ship.
    """
    sp = probe.get("seed_probe") or {}
    require_each = bool(sp.get("require_each") or _schema_requires_episode_randomness(schema))
    if not sp.get("ran"):
        return ("SEED-PROBE failed: three seeded resets were not measured; "
                f"error={sp.get('error')!r}. Repair the probe/boot and rerun; "
                "missing evidence cannot establish reproducibility or variation.")
    caps = sp.get("captures") or {}
    a1, b, a2 = (caps.get("a1") or {}), (caps.get("b") or {}), (caps.get("a2") or {})
    # Welded fixtures are skipped: their captured name can change with the seed.
    ids = [{n for n, r in cap.items() if not (r or {}).get("welded")} for cap in (a1, b, a2)]
    if not (ids[0] == ids[1] == ids[2]):
        differing = sorted((ids[0] | ids[1] | ids[2]) - (ids[0] & ids[1] & ids[2]))
        return ("SEED-PROBE failed: movable asset identities differ across resets "
                f"({', '.join(differing[:6])}); every declared asset must be captured each time")
    if sp.get("success_at_t0_b") is not False:
        return "NON-TRIVIAL failed: seed B success must be measured False (True is pre-solved; missing/error is unverified)"
    states = sp.get("physical_states") or {}
    if states:
        joints = [states.get(label, {}).get("joint_positions") for label in ("a1", "b", "a2")]
        if any(not isinstance(values, dict) for values in joints):
            return "SEED-PROBE failed: native articulated reset state was not captured"
        if not (set(joints[0]) == set(joints[1]) == set(joints[2])):
            return "SEED-PROBE failed: native articulated joint identities differ across resets"
        import math
        if any(not math.isfinite(float(v)) for values in joints for v in values.values()):
            return "SEED-PROBE failed: nonfinite articulated reset state"
        if any(abs(float(joints[0][name]) - float(joints[2][name])) > 1e-4 for name in joints[0]):
            return "REPRODUCIBLE failed: native articulated state differs at the same seed"
    import math
    for label, capture in (("a1", a1), ("b", b), ("a2", a2)):
        for name, row in capture.items():
            if row.get("welded"):
                continue
            try:
                position, quaternion = row["pos"], row["quat"]
                if (len(position) != 3 or len(quaternion) != 4
                        or not all(math.isfinite(float(v)) for v in [*position, *quaternion])
                        or abs(sum(float(v)**2 for v in quaternion) - 1) > 1e-3):
                    raise ValueError("Invalid pose")
            except (KeyError, TypeError, ValueError):
                return f"SEED-PROBE failed: {label}/{name} has no complete finite position/quaternion"
    common = [
        n for n, r in a1.items()
        if not r.get("welded") and r.get("footprint_radius")
        and n in b and n in a2
    ]
    if not common:
        if require_each or any(
                not row.get("welded") for cap in (a1, b, a2)
                for row in cap.values()):
            return ("SEED-PROBE failed: no common movable with a measured "
                    "footprint across all three resets. Repair the scene census; "
                    "partial or missing captures cannot prove seed variation.")
        _emit("[randomization][seed_probe] no sizable non-welded movables "
              "— pose variation inapplicable (fixture-only task)")
        return None
    unstable = {
        label: [n for n in common if (
            caps[label][n].get("stably_settled") is False
            or caps[label][n].get("on_intended_support") is False
            or caps[label][n].get("sank_from_seat") is True)]
        for label in ("a1", "b", "a2")
    }
    unstable = {label: names for label, names in unstable.items() if names}
    if unstable:
        return (
            "PHYSICAL-SEED failed: randomized initial state contains "
            f"non-settled movable(s) {unstable} — every sampled reset must leave "
            "each movable at physical rest on its intended support, not fallen, "
            "floating, tilted in free space, or still moving."
        )
    import math
    def _d(x, y, n):
        return math.dist(x[n]["pos"], y[n]["pos"])
    def _qd(x, y, n):
        # quaternion angle delta in degrees; 0.0 if either capture lacks a quat
        qa, qb = x[n].get("quat"), y[n].get("quat")
        if not qa or not qb:
            return 0.0
        dot = abs(sum(float(p) * float(q) for p, q in zip(qa, qb)))
        return math.degrees(2.0 * math.acos(min(1.0, dot)))
    seeds = sp.get("seeds") or {}
    bad_rep = [n for n in common
               if _d(a1, a2, n) > 1e-3 * float(a1[n]["footprint_radius"])
               or _qd(a1, a2, n) > 0.5]
    if bad_rep:
        return (
            f"REPRODUCIBLE failed: two boots at the SAME seed "
            f"({seeds.get('a')}) landed prop(s) {bad_rep} at different "
            f"poses — same seed must replay a byte-identical initial "
            f"state (the per-episode seed is the replay handle). A draw is "
            f"reading unseeded global randomness instead of the episode rng."
        )
    # A native fixture may have a free root without being randomized. Exclude
    # bodies verified as observation-only fixtures at all three resets from VARIES.
    from robocommons.core.reachability import observation_reach_scope
    fixed = set(common)
    for label in ("a1", "b", "a2"):
        state = states.get(label) or {}
        exclusions, _ = observation_reach_scope(schema, {
            "props_at_initial": state.get("props") or {},
            "props_at_goal": a1,
            "robot": dict(state.get("robot") or {}),
        }, at_goal=True)
        fixed.intersection_update(name for name, row in exclusions.items()
                                  if row["reason"].startswith("Observation-only scene fixture"))
    sp["variation_exclusions"] = sorted(fixed)
    common = [name for name in common if name not in fixed]
    if not common:
        if require_each:
            return ("VARIES failed: per-episode randomness was explicitly required, "
                    "but no eligible sampled asset remains after verified fixed-fixture scope")
        return None
    def _varied(n):
        return (_d(a1, b, n) > 0.25 * float(a1[n]["footprint_radius"])
                or _qd(a1, b, n) > 5.0)

    def _moved(names):  # measured deltas, so the fix can tell amplitude from rng
        return "; ".join(
            f"{n} moved {_d(a1, b, n) * 1000:.1f} mm / {_qd(a1, b, n):.1f} deg, needs "
            f"> {250 * float(a1[n]['footprint_radius']):.0f} mm or > 5 deg" for n in names)
    # Partial freeze: a declared movable held still while siblings moved; the
    # any-movable rule below would miss it.
    # Partial only; all-frozen looks the same as a deterministic task on
    # pose alone. Upgrade: record declared-minus-drawn props in quiesce_props.
    declared = set(sp.get("declared_movables") or ())
    judged = (common if require_each else
              [n for n in common if a1[n].get("body_id") in declared])
    if judged:
        frozen = [n for n in judged if not _varied(n)]
        if frozen and len(frozen) < len(judged):
            return (
                f"VARIES failed (partial): declared movable(s) {frozen} held "
                f"the SAME pose at seeds {seeds.get('a')} and {seeds.get('b')} "
                f"({_moved(frozen)}) "
                f"while {[n for n in judged if n not in frozen]} re-drew. A "
                f"prop the layout DECLARED movable was filtered out of the "
                f"initial draw — the already-seated filter is goal idempotence "
                f"and must be gated on restage."
            )
    if not any(_varied(n) for n in common):
        frozen = all(_d(a1, b, n) < 1e-6 and _qd(a1, b, n) < 1e-3 for n in common)
        cause = ("the initial state is frozen, not per-episode random. Initial-stage "
                 "draws must come from the episode rng (the emitted self._robocommons_rng() / "
                 "env.np_random), never a constant default_rng(<seed>)." if frozen else
                 "the draws vary but too little to be distinct episodes. Widen the sampled "
                 "range within the free region to at least a quarter of each prop's "
                 "footprint radius, or sample yaw beyond 5 deg.")
        return (
            f"VARIES failed: boots at seeds {seeds.get('a')} and "
            f"{seeds.get('b')} did not produce distinct initial poses for any "
            f"movable ({_moved(common)}) — {cause}"
        )
    return None


def _seed_physical_failure(probe, code, task_name, schema, subgoal_names=()):
    """A failing phase-6 result if any seeded reset fails the physical/inventory checks, else None."""
    if (probe.get("seed_probe") or {}).get("ran") is not True:
        return PhaseResult(phase=PhaseId.P6_RANDOMIZATION, ok=False,
            error_kind=ErrorKind.RUNTIME_ERROR,
            error=_p6_seed_verdict(probe, schema) or "Seed probe did not complete", raw_probe=probe)
    states = (probe.get("seed_probe") or {}).get("physical_states") or {}
    if set(states) != {"a1", "b", "a2"}:
        return PhaseResult(phase=PhaseId.P6_RANDOMIZATION, ok=False,
            error_kind=ErrorKind.RUNTIME_ERROR,
            error="Seed validation requires complete physical snapshots for A, B, A",
            raw_probe=probe)
    for label, state in states.items():
        if state.get("success_at_t0") is not False:
            return PhaseResult(phase=PhaseId.P6_RANDOMIZATION, ok=False,
                error_kind=ErrorKind.SUBGOAL_INVARIANT,
                error=f"Seed {label}: full initial success must be measured False", raw_probe=probe)
        unmet = [name for name in subgoal_names
                 if (state.get("subgoal_at_t0") or {}).get(name) is not True]
        if unmet:
            return PhaseResult(phase=PhaseId.P6_RANDOMIZATION, ok=False,
                error_kind=ErrorKind.SUBGOAL_INVARIANT,
                error=f"Seed {label}: declared initial subgoals were not measured True: {unmet}",
                raw_probe=probe)
        cardinality_error = _asset_cardinality_error(state, schema or {})
        if cardinality_error:
            return PhaseResult(phase=PhaseId.P6_RANDOMIZATION, ok=False,
                error_kind=ErrorKind.INSTANTIATE_ERROR, error=f"Seed {label}: {cardinality_error}", raw_probe=probe)
        integrity_error = _initial_integrity_error(state, schema)
        if integrity_error:
            return PhaseResult(phase=PhaseId.P6_RANDOMIZATION, ok=False,
                error_kind=ErrorKind.PLACEMENT_ERROR,
                error=f"Seed {label}: {integrity_error}", raw_probe=probe)
        checked = _check_phase4_constraints(code, task_name, schema or {}, state)
        if not checked.ok:
            return PhaseResult(phase=PhaseId.P6_RANDOMIZATION, ok=False,
                error_kind=checked.error_kind, error=f"Seed {label}: {checked.error}",
                raw_probe=probe)

    return None


# ── Snapshot checks shared by several phases ─────────────────────────────────


def _asset_cardinality_error(probe: Dict[str, Any], schema: Dict[str, Any]) -> str:
    """An error if a declared scene binding or class count is wrong at runtime, else ''.

    With the framework's asset inventory every declared class is counted;
    without it, only classes that appear among the captured props.
    """
    bindings = _declared_scene_bindings(schema)
    measured = probe.get("scene_asset_bindings") or {}
    for cls, body in bindings.items():
        row = measured.get(cls) if isinstance(measured, dict) else None
        if not (isinstance(row, dict) and row.get("body") == body
                and type(row.get("body_id")) is int and row["body_id"] > 0):
            return f"declared scene asset {cls!r}: body {body!r} missing or unverified in instantiated model"
    expected: Dict[str, int] = {}
    for row in schema.get("assets", ()) if isinstance(schema, dict) else ():
        if isinstance(row, dict) and row.get("cls"):
            cls = str(row["cls"])
            expected[cls] = expected.get(cls, 0) + int(row.get("count") or 1)
    observed: Dict[str, int] = {}
    for row in (probe.get("props") or {}).values():
        if isinstance(row, dict) and row.get("class_name"):
            cls = str(row["class_name"])
            observed[cls] = observed.get(cls, 0) + 1
    from robocommons.core.framework import active_framework
    complete = callable(getattr(active_framework(), "asset_inventory", None))
    if complete:
        inventory = probe.get("asset_inventory")
        if not isinstance(inventory, dict) or any(
                not isinstance(k, str) or type(v) is not int or v < 0
                for k, v in inventory.items()):
            return "complete native asset inventory unavailable or malformed"
        observed = inventory
    mismatches = [
        f"{cls}: expected {count}, observed {observed.get(cls, 0)}"
        for cls, count in expected.items()
        if (complete or cls in observed) and observed.get(cls, 0) != count
    ]
    return ("runtime asset cardinality differs from the task contract: "
            + "; ".join(mismatches)) if mismatches else ""


def _initial_integrity_error(probe, schema):
    """Penetration and cavity-staging errors in the settled initial snapshot, or ''."""
    from robocommons.core.snapshot_integrity import (
        cavity_staging_convictions, penetration_convictions, schema_init_licensed,
    )
    try:
        penetration = penetration_convictions(probe.get("props") or {})
        staging = [message for prop, message in cavity_staging_convictions(probe)
                   if not schema_init_licensed(prop, schema or {})]
    except (TypeError, ValueError, KeyError, IndexError, AttributeError) as exc:
        return f"Initial snapshot integrity could not be measured: {exc}"
    errors = []
    if penetration:
        errors.append(
            "t0 penetration recorded in the settled initial state: "
            + ", ".join(penetration)
            + " — compare requested and realized poses, contact partners and "
            "measured support clearance. Repeated depth or few contacts warrants "
            "an independent native geometry/settling control; it does not alone "
            "distinguish a generated placement error from a collider/runtime defect.")
    return "; ".join(errors + staging)


def _fallen_prop_notes(names, rows) -> str:
    """Notes for props that fell off their support, so the author fixes the seat, not the reach."""
    notes = []
    for name in dict.fromkeys(names):
        row = rows.get(name)
        if not isinstance(row, dict):
            continue
        partners = list((row.get("contacts") or {}).get("partners") or [])
        # "floor" is matched by name; compare against the support's
        # measured top z once rows carry it.
        if (row.get("on_intended_support") is False
                or "fallen_after_reseat" in (row.get("placement_flags") or [])
                or any("floor" in str(p).lower() for p in partners)):
            z = (row.get("pos") or [None] * 3)[2]
            notes.append(
                f" NOTE: {name} is not on its support (z="
                + (f"{float(z):.3f}" if z is not None else "?")
                + f", resting on {partners[:3]}) — it fell; reach is a symptom.")
    return "".join(notes)


def _feasibility_gate(phase, state_word, probe, task_name, elapsed,
                      extra_probe=None, extra_conditions=(), schema=None):
    """Mechanical reachability gate for the initial or goal state.

    Interaction findings (part, grasp, visibility) are advisory evidence for the
    outer review and never change this verdict.
    """
    from robocommons.core.reachability import (
        mechanical_reach_failures, is_interaction_advisory, observation_reach_scope,
    )

    robot = (probe or {}).get("robot") or {}
    exclusions, scope_errors = observation_reach_scope(
        schema, probe or {}, at_goal=phase == PhaseId.P5_SUCCESS_CHECK)
    if exclusions or scope_errors or "reach_exclusions" in robot:
        robot["reach_exclusions"] = exclusions
        robot["reach_scope_errors"] = scope_errors
    _all = list(robot.get("infeasible") or [])
    if (not robot or robot.get("unverified_base") or (robot.get("applicable") is not False
            and robot.get("reachability_mode") not in {"native_centroid", "native_points"})):
        _all.append("unverified_base:" + str(robot.get("reason") or "robot state was not measured"))
    if robot.get("reachability_mode") in {"native_centroid", "native_points"}:
        # Derive from measurements, not a producer's possibly stale rollup.
        _all = [c for c in _all if is_interaction_advisory(c) or not str(c).startswith(
            ("infeasible:", "unverified_centroid:", "infeasible_joint:", "unverified_joint:"))]
        _all += mechanical_reach_failures(
            robot.get("interactables"), centroid_exclusions=exclusions)
    _all += [f"unverified_observation_scope:{name}" for name in scope_errors]
    _all += [c for c in extra_conditions if c not in _all]
    from robocommons.core.articulation_transition import transition_failures
    transition = robot.get("articulation_transition")
    _all += transition_failures(transition)
    advisory = [c for c in _all if is_interaction_advisory(c)]
    _infeasible = [c for c in _all if not is_interaction_advisory(c)]
    _tag = str(phase.value).split("_")[0]
    if advisory:
        probe["interaction_advisories"] = sorted(set(
            list(probe.get("interaction_advisories") or []) + advisory))
        _emit(f"[{_tag}_feasibility_gate] task={task_name} "
              f"OUTER_REVIEW_ONLY {advisory}")
    if not _infeasible:
        return None
    _emit(
        f"[{_tag}_feasibility_gate] task={task_name} FAILED "
        f"conditions: {_infeasible}")
    # Report the measurement that actually failed, not a proxy point.
    rows = {str(row.get("name")): row for row in robot.get("interactables") or []}
    measurements = []
    for condition in _infeasible:
        kind, _, rest = str(condition).partition(":")
        if kind not in {"infeasible", "unverified_centroid", "infeasible_joint", "unverified_joint"}:
            continue
        name, _, target = rest.partition(":")
        row = rows.get(name) or {}
        if kind in {"infeasible_joint", "unverified_joint"}:
            point = next((p for p in row.get("joint_targets", []) if p.get("name") == target), None)
        elif target == "centroid":
            point = row.get("centroid")
        else:  # a named point; never substitute it for a centroid
            point = next((p for p in row.get("points", []) if p.get("name") == target), None)
        measurements.append({"condition": condition, "measurement": point})
    details = " ".join(
        f"{item['condition']}: {item['measurement']}" for item in measurements)
    fallen = _fallen_prop_notes(
        [str(c).split(":")[1] for c in _infeasible if str(c).count(":") >= 2],
        (probe or {}).get("props_at_goal" if phase == PhaseId.P5_SUCCESS_CHECK
                          else "props") or {})
    return PhaseResult(
        phase=phase, ok=False,
        error_kind=ErrorKind.PLACEMENT_ERROR,
        error=(
            f"{state_word} feasibility checks did not pass: " + ", ".join(_infeasible)
            + fallen  # ahead of the long IK dump: feedback is truncated
            + (f" Actual reach measurements: {details}." if details else "")
            + (f" Observation applicability: {scope_errors}." if scope_errors else "")
            + (f" Native articulation travel: {transition}. "
               "A fixed obstruction rejects this candidate setup/travel, not the task. "
               "Preserve task meaning; goal samples and permitted setup parameters remain "
               "revisable. An arm-only contact needs another posture, not automatic relocation. "
               if transition_failures(transition) else "")
            + " Mechanical measurements apply only to the recorded state/configuration. "
              "A horizontal radius, part/grasp result or visual opinion cannot "
              "override it. Missing measurements are unverified, not a pass. "
              "This does not prove global impossibility, part access or a "
              "collision-free motion. Read the native target, solver and "
              "state before choosing an experiment. Preserve "
              "requested fixture/workspace semantics and calibrated fixed "
              "bases/rigs; a default constructor pose is not itself a user "
              "constraint. Change only permitted setup variables and remeasure."
        ),
        elapsed_s=elapsed,
        # The gate's evidence overrides keys in extra_probe.
        raw_probe={**(extra_probe or {}),
                   "failed_conditions": list(dict.fromkeys([
                       *_infeasible, *((extra_probe or {}).get("failed_conditions") or [])])),
                   "reach_measurements": measurements,
                   "robot": robot,
                   "interaction_advisories": sorted(set(probe.get("interaction_advisories") or []))},
    )


# ── The phase table and entry point ──────────────────────────────────────────


# Callers may override entries.
_PHASE_CHECKS = {
    PhaseId.P1_COMPILE: _check_phase1_compile,
    PhaseId.P2_INSTANTIATE: _check_phase2_instantiate,
    PhaseId.P3_RUNTIME_RESET: _check_phase3_runtime_reset,
    PhaseId.P4_CONSTRAINTS: _check_phase4_constraints,
    PhaseId.P5_SUCCESS_CHECK: _check_phase5_success_check,
    PhaseId.P6_RANDOMIZATION: _check_phase6_randomization,
}


# Re-exported from runner.py for the public import path.
from robocommons.validation.runner import run_validation_pipeline


__all__ = [
    "PhaseId",
    "ErrorKind",
    "PhaseResult",
    "ValidationOutcome",
    "run_validation_pipeline",
]
