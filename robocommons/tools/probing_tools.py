"""Probe MCP tools: run a draft task in a sandbox and report what it does.

The authoring agent calls these to check a draft before submitting it; the
orchestrator still validates the result. Claims about the code are checked by
running it, not by reading it. The validation pipeline calls the same handlers.

Tools registered:

| Name | Purpose |
|---|---|
| simulate_initial_state    | Validation phases 1-4 (compile, instantiate, reset, constraints); prop states. |
| simulate_goal_state       | Instantiate, stage the goal and evaluate the success check. |
| run_episode               | Settle through an episode and record success over time. |
| probe_predicate_scenarios | Verdict table of success at initial and goal, plus prop poses at the goal. |

All execution goes through ``robocommons.core.sandbox.run_in_sandbox`` with
CPU-time (RLIMIT_CPU), address-space (RLIMIT_AS, where the OS allows) and
wall-time limits. Agent code never runs in the MCP server's process.

Telemetry: ``[probe] start kind=<name> id=<sid>``, ``[probe] result kind=<name>
id=<sid> ok=<bool> elapsed_s=<n>``. Sandbox emits its own ``[sandbox]`` lines.

Sections, in order: the four probe handlers; reading the task code (inline or
from a path) and swapping in a predicate body; the tool definitions and
``register_probing_tools``; the sandbox scripts the handlers format with the
agent code and run; sampling per-episode initial states, which the
initial-state script calls; telemetry helpers.
"""
from __future__ import annotations

from contextlib import suppress
import json
import logging
import time
import uuid
from pathlib import Path
from typing import Any, Dict, Optional

from robocommons.core.sandbox import SandboxConfig, resolve_sandbox_config, run_in_sandbox
from robocommons.core.tool_registry import ToolDefinition, ToolRegistry


# ── The probe handlers ───────────────────────────────────────────────────────


def _simulate_initial_state_handler(
    task_code: str = "",
    task_name: str = "",
    cpu_seconds: int = 30,
    wall_timeout_seconds: float = 60.0,
    clamp_workspace: Optional[Any] = None,
    task_code_path: str = "",
    interaction_assets=(),
    scene_bindings=None,
    deadline_monotonic: Optional[float] = None,
) -> Dict[str, Any]:
    """Run validation phases 1-4 on the task code in a sandbox.

    ``clamp_workspace`` ((x_lo, x_hi), (y_lo, y_hi)) is installed at construction
    so the initial scatter stays inside the manifest workspace.

    Returns a dict with ``ok``, ``phase`` (where it succeeded or failed), and
    either the prop snapshot or the error trace.
    """
    task_code = _resolve_task_code(task_code, task_code_path)
    pid = _short_id()
    _emit(f"[probe] start kind=simulate_initial_state id={pid} task={task_name} code_chars={len(task_code)}")
    t0 = time.monotonic()

    script = _SIM_INITIAL_STATE_TEMPLATE.format(
        task_code_literal=repr(task_code),
        task_name_literal=repr(task_name),
        clamp_workspace_literal=repr(clamp_workspace),
        interaction_assets_literal=repr(tuple(interaction_assets or ())),
        scene_bindings_literal=repr(dict(scene_bindings or {})),
    )
    # Manifest sandbox config; the cpu/wall kwargs override it per call.
    res = run_in_sandbox(
        script,
        deadline_monotonic=deadline_monotonic,
        config=resolve_sandbox_config(
            "simulate_initial_state",
            overrides=SandboxConfig(
                cpu_seconds=cpu_seconds,
                wall_timeout_seconds=wall_timeout_seconds,
            ),
        ),
    )

    payload = res.payload or {"ok": False, "phase": "no_payload", "error": res.error_kind, "error_kind": res.error_kind, "stderr": res.stderr[-2000:]}
    elapsed = time.monotonic() - t0
    _emit(
        f"[probe] result kind=simulate_initial_state id={pid} "
        f"ok={payload.get('ok')} phase={payload.get('phase')} elapsed_s={elapsed:.3f}"
    )
    payload["_probe_id"] = pid
    payload["_elapsed_s"] = elapsed
    return payload


def _simulate_goal_state_handler(
    task_code: str = "",
    task_name: str = "",
    cpu_seconds: int = 30,
    wall_timeout_seconds: float = 60.0,
    clamp_workspace: Optional[Any] = None,
    intent_must_discriminate: bool = False,
    goal_has_released: bool = False,
    goal_has_tool_history: bool = False,
    goal_has_invariant_history: bool = False,
    eval_initial: bool = False,
    task_code_path: str = "",
    interaction_assets=(),
    deadline_monotonic: Optional[float] = None,
) -> Dict[str, Any]:
    """Stage the goal in a sandbox and check success, for ``_check_phase5_success_check``.

    ``eval_initial=True`` also settles and judges success at the initial state
    first, in the same boot.

    ``clamp_workspace`` is installed before goal staging. The probe never moves
    the resulting goal; it settles and measures it and reports violations.
    """
    task_code = _resolve_task_code(task_code, task_code_path)
    pid = _short_id()
    _emit(
        f"[probe] start kind=simulate_goal_state id={pid} task={task_name} "
        f"clamp_ws={clamp_workspace is not None}"
    )
    t0 = time.monotonic()

    script = _SIM_GOAL_STATE_TEMPLATE.format(
        task_code_literal=repr(task_code),
        task_name_literal=repr(task_name),
        clamp_workspace_literal=repr(clamp_workspace),
        intent_must_discriminate=repr(bool(intent_must_discriminate)),
        goal_has_released=repr(bool(goal_has_released)),
        goal_has_tool_history=repr(bool(goal_has_tool_history)),
        goal_has_invariant_history=repr(bool(goal_has_invariant_history)),
        eval_initial_literal=repr(bool(eval_initial)),
        interaction_assets_literal=repr(tuple(interaction_assets or ())),
    )
    # Manifest-driven sandbox config (see simulate_initial_state above).
    res = run_in_sandbox(
        script,
        deadline_monotonic=deadline_monotonic,
        config=resolve_sandbox_config(
            "simulate_goal_state",
            overrides=SandboxConfig(
                cpu_seconds=cpu_seconds,
                wall_timeout_seconds=wall_timeout_seconds,
            ),
        ),
    )
    payload = res.payload or {"ok": False, "phase": "no_payload", "error": res.error_kind, "error_kind": res.error_kind, "stderr": res.stderr[-2000:]}
    elapsed = time.monotonic() - t0
    _emit(
        f"[probe] result kind=simulate_goal_state id={pid} "
        f"ok={payload.get('ok')} success_at_goal={payload.get('success_at_goal')} "
        f"elapsed_s={elapsed:.3f}"
    )
    payload["_probe_id"] = pid
    payload["_elapsed_s"] = elapsed
    return payload


def _run_episode_handler(
    task_code: str = "",
    task_name: str = "",
    max_steps: int = 100,
    cpu_seconds: int = 60,
    wall_timeout_seconds: float = 120.0,
    clamp_workspace: Optional[Any] = None,
    subgoal_checks: Optional[list] = None,
    task_code_path: str = "",
    p6_seed_b: int = 1,
    interaction_assets=(),
    scene_bindings=None,
    deadline_monotonic: Optional[float] = None,
) -> Dict[str, Any]:
    """Run a settling episode in a sandbox and capture the success trajectory.

    ``clamp_workspace`` ((x_lo, x_hi), (y_lo, y_hi)) is applied at construction so
    the robot base matches the initial and goal probes; None means unbounded."""
    task_code = _resolve_task_code(task_code, task_code_path)
    pid = _short_id()
    _emit(f"[probe] start kind=run_episode id={pid} task={task_name} max_steps={max_steps}")
    t0 = time.monotonic()

    script = _RUN_EPISODE_TEMPLATE.format(
        task_code_literal=repr(task_code),
        task_name_literal=repr(task_name),
        max_steps=int(max_steps),
        clamp_workspace_literal=repr(clamp_workspace),
        subgoal_checks_literal=repr([str(n) for n in (subgoal_checks or [])]),
        p6_seed_b=int(p6_seed_b),
        interaction_assets_literal=repr(tuple(interaction_assets or ())),
        scene_bindings_literal=repr(dict(scene_bindings or {})),
    )
    # Manifest-driven sandbox config (see simulate_initial_state above).
    res = run_in_sandbox(
        script,
        deadline_monotonic=deadline_monotonic,
        config=resolve_sandbox_config(
            "run_episode",
            overrides=SandboxConfig(
                cpu_seconds=cpu_seconds,
                wall_timeout_seconds=wall_timeout_seconds,
            ),
        ),
    )
    payload = res.payload or {"ok": False, "phase": "no_payload", "error": res.error_kind, "error_kind": res.error_kind, "stderr": res.stderr[-2000:]}
    elapsed = time.monotonic() - t0
    _emit(
        f"[probe] result kind=run_episode id={pid} "
        f"ok={payload.get('ok')} steps={payload.get('steps')} "
        f"ever_satisfied={payload.get('ever_satisfied')} elapsed_s={elapsed:.3f}"
    )
    payload["_probe_id"] = pid
    payload["_elapsed_s"] = elapsed
    # Tells a code failure (exec_error, fixable) from a resource limit
    # (cpu_limit/timeout/oom, not fixable by editing code).
    payload["sandbox_kind"] = res.error_kind
    payload["error_kind"] = res.error_kind  # canonical key verdict.classify_outcome reads
    return payload


def _probe_predicate_scenarios_handler(
    task_code: str = "",
    task_name: str = "",
    predicate_body: str = "",
    asset_class: str = "",
    goal_has_tool_history: bool = False,
    goal_has_invariant_history: bool = False,
    cpu_seconds: int = 180,
    wall_timeout_seconds: float = 360.0,
    task_code_path: str = "",
) -> Dict[str, Any]:
    """Judge the task's success at both the initial and goal states.

    Defaults are 180 s CPU and 360 s wall because a MolmoSpaces boot alone can
    exceed 30 CPU seconds. Returns a truth table and a verdict:

      PREDICATE_CONSISTENT_WITH_GOAL: True at goal, False at initial
      FALSE_AT_GOAL:                  False at goal — relax threshold
      TRUE_AT_INITIAL_AND_GOAL:       Always True — tighten / add constraint
      INDETERMINATE:                  probe failed / raised

    A non-empty ``predicate_body`` replaces the success body, so one relation
    must discriminate on its own. ``asset_class`` is a telemetry hint only.
    """
    task_code = _resolve_task_code(task_code, task_code_path)
    pid = _short_id()
    if predicate_body.strip():
        try:
            task_code = _substitute_success_body(task_code, predicate_body)
        except Exception as exc:
            # Unverifiable body → INDETERMINATE, never a silent pass-through
            # to the whole-task _success().
            return {
                "ok": False,
                "verdict": "INDETERMINATE",
                "error": f"predicate_body substitution failed: {exc}",
                "predicate_body_chars": len(predicate_body),
                "asset_class": asset_class,
                "_probe_id": pid,
                "_elapsed_s": 0.0,
            }
    _emit(
        f"[probe] start kind=probe_predicate_scenarios id={pid} task={task_name} "
        f"code_chars={len(task_code)} pred_hint_chars={len(predicate_body)} asset={asset_class!r}"
    )
    t0 = time.monotonic()
    # One boot: the goal probe also judges the initial state before staging the
    # goal, so a failure before the goal leaves the verdict INDETERMINATE.
    goal_payload = _simulate_goal_state_handler(
        task_code=task_code, task_name=task_name,
        cpu_seconds=cpu_seconds, wall_timeout_seconds=wall_timeout_seconds,
        goal_has_tool_history=goal_has_tool_history,
        goal_has_invariant_history=goal_has_invariant_history,
        eval_initial=True,
    )
    elapsed = time.monotonic() - t0
    at_initial = goal_payload.get("success_at_initial")
    at_goal = goal_payload.get("success_at_goal")
    truth_table = {
        "at_initial": at_initial,
        "at_goal": at_goal,
        "initial_phase": goal_payload.get("phase"),
        "goal_phase": goal_payload.get("phase"),
    }
    if at_goal is True and at_initial is False:
        verdict = "PREDICATE_CONSISTENT_WITH_GOAL"
    elif at_goal is False:
        verdict = "FALSE_AT_GOAL"
    elif at_initial is True and at_goal is True:
        verdict = "TRUE_AT_INITIAL_AND_GOAL"
    else:
        verdict = "INDETERMINATE"
    # Prop poses let the fixer tell a wrong predicate from a wrong goal pose: on
    # FALSE_AT_GOAL with poses that miss the intent, fix goal staging, not _success.
    props_at_initial = goal_payload.get("props_at_initial") or {}
    props_at_goal = goal_payload.get("props_at_goal") or {}
    payload = {
        "ok": bool(goal_payload.get("ok")),
        "truth_table": truth_table,
        "verdict": verdict,
        "props_at_initial": props_at_initial,
        "props_at_goal": props_at_goal,
        "failed_conditions": goal_payload.get("failed_conditions") or [],
        "check_observations": goal_payload.get("check_observations") or {},
        "raw_check_detail": goal_payload.get("raw_check_detail"),
        "scramble_probe": goal_payload.get("scramble_probe"),
        "tool_history_probe": goal_payload.get("tool_history_probe"),
        "invariant_history_probe": goal_payload.get("invariant_history_probe"),
        "predicate_body_chars": len(predicate_body),
        "asset_class": asset_class,
        "init_error": goal_payload.get("error"),
        "goal_error": goal_payload.get("error"),
        "_probe_id": pid,
        "_elapsed_s": elapsed,
    }
    _emit(
        f"[probe] result kind=probe_predicate_scenarios id={pid} "
        f"verdict={verdict} at_initial={at_initial} at_goal={at_goal} "
        f"n_props_init={len(props_at_initial)} n_props_goal={len(props_at_goal)} "
        f"elapsed_s={elapsed:.3f}"
    )
    return payload


# ── Reading the task code ────────────────────────────────────────────────────


def _resolve_task_code(task_code: str, task_code_path: str) -> str:
    """Return task source given inline or as a path to a .py file or validated_draft .json.

    A path saves re-sending the module on every probe call. Raises ValueError
    when both or neither are given, or the path is invalid."""
    if task_code and task_code_path:
        # A stale path silently winning would validate the wrong code.
        raise ValueError("pass task_code OR task_code_path, not both")
    if task_code_path:
        p = Path(task_code_path)
        if p.suffix not in (".py", ".json") or not p.is_file():
            raise ValueError(
                f"task_code_path must be an existing .py file or "
                f"validated_draft .json: {task_code_path!r}")
        if p.stat().st_size > 1_000_000:
            raise ValueError(f"task_code_path too large: {task_code_path!r}")
        if p.suffix == ".json":  # a validate_task_draft stash entry
            return str(json.loads(p.read_text(encoding="utf-8"))["code"])
        return p.read_text(encoding="utf-8")
    if not task_code:
        raise ValueError("provide task_code or task_code_path")
    return task_code


def _substitute_success_body(task_code: str, predicate_body: str) -> str:
    """Return ``task_code`` with every success-entrypoint body replaced by ``predicate_body``.

    A bare expression becomes ``return <expr>``; statements are inlined as-is.
    Raises ValueError or SyntaxError when the snippet is empty or unparsable, or
    the code has neither the active success entrypoint nor ``_success``; callers
    treat that as unverifiable."""
    import ast
    import textwrap

    from robocommons.validation.success_traceability import success_entrypoint

    # Both the active entrypoint (e.g. judge_success) and "_success": a draft may carry either.
    _names = {success_entrypoint(), "_success"}
    tree = ast.parse(task_code)
    stmts = ast.parse(textwrap.dedent(predicate_body)).body
    if not stmts:
        raise ValueError("empty predicate_body")
    if len(stmts) == 1 and isinstance(stmts[0], ast.Expr):
        stmts = [ast.Return(value=stmts[0].value)]

    class _RequireBool(ast.NodeTransformer):
        def visit_Return(self, node):
            value = self.visit(node.value) if node.value is not None else ast.Constant(None)
            name = ast.Name(id="_robocommons_predicate_value", ctx=ast.Load())
            return [
                ast.Assign(
                    targets=[ast.Name(id=name.id, ctx=ast.Store())], value=value),
                ast.If(
                    test=ast.BoolOp(op=ast.And(), values=[
                        ast.UnaryOp(op=ast.Not(), operand=ast.Call(
                            func=ast.Name(id="isinstance", ctx=ast.Load()),
                            args=[name, ast.Name(id="bool", ctx=ast.Load())],
                            keywords=[])),
                        ast.Compare(
                            left=ast.Attribute(value=ast.Call(
                                func=ast.Name(id="type", ctx=ast.Load()),
                                args=[name], keywords=[]), attr="__name__",
                                ctx=ast.Load()),
                            ops=[ast.NotEq()], comparators=[ast.Constant("bool_")]),
                    ]),
                    body=[ast.Raise(exc=ast.Call(
                        func=ast.Name(id="TypeError", ctx=ast.Load()),
                        args=[ast.Constant("predicate_body must return bool")],
                        keywords=[]))],
                    orelse=[]),
                ast.Return(value=ast.Call(func=ast.Name(id="bool", ctx=ast.Load()),
                                          args=[name], keywords=[])),
            ]

    checked = []
    transformer = _RequireBool()
    for stmt in stmts:
        result = transformer.visit(stmt)
        checked.extend(result if isinstance(result, list) else [result])
    stmts = checked
    replaced = False
    for node in ast.walk(tree):
        if isinstance(node, ast.FunctionDef) and node.name in _names:
            node.body = list(stmts)
            replaced = True
    if not replaced:
        raise ValueError(
            f"task_code has no {'/'.join(sorted(_names))}() to substitute")
    return ast.unparse(ast.fix_missing_locations(tree))


# ── Registering the tools ────────────────────────────────────────────────────


_TASK_CODE_SCHEMA = {
    "type": "string",
    "description": (
        "Full Python source of the candidate task class. The handler "
        "writes this to a temp file inside the sandbox and imports it via "
        "importlib.util.spec_from_file_location. If you already wrote the "
        "source to a file, pass task_code_path instead — do not re-send "
        "the code."
    ),
}


_TASK_CODE_PATH_SCHEMA = {
    "type": "string",
    "description": "Path; use compile_task_ir or validated_draft to "
                   "avoid resending code.",
}


def _probing_specs() -> list[ToolDefinition]:
    """Build the 4 probing ToolDefinitions, naming the active descriptor's lifecycle hooks.

    Falls back to the RoboEval names when the descriptor cannot be read."""
    try:
        from robocommons.core.framework import lifecycle_entrypoints
        _lc = lifecycle_entrypoints()
    except Exception:
        _lc = {}
    succ = _lc.get("success_entrypoint") or "_success"
    rst = _lc.get("reset_entrypoint") or "_on_reset"
    return [
    ToolDefinition(
        name="simulate_initial_state",
        description=(
            "Sandbox-execute Phase 1-4 of validation (compile, instantiate, "
            "env.reset()) against the candidate task code. Returns prop "
            f"positions + {succ}() at initial state."
        ),
        handler=_simulate_initial_state_handler,
        json_schema={
            "type": "object",
            "properties": {
                "task_code": _TASK_CODE_SCHEMA,
                "task_code_path": _TASK_CODE_PATH_SCHEMA,
                "task_name": {"type": "string", "description": "Class name within the task code."},
                "cpu_seconds": {"type": "integer", "default": 30, "minimum": 1},
                "wall_timeout_seconds": {"type": "number", "default": 60.0, "minimum": 1},
            },
            "required": ["task_name"],
        },
        tags=("probing",),
    ),
    ToolDefinition(
        name="simulate_goal_state",
        description=(
            "probe_predicate_scenarios returns BOTH states in ONE boot — "
            "prefer it; use this only for a goal-only re-read. "
            "Sandbox-execute Phase 5: instantiate the task, jump to the goal "
            f"pose (via {rst}(stage='goal') if supported, else "
            "_set_goal_state hook if present), "
            f"evaluate {succ}(). Returns the bool plus which hook fired."
        ),
        handler=_simulate_goal_state_handler,
        json_schema={
            "type": "object",
            "properties": {
                "task_code": _TASK_CODE_SCHEMA,
                "task_code_path": _TASK_CODE_PATH_SCHEMA,
                "task_name": {"type": "string"},
                "cpu_seconds": {"type": "integer", "default": 30, "minimum": 1},
                "wall_timeout_seconds": {"type": "number", "default": 60.0, "minimum": 1},
            },
            "required": ["task_name"],
        },
        tags=("probing",),
    ),
    ToolDefinition(
        name="run_episode",
        description=(
            "Sandbox-execute a settling episode (settle_environment * max_steps) "
            f"and return success_trajectory. Use to verify {succ}() goes "
            "False→True (or stays stable) across physics integration."
        ),
        handler=_run_episode_handler,
        json_schema={
            "type": "object",
            "properties": {
                "task_code": _TASK_CODE_SCHEMA,
                "task_code_path": _TASK_CODE_PATH_SCHEMA,
                "task_name": {"type": "string"},
                "max_steps": {"type": "integer", "default": 100, "minimum": 1, "maximum": 2000},
                "cpu_seconds": {"type": "integer", "default": 60, "minimum": 1},
                "wall_timeout_seconds": {"type": "number", "default": 120.0, "minimum": 1},
            },
            "required": ["task_name"],
        },
        tags=("probing",),
    ),
    ToolDefinition(
        name="probe_predicate_scenarios",
        description=(
            f"Probe the candidate task code's ``{succ}()`` at BOTH initial "
            "and goal states in ONE boot. Returns the truth pair "
            "{at_initial, at_goal} + a verdict, a props_at_goal "
            "snapshot (settled pose, tilt_deg, contacts, stably_settled, "
            "joint_state, interior cavity), failed_conditions naming the "
            "false check methods, raw_check_detail when available, and "
            "scramble_probe — a "
            "four-stage falsifier (displace props / flip orientations / "
            "randomize articulated joints / set the goal props in motion) "
            "with measured outcomes. Use when the judge/state distinction is "
            "unresolved; existing validation evidence or a native experiment "
            "may already answer it. Check that an intervention established "
            "a violation before interpreting its result as a counterexample. "
            "This probe does not replace full mechanical validation."
        ),
        handler=_probe_predicate_scenarios_handler,
        json_schema={
            "type": "object",
            "properties": {
                "task_code": _TASK_CODE_SCHEMA,
                "task_code_path": _TASK_CODE_PATH_SCHEMA,
                "task_name": {"type": "string", "description": "Class name within the task code."},
                "predicate_body": {
                    "type": "string",
                    "description": (
                        f"Probe ONE relation alone: REPLACES {succ}()'s body "
                        "with this snippet for the probe (bare expr → "
                        "return <expr>; unparsable → INDETERMINATE). Empty = "
                        f"probe {succ}() as written."
                    ),
                },
                "asset_class": {
                    "type": "string",
                    "description": "Informational hint: which asset class the predicate is checking.",
                },
                "goal_has_tool_history": {
                    "type": "boolean",
                    "default": False,
                    "description": "Causal history-reset control.",
                },
                "goal_has_invariant_history": {
                    "type": "boolean",
                    "default": False,
                    "description": "Violate-then-restore control for episode invariants.",
                },
                "cpu_seconds": {"type": "integer", "default": 180, "minimum": 1},
                "wall_timeout_seconds": {"type": "number", "default": 360.0, "minimum": 1},
            },
            "required": ["task_name"],
        },
        tags=("probing",),
    ),
    ]


def register_probing_tools(reg: ToolRegistry) -> list[str]:
    """Register the four probe tools into ``reg`` and return their names.

    Entries with the same name are replaced. Descriptions use the active
    descriptor's lifecycle names, read at registration time.
    """
    registered: list[str] = []
    for spec in _probing_specs():
        # Allow re-registration by removing prior entry if present.
        if hasattr(reg, "unregister") and spec.name in getattr(reg, "_tools", {}):
            with suppress(Exception):
                reg.unregister(spec.name)
        reg.register(spec)
        registered.append(spec.name)
    _emit(f"[probe] registered tools={','.join(registered)} count={len(registered)}")
    return registered


__all__ = [
    "register_probing_tools",
    "_simulate_initial_state_handler",
    "_simulate_goal_state_handler",
    "_run_episode_handler",
    "_probe_predicate_scenarios_handler",
]


# ── Sandbox scripts ──────────────────────────────────────────────────────────


# Import the live construction seam into workers; task_runtime owns single-reset
# semantics and error propagation, rather than duplicating them in generated code.
_INSTANTIATE_HELPER = '''
# All workers call instantiate_env_seeded through the shared task runtime.
from robocommons.core.task_runtime import (
    instantiate_task as _instantiate_env, boot_task as _boot_seeded,
    lifecycle_entry as _lc_entry, load_task_class, TaskClassNotFound, write_task_source,
)

def _read_success(env):
    value = _lc_entry(env, "success_entrypoint", "_success")()
    return None if value is None else bool(value)
'''


# Boot prologue shared by the probe sandboxes: write and import the draft, then
# construct it through the active descriptor with the manifest workspace. A
# target env is already reset at seed 0; only a bare cls() is reset here, since
# a second reset drifts placement ~1e-7 m. Callers match the phase by substring.
_BOOT_PROLOGUE = '''
import importlib.util, json, sys, time as _time, traceback
from pathlib import Path
from robocommons.core.control import prop_settle_evidence as _prop_settle_evidence
from robocommons.core.sandbox import emit_result''' + _INSTANTIATE_HELPER + '''

_t_boot0 = _time.process_time()
# Record both CPU time and wall-clock time so off-CPU lock or I/O waits remain visible.
_t_bootw0 = _time.perf_counter()
task_code_path = Path("_agent_task_code.py")
try:
    write_task_source(task_code_path, {task_code_literal})
    cls = load_task_class(task_code_path, {task_name_literal})
except TaskClassNotFound as exc:
    emit_result({{"ok": False, "phase": "lookup", "error": str(exc)}})
    raise SystemExit(0)
except Exception as exc:
    emit_result({{"ok": False, "phase": "compile", "error": repr(exc), "trace": traceback.format_exc()}})
    raise SystemExit(0)

cls._ROBOCOMMONS_INTERACTION_TARGETS = tuple({interaction_assets_literal})

try:
    env = _boot_seeded(cls, 0, workspace={clamp_workspace_literal})
except Exception as exc:
    emit_result({{"ok": False, "phase": "instantiate_or_reset", "error": repr(exc), "trace": traceback.format_exc()}})
    raise SystemExit(0)

# boot = construct+reset; settle and the success eval accumulate separately.
_boot_s = _time.process_time() - _t_boot0
_boot_wall_s = _time.perf_counter() - _t_bootw0
'''


_SIM_INITIAL_STATE_TEMPLATE = _BOOT_PROLOGUE + '''
# Settle to convergence through the active framework descriptor before capturing
# the snapshot so the geometric audit reads settled positions.
settle_steps = None
settle_evidence = None
settle_error = None
_ts = _time.process_time()
try:
    from robocommons.core.framework import active_framework as _af
    _settle_result = _af().settle(env, strict=False)
    settle_steps = _settle_result.get("settle_steps")
    settle_evidence = _settle_result.get("settle_evidence")
except Exception as _settle_exc:
    settle_error = repr(_settle_exc)
    settle_steps = "SKIPPED"  # visible: this capture may be UNSETTLED
_settle_total_s = _time.process_time() - _ts

# Capture prop snapshot: name → (xyz, quaternion, ...), descending one container
# level so props stored in lists or dicts are included.
from robocommons.validation.physical_snapshot import capture_props, capture_joint_state
_capture = capture_props(env)
_capture.update(capture_joint_state(env))
props_snapshot = _capture["props"]
from robocommons.core.scene_context import prop_candidates
_candidates = prop_candidates(env)

_ts = _time.process_time()
try:
    success_initial = _read_success(env)
except Exception:
    success_initial = None
_success_eval_s = _time.process_time() - _ts

# Measure support-surface top Z from the live scene so z-sanity bounds derive
# from measured geometry rather than a fixed table height.
from robocommons.validation.physical_snapshot import capture_surfaces
_surfaces = capture_surfaces(env)
support_surface_z = _surfaces["support_surface_z"]
support_surface_xy = _surfaces["support_surface_xy"]
support_surfaces = _surfaces["support_surfaces"]

# Measured episode export at the task-start state when the active framework
# implements emit_episode_spec.
_episode_export = None
_episode_export_error = None
try:
    from robocommons.core.framework import active_framework as _af_exp
    from robocommons.core.framework import robocommons_stash as _gs_exp
    _fw_exp = _af_exp()
    if callable(getattr(_fw_exp, "emit_episode_spec", None)):
        from robocommons.core.measured_prop import _raw_data as _rwd_exp
        from robocommons.core.measured_prop import _raw_model as _rwm_exp
        from robocommons.core.measured_prop import settled_object_poses as _sop_exp
        from robocommons.core.scene_assembly import scene_export_state as _scene_export_state
        from robocommons.core.robot_attach import robot_export_state as _robot_export_state
        _qm_exp, _qd_exp = _rwm_exp(_fw_exp, env), _rwd_exp(_fw_exp, env)
        _scene_export = _scene_export_state(env, _fw_exp)
        _episode_export = {{
            **_scene_export,
            "resolved_aliases": dict(getattr(_fw_exp, "_resolved_aliases", None) or {{}}),
            **_robot_export_state(env),
            "removed_objects": _gs_exp(env, "_robocommons_removed_objects"),
            "object_poses": _sop_exp(_fw_exp, env, list(props_snapshot)),
            # Resolve welded and declared-movable bodies through the same model
            # as object_poses rather than string matching on aliases.
            "welded_bodies": list(_sop_exp(_fw_exp, env, [
                _n for _n, _o in props_snapshot.items()
                if _o.get("welded")])),
            "declared_movable_bodies": sorted({{
                str(getattr(_qm_exp.body(int(_b)), "name", "") or "")
                for _b in (_gs_exp(env, "_robocommons_declared_movables")
                           or ())}} - {{""}}),
            # Directory where relative MJCF asset references resolve.
            "scene_asset_dir": (getattr(_fw_exp, "scene_asset_dir",
                                        lambda: None)() or None),
            "layout_seed": ((getattr(cls, "_IR_PROVENANCE", None) or {{}})
                            .get("seed")),
        }}
except Exception as _exp_exc:  # fail-open, loud: spec falls back to goal export
    print("[initial_probe] episode_export skipped:", repr(_exp_exc), file=sys.stderr)
    _episode_export = None
    _episode_export_error = repr(_exp_exc)

# Sample per-episode initial states across seeds 1..N when episode_export is active.
_extra_boot_s = 0.0
if _episode_export:
    try:
        from robocommons.tools.probing_tools import (
            episode_pose_sets as _eps_y3,
            episodes_per_task as _ept_y3,
        )
        _t_y3 = _time.process_time()
        _joint_states = {{}}
        _by_seed = _eps_y3(lambda _s: _boot_seeded(cls, _s, {clamp_workspace_literal}),
                           range(1, _ept_y3()), list(props_snapshot),
                           joint_states=_joint_states)
        _extra_boot_s = _time.process_time() - _t_y3
        if _by_seed:
            _episode_export["object_poses_by_seed"] = {{
                str(_s): _p for _s, _p in sorted(_by_seed.items())}}
            _episode_export["scene_joint_qpos_by_seed"] = {{
                str(_s): _q for _s, _q in sorted(_joint_states.items())}}
            _episode_export["extra_boot_s"] = _extra_boot_s
    except Exception as _y3_exc:
        print("[initial_probe] per-episode pose sampling skipped:",
              repr(_y3_exc), file=sys.stderr)

# When the environment records a frozen episode config (e.g., frozen_config /
# config.task_config.object_poses), verify that the frozen poses match the
# settled poses exported above within 1e-3 m.
_freeze_check = None
try:
    _fc_blob = getattr(env, "frozen_config", None)
    _fc_poses = dict(getattr(getattr(getattr(
        env, "config", None), "task_config", None),
        "object_poses", None) or {{}})
    if (isinstance(_fc_blob, str) and _fc_blob and _fc_poses
            and _episode_export and _episode_export.get("object_poses")):
        _fc_mm, _fc_n = [], 0
        for _fc_nm, _fc_meas in _episode_export["object_poses"].items():
            _fc_ref = _fc_poses.get(_fc_nm)
            if _fc_ref is None:
                continue
            _fc_n += 1
            if max(abs(float(_a) - float(_b)) for _a, _b in
                   zip(list(_fc_ref)[:3], list(_fc_meas)[:3])) > 1e-3:
                _fc_mm.append("%s: frozen %s vs measured %s" % (
                    _fc_nm,
                    [round(float(_v), 4) for _v in list(_fc_ref)[:3]],
                    [round(float(_v), 4) for _v in list(_fc_meas)[:3]]))
        if _fc_n:
            _freeze_check = {{"present": True, "compared": _fc_n,
                              "compliant": not _fc_mm,
                              "mismatches": _fc_mm}}
        # the framework's OWN encoded episode blob — the molmo-native
        # artifact copy the curator lands in frozen_observation.json
        _episode_export["frozen_config"] = _fc_blob
except Exception as _fc_exc:  # fail-open, loud
    print("[initial_probe] freeze_check skipped:", repr(_fc_exc),
          file=sys.stderr)
    _freeze_check = None

# Shared native robot evidence. Failed measurement remains a failed gate.
from robocommons.validation.physical_snapshot import capture_robot
_robot_block = capture_robot(env, {interaction_assets_literal})

try:
    _workspace_binding = dict(
        getattr(env, "_workspace_binding", None) or {{}})
except Exception:
    _workspace_binding = {{}}

_initial_result = {{
    "ok": True,
    "phase": "reset_complete",
    "props": props_snapshot,
    "capture_errors": _capture["capture_errors"],
    "joint_state_error": _capture.get("joint_state_error"),
    "joint_positions": _capture["joint_positions"],
    "joint_velocities": _capture["joint_velocities"],
    "support_surface_z": support_surface_z,
    "support_surface_xy": support_surface_xy,
    "support_surfaces": support_surfaces[:16],
    "success_at_initial": success_initial,
    "settle_steps": settle_steps,
    "settle_error": settle_error,
    "settle_evidence": settle_evidence,
    "timing": {{"boot_s": _boot_s, "boot_wall_s": _boot_wall_s, "settle_total_s": _settle_total_s, "success_eval_total_s": _success_eval_s}},
}}
_inventory = getattr(_af(), "asset_inventory", None)
if callable(_inventory):
    # Exceptions remain a failed probe, never an empty-vacuous acceptance.
    _initial_result["asset_inventory"] = _inventory(env)
_scene_bindings = {scene_bindings_literal}
if _scene_bindings:
    import mujoco as _binding_mj
    from robocommons.core.measured_prop import _raw_model as _binding_model
    _binding_m = _binding_model(_af(), env)
    _initial_result["scene_asset_bindings"] = {{
        cls: {{"body": body, "body_id": int(_binding_mj.mj_name2id(
            _binding_m, _binding_mj.mjtObj.mjOBJ_BODY, body))}}
        for cls, body in _scene_bindings.items()
    }}
if _robot_block:
    _initial_result["robot"] = _robot_block
if _workspace_binding:
    _initial_result["workspace_binding"] = _workspace_binding
if _episode_export:
    _initial_result["episode_export"] = _episode_export
if _episode_export_error:
    _initial_result["episode_export_error"] = _episode_export_error
if _freeze_check:
    _initial_result["freeze_check"] = _freeze_check
try:
    from robocommons.validation.snapshot_rendering import capture_render_state
    _initial_result["render_state"] = capture_render_state(env)
except Exception as _capture_error:
    _initial_result["render_state_error"] = repr(_capture_error)
emit_result(_initial_result)
'''


_SIM_GOAL_STATE_TEMPLATE = _BOOT_PROLOGUE + '''
_settle_total_s = 0.0

# Shared prop-candidate scan (container-descend + raw-tier census fallback).
# Called fresh at each capture point so props created during goal staging are
# never missed.
def _scan_prop_candidates():
    from robocommons.core.scene_context import prop_candidates
    return prop_candidates(env)

# When eval_initial=True, settle and evaluate the success predicate at the
# initial state before staging the goal in the same subprocess boot.
success_at_initial = None
_props_at_initial = {{}}
invariant_history_probe = None
_constraints_at_initial = None
_constraint_checker_name = None
_invariant_state_before_goal = {{}}
_invariant_state_overwritten = []
if {eval_initial_literal} or {goal_has_invariant_history}:
    _ts = _time.process_time()
    try:
        from robocommons.core.framework import active_framework as _af_i
        _af_i().settle(env, strict=False)
    except Exception:
        pass
    _settle_total_s += _time.process_time() - _ts
if {goal_has_invariant_history}:
    try:
        # Native public success may initialize per-read diagnostics used by its
        # private checks. Observe it once before calling an invariant helper.
        success_at_initial = _read_success(env)
        from robocommons.validation.success_traceability import stage_check_prefix as _scp_inv
        _constraint_checker_name = _scp_inv() + "constraints"
        _checker_inv_initial = getattr(env, _constraint_checker_name)
        _constraints_at_initial = bool(_checker_inv_initial())

        # Snapshot readable plain/numeric checker dependencies for diagnosis.
        # These can be reset references OR valid mutable progress monitors;
        # bytecode reads do not establish an immutability contract.
        import copy as _copy_inv
        import numpy as _np_inv
        _checker_code_inv = getattr(
            getattr(_checker_inv_initial, "__func__", _checker_inv_initial),
            "__code__", None)

        def _plain_inv(_value_inv):
            if isinstance(_value_inv, (type(None), bool, int, float, str,
                                       _np_inv.ndarray)):
                return True
            if isinstance(_value_inv, (list, tuple)):
                return all(_plain_inv(_item_inv) for _item_inv in _value_inv)
            if isinstance(_value_inv, dict):
                return all(isinstance(_key_inv, (bool, int, float, str))
                           and _plain_inv(_item_inv)
                           for _key_inv, _item_inv in _value_inv.items())
            return False

        _checker_names_inv = tuple(getattr(_checker_code_inv, "co_names", ()))
        _checker_names_inv += tuple(
            _const_inv for _const_inv
            in getattr(_checker_code_inv, "co_consts", ())
            if isinstance(_const_inv, str))
        for _name_inv in dict.fromkeys(_checker_names_inv):
            if _name_inv not in vars(env):
                continue
            _value_inv = vars(env)[_name_inv]
            if _plain_inv(_value_inv):
                _invariant_state_before_goal[_name_inv] = (
                    _copy_inv.deepcopy(_value_inv))

        # No counterfactual mutations before measuring the healthy episode.
        # A success method can store history anywhere, including nested helpers;
        # bytecode field discovery cannot restore arbitrary monitor state.
    except Exception as _inv_initial_exc:
        invariant_history_probe = {{"ran": False, "error": repr(_inv_initial_exc)}}
if {eval_initial_literal} and not {goal_has_invariant_history}:
    try:
        success_at_initial = _read_success(env)
    except Exception:
        success_at_initial = None  # INDETERMINATE cell; goal probing proceeds
# Applicability compares native endpoints even when no initial success query
# is requested. This is a read on the same episode, not another boot/settle.
from robocommons.validation.physical_snapshot import capture_props
_initial_capture = capture_props(env)
_props_at_initial = {{name: {{**row, "position": row["pos"], "quaternion": row["quat"]}}
                     for name, row in _initial_capture["props"].items()}}

# Install the declared region before the authored goal sampler. Never
# reseat its output or silently replace the measured goal afterward.
_clamp_ws = {clamp_workspace_literal}
if _clamp_ws and hasattr(env, "set_workspace_bounds"):
    try:
        env.set_workspace_bounds((tuple(_clamp_ws[0]), tuple(_clamp_ws[1])))
    except Exception:
        pass

# Stage the goal state via _stage_goal_hooks (_on_reset(stage="goal") or _set_goal_state()).
goal_set = False
# Clear initial-boot relocation records so _relocation_log only reflects goal staging.
try:
    getattr(env, "_relocation_log", []).clear()
except Exception:
    pass
from robocommons.validation.snapshot_rendering import _stage_goal_hooks
# Same native instance, before goal staging; no extra simulator boot.
_transition_start = None
_transition_error = None
try:
    from robocommons.core.articulation_transition import capture_transition_start
    from robocommons.core.measured_prop import _raw_model as _tm, _raw_data as _td
    from robocommons.core.framework import active_framework as _tf
    _transition_start = capture_transition_start(_tm(_tf(), env), _td(_tf(), env))
except Exception as _te:
    _transition_error = repr(_te)
try:
    goal_set = _stage_goal_hooks(env)
except Exception as exc:
    emit_result({{"ok": False, "phase": "set_goal", "error": repr(exc),
                 "trace": traceback.format_exc()}})
    raise SystemExit(0)

# Retain changed checker inputs as diagnostics, without inferring that every
# field is immutable. History preservation is tested in separate controls below.
for _name_inv, _before_inv in _invariant_state_before_goal.items():
    if _name_inv not in vars(env) or repr(vars(env)[_name_inv]) != repr(_before_inv):
        _invariant_state_overwritten.append(_name_inv)

# Settle the goal state through the active framework descriptor before evaluating success.
settle_steps = None
settle_evidence = None
settle_error = None
_settle_rejudges = []
_ts = _time.process_time()
try:
    from robocommons.core.framework import active_framework as _af3
    _settle_result = _af3().settle(env, strict=False)
    settle_steps = _settle_result.get("settle_steps")
    settle_evidence = _settle_result.get("settle_evidence")
except Exception as _settle_exc:
    settle_error = repr(_settle_exc)
    settle_steps = "SKIPPED"  # visible: goal verdict may read UNSETTLED state
_settle_total_s += _time.process_time() - _ts

_ts = _time.process_time()
try:
    from robocommons.validation.success_traceability import evaluate_success_with_trace
    _goal_judge = _lc_entry(env, "success_entrypoint", "_success")
    success_at_goal = bool(_goal_judge())
except Exception as exc:
    emit_result({{"ok": False, "phase": "success_eval", "error": repr(exc), "trace": traceback.format_exc()}})
    raise SystemExit(0)
_success_eval_s = _time.process_time() - _ts
# A successful endpoint must remain successful while native physics advances.
from robocommons.validation.physical_snapshot import hold_goal
from robocommons.core.env import genv as _hold_env
_goal_hold = (hold_goal(env, _goal_judge,
    duration_s=float(_hold_env("GOAL_HOLD_SECONDS", "1.0")))
    if success_at_goal else {{"ok": False, "error": "Goal predicate was false"}})

# Judge the terminal witness before freezing its diagnostics and exports.
try:
    success_at_goal, _goal_checks = evaluate_success_with_trace(env, _goal_judge)
except Exception as exc:
    emit_result({{"ok": False, "phase": "success_eval", "error": repr(exc), "trace": traceback.format_exc()}})
    raise SystemExit(0)
failed_conditions = [name for name, value in _goal_checks.items()
                     if value is False] if not success_at_goal else []
_detail_at_goal = getattr(getattr(_goal_judge, "__self__", env), "_raw_check_detail", None)
raw_check_detail = (dict(_detail_at_goal)
                    if isinstance(_detail_at_goal, dict) else None)
try:
    from robocommons.validation.snapshot_rendering import capture_render_state
    _goal_render_state = capture_render_state(env)
    _goal_render_error = None
except Exception as _capture_error:
    _goal_render_state, _goal_render_error = None, repr(_capture_error)


# Capture the goal after the native hold using the initial-state evidence format.
from robocommons.validation.physical_snapshot import capture_props, capture_joint_state
_capture = capture_props(env)
_capture.update(capture_joint_state(env))
goal_props_snapshot = _capture["props"]
_candidates = _scan_prop_candidates()

# Measure support-surface top Z at the goal state.
from robocommons.validation.physical_snapshot import capture_surfaces
_surfaces = capture_surfaces(env)
support_surface_z = _surfaces["support_surface_z"]
support_surface_xy = _surfaces["support_surface_xy"]
support_surfaces = _surfaces["support_surfaces"]

_episode_export = None
_episode_export_error = None
try:
    from robocommons.core.framework import active_framework as _af_exp
    from robocommons.core.framework import robocommons_stash as _gs_exp
    _fw_exp = _af_exp()
    if callable(getattr(_fw_exp, "emit_episode_spec", None)):
        from robocommons.core.measured_prop import _raw_data as _rwd_exp
        from robocommons.core.measured_prop import _raw_model as _rwm_exp
        from robocommons.core.measured_prop import settled_object_poses as _sop_exp
        from robocommons.core.scene_assembly import scene_export_state as _scene_export_state
        from robocommons.core.robot_attach import robot_export_state as _robot_export_state
        _qm_exp, _qd_exp = _rwm_exp(_fw_exp, env), _rwd_exp(_fw_exp, env)
        _scene_export = _scene_export_state(env, _fw_exp)
        _episode_export = {{
            **_scene_export,
            "resolved_aliases": dict(getattr(_fw_exp, "_resolved_aliases", None) or {{}}),
            **_robot_export_state(env),
            "removed_objects": _gs_exp(env, "_robocommons_removed_objects"),
            "object_poses": _sop_exp(_fw_exp, env,
                                     list(goal_props_snapshot)),
            "scene_asset_dir": (getattr(_fw_exp, "scene_asset_dir",
                                        lambda: None)() or None),
            "layout_seed": ((getattr(cls, "_IR_PROVENANCE", None) or {{}})
                            .get("seed")),
        }}
except Exception as _exp_exc:  # fail-open, loud: spec falls back to placeholder base
    print("[goal_probe] episode_export skipped:", repr(_exp_exc), file=sys.stderr)
    _episode_export = None
    _episode_export_error = repr(_exp_exc)

# Capture robot pose, reach, collider names, and contacts at the goal state.
from robocommons.validation.physical_snapshot import capture_robot
_robot_block = capture_robot(env, {interaction_assets_literal}, _transition_start)
if _transition_error:
    _robot_block["articulation_transition"] = {{"error": _transition_error}}

# Snapshot goal-stage relocation records BEFORE the scramble below — its
# settle can trigger recovery re-samples that are scramble artifacts, not
# goal-layout defects.
try:
    _reloc_goal = list(getattr(env, "_relocation_log", []) or [])
except Exception:
    _reloc_goal = []

_goal_result = {{
    "ok": True,
    "goal_hook_called": goal_set,
    "success_at_goal": success_at_goal,
    "goal_hold": _goal_hold,
    "success_at_initial": success_at_initial,
    "props_at_initial": _props_at_initial,
    "failed_conditions": failed_conditions,
    "check_observations": _goal_checks,
    "raw_check_detail": raw_check_detail,
    "props_at_goal": goal_props_snapshot,
    "workspace_binding": dict(getattr(env, "_workspace_binding", None) or {{}}),
    "capture_errors": _capture["capture_errors"],
    "joint_state_error": _capture.get("joint_state_error"),
    "joint_positions": _capture["joint_positions"],
    "joint_velocities": _capture["joint_velocities"],
    "render_state": _goal_render_state,
    "render_state_error": _goal_render_error,
    "support_surface_z": support_surface_z,
    "support_surface_xy": support_surface_xy,
    "support_surfaces": support_surfaces[:16],
    "settle_steps": settle_steps,
    "settle_error": settle_error,
    "settle_evidence": settle_evidence,
    "settle_rejudges": _settle_rejudges,
    "timing": {{"boot_s": _boot_s, "boot_wall_s": _boot_wall_s, "settle_total_s": _settle_total_s, "success_eval_total_s": _success_eval_s}},
}}
# Export goal-stage relocation records (cleared just before goal staging,
# snapshotted before the scramble) so the P5 fidelity audit sees which
# authored placements the placement layer silently moved. Empty → key
# absent (fail-open).
if _reloc_goal:
    _goal_result["placement_relocations"] = _reloc_goal[:32]
if _robot_block:
    _goal_result["robot"] = _robot_block
if _episode_export:
    _goal_result["episode_export"] = _episode_export
if _episode_export_error:
    _goal_result["episode_export_error"] = _episode_export_error
# Freeze nested diagnostics too: the full judge may update Python history.
# Continue forward from this exact exported witness; never roll history back.
import copy as _goal_copy
_goal_result = _goal_copy.deepcopy(_goal_result)
if _goal_hold.get("ok") is True:
    try:
        _goal_current_state = capture_render_state(env)
        if _goal_render_state is None or _goal_current_state != _goal_render_state:
            from robocommons.validation.physical_snapshot import capture_state_difference
            _changed_fields = capture_state_difference(_goal_render_state, _goal_current_state)
            raise ValueError("Native goal state changed while capturing its export: "
                             + "; ".join(_changed_fields))
        _goal_continuation = hold_goal(env, _goal_judge,
            duration_s=float(_hold_env("GOAL_HOLD_SECONDS", "1.0")))
    except Exception as _continuation_error:
        _goal_continuation = {{"ok": False, "error": repr(_continuation_error)}}
    _goal_result["goal_hold"] = {{**_goal_continuation,
        "initial": _goal_hold, "continuation": _goal_continuation}}

# Counterfactual families share one lazy control instance separate from the
# primary evidence env: its clean post-boot Python attributes and MuJoCo state
# are snapshotted once on first demand and restored via restore_render_state on
# subsequent counterfactual checks, avoiding up to 4 redundant simulator boots.
_CTRL_SKIP_PY_KEYS = frozenset((
    "mj_model", "current_data", "sim", "physics", "model", "data",
    "_scene_spec", "_scene_spec_model", "viewer",
))
_ctrl_state = dict(env=None, render=None, py_keys=None, py_vals=None)

def _snapshot_ctrl_py(inst):
    import copy as _cp_ctrl
    vals = {{}}
    for _k, _v in list(vars(inst).items()):
        if _k in _CTRL_SKIP_PY_KEYS:
            continue
        try:
            vals[_k] = ("copy", _cp_ctrl.deepcopy(_v))
        except Exception:
            vals[_k] = ("ref", _v)
    return set(vars(inst).keys()), vals

def _restore_ctrl_py(inst, init_keys, init_vals):
    import copy as _cp_ctrl
    for _k in list(vars(inst).keys()):
        if _k not in init_keys and _k not in _CTRL_SKIP_PY_KEYS:
            try:
                delattr(inst, _k)
            except Exception:
                pass
    for _k, (_mode, _v) in init_vals.items():
        try:
            setattr(inst, _k, _cp_ctrl.deepcopy(_v) if _mode == "copy" else _v)
        except Exception:
            pass

def _control_env(*, with_history=True):
    from robocommons.core.framework import active_framework
    from robocommons.validation.snapshot_rendering import (
        capture_render_state,
        restore_render_state,
    )
    if _ctrl_state["env"] is None or _ctrl_state["render"] is None:
        _e = _boot_seeded(cls, 0, workspace=_clamp_ws)
        active_framework().settle(_e, strict=False)
        try:
            _base_render = capture_render_state(_e)
        except Exception:
            _base_render = None
        if _base_render is not None:
            _ctrl_state["env"] = _e
            _ctrl_state["render"] = _base_render
            _ctrl_state["py_keys"], _ctrl_state["py_vals"] = _snapshot_ctrl_py(_e)
    else:
        _e = _ctrl_state["env"]
        _restore_ctrl_py(_e, _ctrl_state["py_keys"], _ctrl_state["py_vals"])
        restore_render_state(_e, _ctrl_state["render"])
    if with_history:
        if not _stage_goal_hooks(_e):
            raise RuntimeError("control goal hook unavailable")
    if _goal_render_state is not None:
        restore_render_state(_e, _goal_render_state)
    elif with_history:
        active_framework().settle(_e, strict=False)
    else:
        raise RuntimeError("history ablation requires captured goal physics")
    if with_history and not bool(_lc_entry(_e, "success_entrypoint", "_success")()):
        raise RuntimeError("fresh control did not reproduce positive goal")
    return _e

# Episode-invariant negative control: make the shared constraint checker fail
# once at the solved goal, restore it, and require success to remain False.
# This tests history/dataflow without knowing the asset, domain, or framework.
if {goal_has_invariant_history} and success_at_goal and invariant_history_probe is None:
    _checker_inv = None
    try:
        _env_inv = _control_env()
        _checker_inv = getattr(_env_inv, _constraint_checker_name)
        _constraints_at_goal = bool(_checker_inv())
        setattr(_env_inv, _constraint_checker_name, lambda: False)
        _during_inv = bool(_lc_entry(_env_inv, "success_entrypoint", "_success")())
        setattr(_env_inv, _constraint_checker_name, _checker_inv)
        _after_inv = bool(_lc_entry(_env_inv, "success_entrypoint", "_success")())
        # Restaging the goal may not erase the observed violation, regardless
        # of its field name, storage type or nesting depth.
        _stage_goal_hooks(_env_inv)
        _after_goal_inv = bool(_lc_entry(_env_inv, "success_entrypoint", "_success")())
        invariant_history_probe = {{
            "ran": True,
            "constraints_at_initial": _constraints_at_initial,
            "constraints_at_goal": _constraints_at_goal,
            "latches_cleared_by_goal": (["success_recovered_after_goal_staging"]
                                        if not _after_inv and _after_goal_inv else []),
            "state_overwritten_by_goal": _invariant_state_overwritten,
            "success_during_violation": _during_inv,
            "success_after_restore": _after_inv,
            "success_after_goal_staging": _after_goal_inv,
        }}
    except Exception as _inv_exc:
        invariant_history_probe = {{"ran": False, "error": repr(_inv_exc)}}
    finally:
        if _checker_inv is not None:
            try:
                setattr(_env_inv, _constraint_checker_name, _checker_inv)
            except Exception:
                pass

# Tool-use negative control: a fresh native initial episode with the exact goal
# physics, but without invoking the synthetic history/goal hook. No partial
# reset of the solved scene and no history from earlier counterfactuals.
tool_history_probe = None
if {goal_has_tool_history} and success_at_goal:
    try:
        _env_hist = _control_env(with_history=False)
        _without_hist = bool(
            _lc_entry(_env_hist, "success_entrypoint", "_success")())
        tool_history_probe = {{
            "ran": True,
            "success_without_history": _without_hist,
            "reset_error": None,
        }}
    except Exception as _hist_exc:
        tool_history_probe = {{"ran": False, "error": repr(_hist_exc)}}

# Invariance probe: verify that the goal judge accepts the same relative
# arrangement under a shared in-bounds translation of all audited props.
invariance_probe = None
if {intent_must_discriminate} and success_at_goal:
    try:
        import numpy as _np_iv
        _env_iv = _control_env()
        from robocommons.core.scene_context import prop_candidates as _control_props
        _props_iv = [
            (_nm, _obj) for _nm, _obj in _control_props(_env_iv)
            if goal_props_snapshot.get(_nm, {{}}).get("footprint_radius")
        ]
        if len(_props_iv) < 2:
            raise ValueError("fewer than 2 measurable props")
        _r_iv = max(float(goal_props_snapshot[_nm]["footprint_radius"])
                    for _nm, _o in _props_iv)
        _ws_iv = {clamp_workspace_literal}
        _xs_iv = [goal_props_snapshot[_nm]["pos"][0] for _nm, _o in _props_iv]
        _ys_iv = [goal_props_snapshot[_nm]["pos"][1] for _nm, _o in _props_iv]
        # Largest shared translation (± along each axis) that keeps every
        # prop in the workspace; want ≥ 2 footprints to defeat tolerances.
        _want = 2.0 * _r_iv
        _dx = _dy = 0.0
        if _ws_iv:
            (_ix0, _ix1), (_iy0, _iy1) = _ws_iv
            _room_x = max(_ix1 - _r_iv - max(_xs_iv), 0.0)
            _room_xn = max(min(_xs_iv) - (_ix0 + _r_iv), 0.0)
            _room_y = max(_iy1 - _r_iv - max(_ys_iv), 0.0)
            _room_yn = max(min(_ys_iv) - (_iy0 + _r_iv), 0.0)
            _dx = min(_want, _room_x) if _room_x >= _room_xn else -min(_want, _room_xn)
            _dy = min(_want, _room_y) if _room_y >= _room_yn else -min(_want, _room_yn)
        else:
            _dx = _want
        if abs(_dx) + abs(_dy) < 0.5 * _r_iv:
            raise ValueError("no room to translate — arrangement fills the workspace")
        for _nm, _obj in _props_iv:
            _p0 = _np_iv.asarray(goal_props_snapshot[_nm]["pos"], dtype=float)
            _p1 = _np_iv.asarray([_p0[0] + _dx, _p0[1] + _dy, _p0[2] + 0.002])
            if hasattr(_obj, "set_pose"):
                _obj.set_pose(position=_p1)
            else:
                _obj.body.set_position(_p1)
        try:
            from robocommons.core.framework import active_framework as _af_iv
            _af_iv().settle(_env_iv, strict=False)
        except Exception:
            pass
        _shift_success = bool(_lc_entry(_env_iv, "success_entrypoint", "_success")())
        invariance_probe = {{
            "ran": True, "shift_xy": [_dx, _dy],
            "success_after_shift": _shift_success,
        }}
    except Exception as _iv_exc:
        invariance_probe = {{"ran": False, "error": repr(_iv_exc)}}

# Discriminative-success audit: when the task requires a specific spatial
# arrangement, randomly re-scatter the audited props and re-run the judge to
# verify that the predicate rejects scrambled states.
scramble_probe = None
if {intent_must_discriminate} and success_at_goal:
    try:
        import numpy as _np_sc
        _env_sc = _control_env()
        from robocommons.core.scene_context import prop_candidates as _control_props
        _rng_sc = _np_sc.random.default_rng(20260729)
        _props_sc = [
            (_nm, _obj) for _nm, _obj in _control_props(_env_sc)
            if goal_props_snapshot.get(_nm, {{}}).get("footprint_radius")
        ]
        if len(_props_sc) < 2:
            raise ValueError("fewer than 2 measurable props — scramble is meaningless")
        _ws_sc = {clamp_workspace_literal}
        if _ws_sc:
            (_sx0, _sx1), (_sy0, _sy1) = _ws_sc
        else:
            _xs = [goal_props_snapshot[_nm]["pos"][0] for _nm, _o in _props_sc]
            _ys = [goal_props_snapshot[_nm]["pos"][1] for _nm, _o in _props_sc]
            _pad = 3.0 * max(
                float(goal_props_snapshot[_nm]["footprint_radius"]) for _nm, _o in _props_sc
            )
            _sx0, _sx1 = min(_xs) - _pad, max(_xs) + _pad
            _sy0, _sy1 = min(_ys) - _pad, max(_ys) + _pad
        _placed_sc = []
        for _nm, _obj in _props_sc:
            _r = float(goal_props_snapshot[_nm]["footprint_radius"])
            _z = float(goal_props_snapshot[_nm]["pos"][2])
            if _sx1 - _r <= _sx0 + _r or _sy1 - _r <= _sy0 + _r:
                raise ValueError("degenerate scramble region")
            _cx = _cy = None
            for _try in range(200):
                _tx = float(_rng_sc.uniform(_sx0 + _r, _sx1 - _r))
                _ty = float(_rng_sc.uniform(_sy0 + _r, _sy1 - _r))
                if all(
                    (_tx - _px) ** 2 + (_ty - _py) ** 2 >= (_r + _pr + 0.005) ** 2
                    for _px, _py, _pr in _placed_sc
                ):
                    _cx, _cy = _tx, _ty
                    break
            if _cx is None:
                continue  # skip an unplaceable prop; partial scramble still discriminates
            _target = _np_sc.asarray([_cx, _cy, _z + 0.002], dtype=float)
            if hasattr(_obj, "set_pose"):
                _obj.set_pose(position=_target)
            else:
                _obj.body.set_position(_target)
            _placed_sc.append((_cx, _cy, _r))
        if not _placed_sc:
            raise ValueError("no prop could be re-scattered")
        try:
            from robocommons.core.framework import active_framework as _af_sc
            _af_sc().settle(_env_sc, strict=False)
        except Exception:
            pass  # judge reads the un-settled scatter — still displaced
        _judge_sc = lambda: bool(_lc_entry(_env_sc, "success_entrypoint", "_success")())
        # Perturb free-prop position, orientation (yaw), and non-robot articulated
        # qpos in stages; the judge passes if it discriminates any perturbed dimension.
        _stages = {{"position": _judge_sc()}}
        if _stages["position"]:
            try:
                for _nm, _obj in _props_sc:
                    _th = float(_rng_sc.uniform(0.8, 5.5))
                    _qy = [_np_sc.cos(_th / 2.0), 0.0, 0.0, _np_sc.sin(_th / 2.0)]
                    _qc = [float(_v) for _v in _obj.body.get_quaternion()]
                    _qn = _np_sc.asarray([
                        _qy[0]*_qc[0] - _qy[3]*_qc[3],
                        _qy[0]*_qc[1] - _qy[3]*_qc[2],
                        _qy[0]*_qc[2] + _qy[3]*_qc[1],
                        _qy[0]*_qc[3] + _qy[3]*_qc[0],
                    ])
                    if hasattr(_obj, "set_pose"):
                        _obj.set_pose(quat=_qn)
                _stages["orientation"] = _judge_sc()
            except Exception:
                _stages["orientation"] = None
        if all(_v is not False for _v in _stages.values()):
            try:
                import mujoco as _mj_sc
                from robocommons.core.placement_ops._shared import (
                    _raw_handles_of as _rh_sc,
                )
                _m_sc = _d_sc = None
                for _nm, _obj in _props_sc:
                    _m_sc, _d_sc, _bid_sc = _rh_sc(_obj)
                    if _m_sc is not None:
                        break
                # Exclude robot joints via robot_base_body_id so scrambling
                # does not perturb the robot arm or gripper.
                _rb_sub = None
                try:
                    from robocommons.core.framework import active_framework as _af_j
                    from robocommons.core.control import _subtree_body_ids as _sub_j
                    _rbid_j = getattr(_af_j(), "robot_base_body_id", None)
                    _rb = _rbid_j(_env_sc) if callable(_rbid_j) else None
                    if _rb is not None:
                        _rb_sub = set(_sub_j(_m_sc, int(_rb)))
                except Exception:
                    _rb_sub = None
                if _m_sc is not None and _rb_sub is not None:
                    _n_j = 0
                    for _j in range(int(_m_sc.njnt)):
                        if int(_m_sc.jnt_type[_j]) not in (2, 3):
                            continue  # hinge/slide only
                        if int(_m_sc.jnt_bodyid[_j]) in _rb_sub:
                            continue  # robot joint
                        _lo_j = float(_m_sc.jnt_range[_j][0])
                        _hi_j = float(_m_sc.jnt_range[_j][1])
                        if _hi_j <= _lo_j:
                            continue
                        _adr_j = int(_m_sc.jnt_qposadr[_j])
                        _d_sc.qpos[_adr_j] = float(_rng_sc.uniform(_lo_j, _hi_j))
                        _n_j += 1
                    if _n_j:
                        _mj_sc.mj_forward(_m_sc, _d_sc)
                        _stages["joints"] = _judge_sc()
            except Exception:
                _stages["joints"] = None
        # When the schema declares a released predicate, test that a non-zero
        # free-joint velocity causes the release check to evaluate False.
        if {goal_has_released} and all(_v is not False for _v in _stages.values()):
            try:
                import mujoco as _mj_h
                from robocommons.core import control as _ctl_h
                from robocommons.core.placement_ops._shared import (
                    _raw_handles_of as _rh_h,
                )
                _n_h, _mh, _dh = 0, None, None
                for _nm, _obj in _props_sc:
                    _m_h, _d_h, _bid_h = _rh_h(_obj)
                    if _m_h is None or _d_h is None or _bid_h < 0:
                        continue
                    _dof_h = _ctl_h._free_dofadr(_m_h, int(_bid_h))
                    if _dof_h is None:
                        continue  # welded/fixture — no velocity to write
                    # 1.0 m/s, 20x the is_released rest tolerance (0.05)
                    _d_h.qvel[_dof_h:_dof_h + 6] = 1.0
                    _n_h, _mh, _dh = _n_h + 1, _m_h, _d_h
                if _n_h:
                    _mj_h.mj_forward(_mh, _dh)
                    _stages["held"] = _judge_sc()
            except Exception:
                _stages["held"] = None
        # Blind to EVERY perturbed dimension = state-blind judge. A stage
        # that ERRORED (None) acquits — fail-open, never convict on partial
        # evidence; a stage with nothing to perturb is simply absent and
        # does not block conviction on the dimensions that DID run.
        scramble_success = all(_v is True for _v in _stages.values())
        scramble_probe = {{
            "ran": True,
            "n_scrambled": len(_placed_sc),
            "stages": _stages,
            "success_after_scramble": scramble_success,
        }}
    except Exception as _sc_exc:
        scramble_probe = {{"ran": False, "error": repr(_sc_exc)}}

if scramble_probe is not None:
    _goal_result["scramble_probe"] = scramble_probe
if invariance_probe is not None:
    _goal_result["invariance_probe"] = invariance_probe
if tool_history_probe is not None:
    _goal_result["tool_history_probe"] = tool_history_probe
if invariant_history_probe is not None:
    _goal_result["invariant_history_probe"] = invariant_history_probe
emit_result(_goal_result)
'''


_RUN_EPISODE_TEMPLATE = _BOOT_PROLOGUE + '''
# Seed probe: boot the task at seeds A, B, and A to verify that initial states
# vary across seeds (A vs B), are reproducible for the same seed (A vs A), and
# remain non-trivial at t=0.
_P6_SEED_A, _P6_SEED_B = 0, {p6_seed_b}


def _p6_settle(_e, max_steps=0):
    from robocommons.core.framework import active_framework
    fw = active_framework()
    if fw.is_target_env(cls):
        return fw.settle(_e, max_steps=max_steps, strict=False)
    # Bare fixtures used by the sandbox tests do not implement a descriptor.
    return _e.settle_environment(max_steps=max_steps or 1)


def _p6_capture(_e):
    _settle = _p6_settle(_e)
    from robocommons.validation.physical_snapshot import capture_physical_state
    _capture = capture_physical_state(_e, {interaction_assets_literal}, {scene_bindings_literal})
    _capture["settle_result"] = _settle
    try:
        _capture["success_at_t0"] = _read_success(_e)
    except Exception:
        _capture["success_at_t0"] = None
    from robocommons.validation.success_traceability import stage_check_prefix
    _prefix = stage_check_prefix()
    _capture["subgoal_at_t0"] = {{}}
    for _name in {subgoal_checks_literal}:
        try:
            _value = getattr(_e, _prefix + _name)()
            _capture["subgoal_at_t0"][_name] = None if _value is None else bool(_value)
        except Exception:
            _capture["subgoal_at_t0"][_name] = None
    return _capture


def _p6_seed_of(_e):
    # per-episode seed extraction: the emitted _robocommons_rng() record when
    # present, else the env's own non-callable ``seed`` attr (RoboEval).
    from robocommons.core.framework import task_attr as _task_attr
    _rec = _task_attr(_e, "_robocommons_episode_seed")
    if _rec is not None:
        return list(_rec)
    _sv = getattr(_e, "seed", None)
    return None if callable(_sv) else _sv


def _p6_boot(_s):
    return _boot_seeded(cls, _s, {clamp_workspace_literal})


seed_probe = {{"ran": False}}
_success_a1 = None
_subgoal_at_t0 = {{}}
try:
    from robocommons.core.framework import robocommons_stash as _robocommons_stash
    _cap_a1 = _p6_capture(env)
    _success_a1 = _cap_a1["success_at_t0"]
    _subgoal_at_t0 = _cap_a1["subgoal_at_t0"]
    _seed_rec = {{"a1": _p6_seed_of(env)}}
    _e_b = _p6_boot(_P6_SEED_B)
    _cap_b = _p6_capture(_e_b)
    _seed_rec["b"] = _p6_seed_of(_e_b)
    _sp_success_b = _cap_b["success_at_t0"]
    del _e_b
    _e_a2 = _p6_boot(_P6_SEED_A)
    _cap_a2 = _p6_capture(_e_a2)
    _seed_rec["a2"] = _p6_seed_of(_e_a2)
    del _e_a2
    import gc as _gc
    _gc.collect()
    seed_probe = {{
        "ran": True,
        "seeds": {{"a": _P6_SEED_A, "b": _P6_SEED_B}},
        "episode_seed": _seed_rec,
        "captures": {{"a1": _cap_a1["props"], "b": _cap_b["props"], "a2": _cap_a2["props"]}},
        "physical_states": {{"a1": _cap_a1, "b": _cap_b, "a2": _cap_a2}},
        "declared_movables": list(
            _robocommons_stash(env, "_robocommons_declared_movables") or []),
        "success_at_t0_b": _sp_success_b,
    }}
except Exception as _sp_exc:
    # fail-open at the PROBE level; the gate reads ran/error and decides.
    seed_probe = {{"ran": False, "error": repr(_sp_exc)}}

# Advance {max_steps} no-op physics steps and sample the success predicate
# sparsely across the episode (at t0, every stride step, and the final step).
_stride = max(1, {max_steps} // 8)
success_samples = []  # sparse [step_idx, value] pairs
_settle_s = 0.0
_success_s = 0.0
_steps_done = 0
try:
    for _i in range({max_steps}):
        _ts = _time.process_time()
        _p6_settle(env, max_steps=1)
        _settle_s += _time.process_time() - _ts
        _steps_done = _i + 1
        if _i % _stride == 0 or _i == {max_steps} - 1:
            _ts = _time.process_time()
            try:
                success_samples.append([_i, bool(_lc_entry(env, "success_entrypoint", "_success")())])
            except Exception:
                success_samples.append([_i, None])
            _success_s += _time.process_time() - _ts
except Exception as exc:
    emit_result({{"ok": False, "phase": "episode_loop", "steps_completed": _steps_done, "error": repr(exc), "trace": traceback.format_exc()}})
    raise SystemExit(0)

emit_result({{
    "ok": True,
    "steps": _steps_done,
    "seed_probe": seed_probe,
    "success_trajectory": success_samples,
    "subgoal_at_t0": _subgoal_at_t0,
    "success_at_t0": _success_a1,
    "success_at_tN": success_samples[-1][1] if success_samples else None,
    "ever_satisfied": any(_v for _s, _v in success_samples if _v),
    "timing": {{"boot_s": _boot_s, "boot_wall_s": _boot_wall_s, "settle_total_s": _settle_s, "success_eval_total_s": _success_s}},
}})
'''


# ── Per-episode initial states ───────────────────────────────────────────────


# Each row is sampled at authoring time from one seeded boot. Evaluation
# replays each row's literal poses, so these rows are the only source of
# variation between episodes.
# Each extra row costs a boot + settle (~12 s on molmo), hence the small default.
_EPISODES_DEFAULT = 3


def episodes_per_task() -> int:
    """How many EpisodeSpec rows a bundle ships: the ``EPISODES`` setting (read
    through ``genv``), default 3, at least 1 since row 0 is the bundle's own
    seed."""
    from robocommons.core.env import genv
    try:
        return max(1, int(str(genv("EPISODES", str(_EPISODES_DEFAULT)))))
    except (TypeError, ValueError):
        return _EPISODES_DEFAULT


def episode_pose_sets(boot, seeds, names, *, joint_states=None) -> Dict[int, Dict[str, list]]:
    """``{seed: {raw_mjcf_body_name: [x,y,z, qw,qx,qy,qz]}}`` — boot once per
    seed, settle, and read the settled world poses of ``names``.

    ``boot(seed) -> env`` is injected; the probe passes its ``_boot_seeded``,
    which boots through the same ``instantiate_env_seeded`` path as the live
    scene, so probe and live scene agree per seed. ``names`` is the seed-0
    census, so every row has the same objects. ``settled_object_poses`` keys
    each pose by its raw MJCF body name, which the framework's pose override
    requires (it raises on an alias). When ``joint_states`` is a dict, each
    seed's scene joint qpos is stored in it.

    A seed whose boot raises is left out; the bundle ships the rows that booted.
    """
    import gc

    from robocommons.core.framework import active_framework
    from robocommons.core.measured_prop import settled_object_poses

    out: Dict[int, Dict[str, list]] = {}
    for s in seeds:
        try:
            env = boot(int(s))
            fw = active_framework()
            with suppress(Exception):  # no settle policy — poses are still this seed's layout
                fw.settle(env, strict=False)
            poses = settled_object_poses(fw, env, list(names))
            if joint_states is not None:
                from robocommons.core.scene_assembly import scene_joint_qpos
                joint_states[int(s)] = scene_joint_qpos(env, fw)
            out[int(s)] = poses
            del env
        except Exception:
            continue
    gc.collect()
    return out


# ── Telemetry ────────────────────────────────────────────────────────────────


logger = logging.getLogger(__name__)


def _emit(line: str) -> None:
    # Delegate to the canonical telemetry helper.
    from robocommons.core.session.telemetry import emit_raw as _telemetry_emit_raw
    _telemetry_emit_raw(line)


def _short_id() -> str:
    return uuid.uuid4().hex[:8]
