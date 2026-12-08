"""MCP tools for human-in-the-loop authoring in an MCP client's chat.

The three tools run the same ``SandboxedOrchestrator`` the CLI uses. Each turn
is one tool call, and the human reviews in chat between calls, so no MCP
elicitation support is needed:

    propose_schema(domain, prompt)  -> {schema}          # plan only, no code
        (human edits -> call propose_schema again with the revision folded in)
    author_task(domain, prompt)     -> {ok, validation, bundle_dir, ...}
    modify_task(domain, modification, parent_run_id) -> {ok, ...}   # keeps lineage

``propose_schema`` stops ``author()`` at the plan gate by raising
``PlanGateStop``. Domains load through the CLI's ``load_authoring_domain``, and
results are shaped by ``_val_summary`` / ``_alignment_score`` from
``robocommons.cli.hitl_loop``.

tools/ imports these helpers from robocommons.cli. Ceiling: move them
to the orchestrator layer if a third non-CLI caller appears.
"""
from __future__ import annotations

from contextlib import suppress
import logging
from typing import Any, Dict, Optional, Tuple

from robocommons.core.session.hitl_gates import (
    GateOutcome,
    GateResponse,
    PlanGateStop,
)
from robocommons.core.tool_registry import ToolDefinition, ToolRegistry
from robocommons.authoring.orchestrator import OrchestrationConfig, SandboxedOrchestrator

logger = logging.getLogger(__name__)


def _emit(line: str) -> None:
    from robocommons.core.session.telemetry import emit_raw as _telemetry_emit_raw
    _telemetry_emit_raw(line)


def _resolve_domain(name: str, *, preset: str = "", assets: tuple = (),
                    record_session: bool = False) -> Tuple[Optional[Any], Optional[Dict[str, Any]]]:
    """``(DomainManifest, None)``, or ``(None, {"error": ...})`` when loading fails.

    Uses the CLI's domain loader, so tools get the same manifest the CLI does.
    Its SystemExit on an unknown name becomes an error, not a dead server."""
    try:
        import json
        import os
        from pathlib import Path
        from robocommons.cli.author import _resolve_domain_arg, load_authoring_domain
        from robocommons.core.env import genv
        # The authoring session's domain file, --preset, --asset and workspace
        # pick apply when this is its domain (by declared name or path).
        try:
            opts = json.loads(genv("SESSION_DOMAIN_OPTIONS", "", environ=os.environ) or "{}")
        except ValueError:
            opts = {}
        if record_session:
            opts = {}  # a new authoring session uses only its own options
        if opts.get("manifest") and name == opts.get("name"):
            name = opts["manifest"]
        same = bool(opts.get("manifest")) and (
            Path(_resolve_domain_arg(name)).resolve() == Path(opts["manifest"]).resolve())
        # A tool call must not block on a nested onboarding session; the gate
        # error names /framework-onboarding for the calling session to run.
        dom = load_authoring_domain(
            name, preset=preset or (opts.get("preset", "") if same else ""),
            extra_assets=tuple(assets) or (tuple(opts.get("assets") or ()) if same else ()),
            onboard=False, record_session=record_session)
        if same and opts.get("workspace_binding"):
            dom.metadata["workspace_binding"] = opts["workspace_binding"]
        return dom, None
    except SystemExit as exc:  # unknown domain
        return None, {"error": str(exc)}
    except Exception as exc:  # noqa: BLE001 — surface any load failure as data
        return None, {"error": f"{type(exc).__name__}: {exc}"}


def _build_config(
    *, codegen_best_of_n: int = 1, steer_mode: str = "auto",
) -> OrchestrationConfig:
    """Config for one interactive turn, as in the CLI: one candidate keeps it cheap and linear.

    ``steer_mode`` (auto|add|replace) only affects modify()."""
    return OrchestrationConfig(
        codegen_best_of_n=codegen_best_of_n,
        steer_mode=steer_mode,
    )


def _result_view(result: Any) -> Dict[str, Any]:
    """The result summary shown to the human, shaped like the CLI's post-commit gate view."""
    from robocommons.cli.hitl_loop import _alignment_score, _val_summary
    return {
        "ok": bool(result.ok),
        "semantic_accepted": getattr(result, "semantic_accepted", False),
        "acceptance": (getattr(result, "stage_outcomes", {}) or {}).get("acceptance"),
        "run_id": result.run_id,
        "version_id": result.version_id,
        "bundle_dir": result.run_dir,
        "alignment_score": _alignment_score(result),
        "validation": _val_summary(result),
        "schema": (result.plan.to_dict() if getattr(result, "plan", None) else None),
    }


async def _propose_schema_handler(domain: str, prompt: str) -> Dict[str, Any]:
    """Plan only: return the schema for review without writing a bundle.

    The plan gate captures the schema and raises PlanGateStop, which stops
    author() before code generation. One candidate means one plan."""
    dom, err = _resolve_domain(domain)
    if err:
        return err
    captured: Dict[str, Any] = {}

    def _capture(plan_dict: Dict[str, Any]) -> Dict[str, Any]:
        captured["schema"] = plan_dict
        raise PlanGateStop(GateResponse(outcome=GateOutcome.REJECTED))

    orch = SandboxedOrchestrator(_build_config(), plan_gate=_capture)
    try:
        await orch.author(dom, prompt)
    except PlanGateStop:
        pass
    except Exception as exc:  # noqa: BLE001
        return {"error": f"{type(exc).__name__}: {exc}"}
    _emit(f"[authoring_tool] kind=propose_schema domain={domain} "
          f"got_schema={'schema' in captured}")
    if "schema" not in captured:
        return {"error": "no schema produced (interpret/expand did not reach the "
                         "plan gate — the request may be inventory-infeasible)"}
    return {"schema": captured["schema"],
            "note": "schema only — NOT generated. Review, then call author_task "
                    "to generate, or re-call propose_schema with an edit."}


async def _author_task_handler(domain: str, prompt: str) -> Dict[str, Any]:
    """Generate and validate; the schema was already reviewed via propose_schema."""
    # Starts an authoring session: its tool calls resolve this domain.
    dom, err = _resolve_domain(domain, record_session=True)
    if err:
        return err
    orch = SandboxedOrchestrator(_build_config())
    try:
        result = await orch.author(dom, prompt)
    except Exception as exc:  # noqa: BLE001
        return {"error": f"{type(exc).__name__}: {exc}"}
    _emit(f"[authoring_tool] kind=author_task domain={domain} ok={result.ok}")
    return _result_view(result)


async def _modify_task_handler(
    domain: str,
    modification: str,
    parent_run_id: str = "",
    parent_run_dir: str = "",
    steer_mode: str = "auto",
    preset: str = "",
    assets: Optional[list] = None,
) -> Dict[str, Any]:
    """Re-author a parent task, keeping lineage; no parent means the latest bundle.

    ``steer_mode='replace'`` starts a new task from the modification instead of
    adding it to the parent's request. ``preset`` and ``assets`` (``CLS=path``)
    repeat the parent's --preset and --asset options."""
    # Starts an authoring session: its tool calls resolve this domain and options.
    dom, err = _resolve_domain(domain, preset=preset, assets=tuple(assets or ()),
                               record_session=True)
    if err:
        return err
    orch = SandboxedOrchestrator(_build_config(steer_mode=steer_mode))
    try:
        result = await orch.modify(
            dom, modification,
            parent_run_id=parent_run_id, parent_run_dir=parent_run_dir,
        )
    except Exception as exc:  # noqa: BLE001
        return {"error": f"{type(exc).__name__}: {exc}"}
    _emit(f"[authoring_tool] kind=modify_task domain={domain} steer={steer_mode} "
          f"parent={parent_run_id or parent_run_dir or 'latest'} ok={result.ok}")
    return _result_view(result)


# ---------------------------------------------------------------------------
# Registration
# ---------------------------------------------------------------------------

_AUTHORING_SPECS = [
    ToolDefinition(
        name="propose_schema",
        description=(
            "Multi-turn HITL step 1: interpret a natural-language task request "
            "into a REVIEWABLE task schema (intent, language_instruction, "
            "assets, predicates, goal_state) WITHOUT generating or validating "
            "code (cheap — no codegen, no bundle written). Show the schema to "
            "the human; on an edit, re-call with the revision folded into the "
            "prompt; on approval, call author_task."
        ),
        handler=_propose_schema_handler,
        json_schema={
            "type": "object",
            "properties": {
                "domain": {
                    "type": "string",
                    "description": "Registered domain name or a manifest path.",
                },
                "prompt": {
                    "type": "string",
                    "description": "Natural-language task description. Fold human "
                                   "edits in as 'Revision: ...' and re-call to re-derive.",
                },
            },
            "required": ["domain", "prompt"],
        },
        tags=("hitl", "authoring"),
    ),
    ToolDefinition(
        name="author_task",
        description=(
            "Multi-turn HITL step 2: generate + validate the task from an "
            "approved description (runs the full orchestrator pipeline). "
            "Returns ok, alignment_score, the rich validation verdict "
            "(validator/arbitration/reviewer/visual), and the bundle_dir. "
            "After reviewing, call modify_task to steer or propose_schema for a "
            "new task."
        ),
        handler=_author_task_handler,
        json_schema={
            "type": "object",
            "properties": {
                "domain": {"type": "string", "description": "Domain name or manifest path."},
                "prompt": {"type": "string", "description": "Approved task description."},
            },
            "required": ["domain", "prompt"],
        },
        tags=("hitl", "authoring"),
    ),
    ToolDefinition(
        name="modify_task",
        description=(
            "Multi-turn HITL step 3: modify a just-generated task, carrying "
            "lineage from the parent run. Empty parent_run_id defaults to the "
            "most-recent bundle. Use steer_mode='replace' to PIVOT to a wholly "
            "new task (a wholly different intent) — the "
            "default 'auto' cumulatively steers and would compound the name/intent "
            "on such a pivot. Returns the same verdict shape as author_task."
        ),
        handler=_modify_task_handler,
        json_schema={
            "type": "object",
            "properties": {
                "domain": {"type": "string", "description": "Domain name or manifest path."},
                "modification": {
                    "type": "string",
                    "description": "NL modification of the layout, goal, or language instruction.",
                },
                "parent_run_id": {
                    "type": "string", "default": "",
                    "description": "Parent run id (from author_task's run_id). Empty = latest.",
                },
                "parent_run_dir": {"type": "string", "default": ""},
                "steer_mode": {
                    "type": "string", "enum": ["auto", "add", "replace"], "default": "auto",
                    "description": "auto (default) and add keep the parent's goals and add the "
                                   "change; replace builds the request from the modification alone.",
                },
                "preset": {"type": "string", "default": "",
                           "description": "The parent's --preset, if it used one."},
                "assets": {"type": "array", "items": {"type": "string"}, "default": [],
                           "description": "The parent's --asset entries (CLS=path), if any."},
            },
            "required": ["domain", "modification"],
        },
        tags=("hitl", "authoring"),
    ),
]


def register_authoring_tools(reg: ToolRegistry) -> list[str]:
    """Register the 3 agentic HITL authoring tools. Idempotent."""
    registered: list[str] = []
    for spec in _AUTHORING_SPECS:
        if hasattr(reg, "unregister") and spec.name in getattr(reg, "_tools", {}):
            with suppress(Exception):
                reg.unregister(spec.name)
        reg.register(spec)
        registered.append(spec.name)
    _emit(f"[authoring_tool] registered tools={','.join(registered)} "
          f"count={len(registered)}")
    return registered


__all__ = [
    "register_authoring_tools",
    "_propose_schema_handler",
    "_author_task_handler",
    "_modify_task_handler",
]
