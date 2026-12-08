"""Multi-turn human-in-the-loop authoring on top of the orchestrator and gate router.

One turn:
  description -> plan -> plan gate (G1_PRE_AUTHOR): APPROVE | MODIFY | REJECT
    APPROVE -> author -> validate -> post-commit gate (G4_POST_COMMIT)
    MODIFY  -> fold the edit into the request and re-plan
    REJECT  -> end the turn without writing a bundle
At the post-commit gate, MODIFY steers this task (keeps lineage), REJECT with a
description starts a new task, and APPROVE ends the session.
"""
from __future__ import annotations

import os
from typing import Optional

from robocommons.core.intake.manifest_input import DomainManifest
from robocommons.core.session.hitl_gates import (
    GateName,
    GateOutcome,
    GateResponse,
    MultiGateRouter,
    PlanGateStop,
    StdinGateTransport,
)
from robocommons.authoring.orchestrator import (
    OrchestrationConfig,
    OrchestrationResult,
    SandboxedOrchestrator,
)


def _edit_text(resp: GateResponse) -> str:
    """The edit a MODIFY/REJECT response carries: free text, or its field edits as text."""
    if resp.free_text:
        return resp.free_text.strip()
    if resp.modified_fields:
        return "; ".join(f"set {k} to {v}" for k, v in resp.modified_fields.items())
    return ""


def _goal_replacement(resp: GateResponse) -> str:
    """The new goal when the edit replaces intent/task_description, else ''.

    A new goal starts a fresh task: folding it into modify() would merge the old
    and new goals. Free-text edits stay incremental steers."""
    if resp.outcome != GateOutcome.MODIFIED:
        return ""
    fields = resp.modified_fields or {}
    for k in ("intent", "task_description"):
        if fields.get(k):
            return str(fields[k]).strip()
    return ""


def _mechanical_edit(resp: GateResponse) -> Optional[dict]:
    """The field edits when none of them affects code generation, else None.

    Such edits (e.g. language_instruction, initial_state.subgoals_satisfied) are
    applied to the plan directly, so they are reproducible; anything else is
    re-authored through modify()."""
    if resp.outcome != GateOutcome.MODIFIED:
        return None
    fields = resp.modified_fields or {}
    if not fields or _goal_replacement(resp):
        return None
    from robocommons.core.session.hitl_gates import stages_affected
    if "codegen" in stages_affected(fields):
        return None
    return dict(fields)


def _val_summary(result: OrchestrationResult) -> dict:
    """The validation, review and arbitration results shown at the post-commit gate."""
    so = result.stage_outcomes or {}
    return {
        "ok": result.ok,
        "semantic_accepted": getattr(result, "semantic_accepted", False),
        "acceptance": so.get("acceptance") or {},
        "post_export_review": so.get("post_export_review") or {},
        "semantic_feedback": so.get("semantic_feedback") or {},
        "stage_failed": result.stage_failed,
        "validator": so.get("validator_summary") or so.get("validator") or {},
        "arbitration": result.arbitration or so.get("arbitration") or {},
        "review_flag": result.review_flag,
        "visual": so.get("visual_review") or {},
        "run_dir": result.run_dir,
        "error": (result.error or "")[:300],
    }


def _alignment_score(result: OrchestrationResult):
    """The reviewer's alignment score, else the visual review score."""
    so = result.stage_outcomes or {}
    val = (so.get("validator_summary") or {}).get("alignment_score")
    if val is None:
        val = (so.get("visual_review") or {}).get("score")
    return val


def _with_edits(plan_dict: dict, edits: dict) -> dict:
    """The plan as shown at the plan gate, with pending field edits applied for display."""
    if not edits:
        return plan_dict
    p = {**plan_dict, "metadata": dict(plan_dict.get("metadata") or {}),
         "initial_state": dict(plan_dict.get("initial_state") or {})}
    if "language_instruction" in edits:
        p["language_instruction"] = edits["language_instruction"]
    if "initial_state.subgoals_satisfied" in edits:
        p["initial_state"]["subgoals_satisfied"] = edits["initial_state.subgoals_satisfied"]
    if "workspace_binding" in edits:
        wb = edits["workspace_binding"]
        p["metadata"]["workspace_binding"] = wb if isinstance(wb, dict) else {"ref": str(wb)}
    return p


def _make_approver(router: MultiGateRouter, task_version_id: str = "",
                   edits: Optional[dict] = None):
    """The plan-gate approver installed as ``orchestrator._plan_gate``.

    Asks the human once per turn; internal re-plans reuse that approval. MODIFY
    and REJECT raise PlanGateStop, which unwinds the orchestrator before code
    generation."""
    state = {"approved": False}

    def approve(plan_dict: dict) -> dict:
        if state["approved"]:
            return {"approved": True, "auto": True}
        resp = router.run_gate(
            GateName.G1_PRE_AUTHOR, proposal=_with_edits(plan_dict, edits or {}),
            task_version_id=task_version_id,
        )
        if resp.outcome == GateOutcome.APPROVED:
            state["approved"] = True
            return {"approved": True, "auto": False}
        raise PlanGateStop(resp)

    return approve


async def _author_reviewed(
    orch: SandboxedOrchestrator, router: MultiGateRouter,
    domain: DomainManifest, kind: str, text: str,
    parent: Optional[OrchestrationResult], session_dir: str = "",
    provider_session_id: str = "",
) -> Optional[OrchestrationResult]:
    """Run one task through the plan gate: the result on APPROVE, None on REJECT.

    ``kind`` is 'new' (author) or 'modify' (steer the parent, keeping lineage).
    Field edits that do not affect code go through ``field_edits``; other edits
    are appended to the request. A new goal during 'modify' re-raises
    PlanGateStop so the caller starts a new task."""
    accumulated = text
    edits: dict = {}
    while True:
        orch._plan_gate = _make_approver(router, edits=edits)
        try:
            if kind == "new":
                result = await orch.author(
                    domain, accumulated, session_dir=session_dir,
                    field_edits=edits or None,
                    **({"provider_session_id": provider_session_id} if provider_session_id else {}))
            else:
                result = await orch.modify(
                    domain, accumulated,
                    parent_run_id=(parent.run_id if parent else ""),
                    session_dir=session_dir, field_edits=edits or None,
                )
            return result
        except PlanGateStop as stop:
            if stop.response.outcome == GateOutcome.REJECTED:
                return None
            goal = _goal_replacement(stop.response)
            if goal:
                if kind == "modify":
                    raise  # run_interactive starts a new task for a new goal
                router.transport.announce(f"re-deriving schema from new goal: {goal}")
                accumulated = goal
            elif (mech := _mechanical_edit(stop.response)) is not None:
                router.transport.announce(
                    f"applying {', '.join(mech)} as a native field edit")
                edits.update(mech)
            else:
                edit = _edit_text(stop.response) or "revise the task"
                router.transport.announce(f"re-deriving schema with: {edit}")
                # On 'modify', the ledger saves this turn only on approval,
                # so the accumulated request is recorded once.
                accumulated = f"{accumulated}\n\nRevision: {edit}"
        finally:
            orch._plan_gate = None


def _snapshot_paths(result: OrchestrationResult) -> list:
    if not result.run_dir:
        return []
    snap = os.path.join(result.run_dir, "snapshots")
    if not os.path.isdir(snap):
        return []
    return [os.path.join(snap, f) for f in sorted(os.listdir(snap))
            if f.endswith(".png")]


async def run_interactive(
    domain: DomainManifest,
    config: OrchestrationConfig,
    initial_prompt: str,
    *,
    transport=None,
    max_turns: int = 100,
) -> int:
    """Drive the interactive session; returns a process exit code.

    ``transport`` defaults to the terminal when omitted."""
    # One candidate per turn keeps the interactive turn cheap and linear.
    if config.codegen_best_of_n is None:
        config.codegen_best_of_n = 1
    if config.codegen_best_of_n != 1:
        raise ValueError("Interactive same-session authoring requires codegen_best_of_n=1")

    from robocommons.core.session.artifact_bundle import make_session_dir_name
    # Every turn, including new tasks after a reject, shares one session folder
    # and the router logs under the same id.
    session_dir = make_session_dir_name()

    transport = transport or StdinGateTransport()
    orch = SandboxedOrchestrator(config)
    router = MultiGateRouter(transport, session_id=session_dir)

    parent: Optional[OrchestrationResult] = None
    provider_session_id = ""
    needs_task_boundary = False
    pending: Optional[tuple] = ("new", initial_prompt)
    turns = 0

    while pending is not None and turns < max_turns:
        turns += 1
        kind, text = pending
        if kind == "new" and provider_session_id and needs_task_boundary:
            from robocommons.authoring.factory import build_authoring_agent
            transport.announce("compacting the previous task; continuing the same Claude session")
            try:
                await build_authoring_agent(provider=config.provider).compact_session(provider_session_id)
            except (RuntimeError, OSError, TimeoutError, ValueError) as exc:
                transport.announce(f"task boundary failed; prior session/artifacts retained: {exc}")
                return 1
            needs_task_boundary = False
        if kind == "mechanical":
            # Apply the field edits to the parent and re-validate; no model
            # call, no plan gate.
            router.transport.announce(
                f"applying {', '.join(text)} directly; the task is rebuilt and validated")
            result = await orch.modify(
                domain, "", parent_run_id=(parent.run_id if parent else ""),
                field_edits=text, session_dir=session_dir,
            )
        else:
            try:
                result = await _author_reviewed(
                    orch, router, domain, kind, text, parent, session_dir, provider_session_id)
            except PlanGateStop as stop:
                pending = ("new", _goal_replacement(stop.response))
                continue

        if result is None:
            transport.announce("schema rejected — no task generated this turn")
            pending = _next_task(router, None)
            parent = None
            continue

        if config.provider == "claude_cli":
            current = (result.stage_outcomes.get("code_author") or {}).get("provider_session_id")
            if current:
                provider_session_id = current
                needs_task_boundary = True

        # Post-commit gate: the bundle is already written; the human decides
        # what happens next.
        g4 = router.run_gate(
            GateName.G4_POST_COMMIT,
            proposal=(result.plan.to_dict() if result.plan else None),
            code=result.code or "",
            validation_summary=_val_summary(result),
            alignment_score=_alignment_score(result),
            snapshot_paths=_snapshot_paths(result),
            task_version_id=result.version_id,
            notes=("mechanical validation PASSED — artifacts exported" if result.ok
                   else f"validation FAILED at {result.stage_failed}")
                  + (" · semantically accepted" if getattr(result, "semantic_accepted", False)
                     else " · semantic acceptance NOT established")
                  + (f" · reviewer {result.review_flag}" if result.review_flag else ""),
        )
        from robocommons.bank.search import export_complete
        if result.run_id and result.run_dir and export_complete(result.run_dir):
            parent = result  # only a fully exported task can be steered
        elif kind == "new":
            parent = None  # this task replaced the previous one but exported nothing
        pending = _route_post_commit(g4)
        if parent is None and pending and pending[0] in ("modify", "mechanical"):
            # Nothing was exported, so there is no task to steer: ask for the task again.
            transport.announce("nothing was exported to modify; describe the task to build")
            pending = _next_task(router, None)

    transport.announce("session complete")
    return 0


def _route_post_commit(resp: GateResponse) -> Optional[tuple]:
    """The next turn after the post-commit gate.

    MODIFY steers, REJECT <text> starts a new task, APPROVE ends."""
    if resp.outcome == GateOutcome.MODIFIED:
        goal = _goal_replacement(resp)
        if goal:
            return ("new", goal)
        mech = _mechanical_edit(resp)
        if mech is not None:
            return ("mechanical", mech)
        return ("modify", _edit_text(resp) or "revise the task")
    if resp.outcome == GateOutcome.REJECTED:
        desc = _edit_text(resp)
        return ("new", desc) if desc else None
    return None  # APPROVED or FORKED


def _next_task(router: MultiGateRouter, _prev) -> Optional[tuple]:
    """After a rejected schema, ask for a fresh task description (or end)."""
    resp = router.run_gate(
        GateName.G4_POST_COMMIT, notes="schema rejected — REJECT <new description> or APPROVE to end",
    )
    if resp.outcome == GateOutcome.REJECTED:
        desc = _edit_text(resp)
        return ("new", desc) if desc else None
    return None
