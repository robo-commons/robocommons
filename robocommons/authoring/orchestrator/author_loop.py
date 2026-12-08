"""The author, validate and fix loop for one task, and the bundle it writes.

``_AuthorLoopMixin._author_inner`` runs one request: interpret the natural
language, expand it against the domain manifest into a TaskPlan, pass the plan
gate, then author and validate. Each failed attempt is a replan: the same plan
goes back to the author with the failure context, resuming the author's
provider session. The artifact curator always runs, so a failed run still gets
a bundle. An export failure goes back to the same author with the exact code,
under the same deadline and attempt cap. ``SandboxedOrchestrator`` in
:mod:`robocommons.authoring.orchestrator` inherits the mixin.

Sections, in order:

- Imports and the curation lock: ``_CURATION_LOCK`` serializes curation across
  concurrent best-of-N candidates, which share one ``session_manifest.yaml``.
- The loop: ``_AuthorLoopMixin`` and ``_so``, which resolves the orchestrator
  package facade at call time for stage lookup and dispatch.
- Splitting the wall clock: the reserve for the phases after authoring, and
  the author's share of what remains.
- Declines and checkpoint handoffs: when an author decline is terminal, and
  whether an explicit handoff still matches its code and schema.
- Recovering and retrying a draft: the best recoverable stashed draft, and the
  fingerprint of a candidate and its failure that gates a bounded retry.
"""
from __future__ import annotations


# ── Imports and the curation lock ────────────────────────────────────────────


import sys as _sys_facade
from typing import Any, Dict, Optional

from robocommons.core.env import AUTHOR_WALL_S, genv, task_wall_cap
from robocommons.core.intake.manifest_expander import ManifestExpander, TaskRequest
from robocommons.core.intake.manifest_input import DomainManifest

from robocommons.authoring.orchestrator.config import OrchestrationResult
from robocommons.authoring.orchestrator.failure_context import _summarize_validation_failure

import asyncio as _asyncio_mod
import time as _time_mod

# Serializes curation across concurrent best-of-N candidates, which share one
# session_manifest.yaml. asyncio.Lock binds its loop lazily (py3.10+).
_CURATION_LOCK = _asyncio_mod.Lock()


# ── The loop ─────────────────────────────────────────────────────────────────


class _AuthorLoopMixin:
    async def _author_inner(
        self,
        domain: DomainManifest,
        natural_language: str,
        *,
        pre_resolved_goals: tuple,
        sink: Any,
        steering: Optional[Dict[str, str]] = None,
        _prepared: Optional[tuple] = None,
        _remaining_replans: Optional[int] = None,
    ) -> OrchestrationResult:
        # Steering carries {modification, parent_code, parent_run_id} on a
        # modify() round; empty on a fresh author().
        steering = steering or {}
        # The collector is fresh for author()/modify(), shared across retries.
        # A resumed author may retain an exact failed packet from an earlier round.
        _task_epoch = next((float(e["timestamp"]) for e in getattr(sink, "events", ())
                            if e.get("event") == "SessionStart"), _time_mod.time())
        from robocommons.core.session.event_loop import (
            DoneEvent, StageBegin, StageEnd, emit_event,
        )
        # Force-import the subagents so registry is populated.
        from robocommons.authoring.stages.task_interpreter import TaskInterpreterInputs
        from robocommons.authoring.stages.code_author import CodeAuthorInputs
        from robocommons.authoring.stages.validator import ValidatorInputs
        from robocommons.bank.bundle_writer import BundleInputs

        outcomes: Dict[str, Any] = {}

        if _prepared is not None:
            # Export repair keeps the approved intake and native investigation;
            # it is another author attempt, never a new interpretation/research run.
            request, plan, request_plan, prior_outcomes = _prepared
            from copy import deepcopy
            outcomes = deepcopy(prior_outcomes)
            # A previous pass belongs to its recorded candidate, not new author bytes.
            for key in ("validator", "validator_summary", "artifact_curator", "snapshot_render"):
                outcomes.pop(key, None)
            session_dir = steering["session_dir"]
        else:
            # 1. Interpreter
            await emit_event(StageBegin(stage="orchestrator.task_interpreter"))
            # Structured goals and domain constraints pass through; the
            # session author reads the natural-language request itself.
            interpreter = _so().get_subagent("task_interpreter", "deterministic")
            # A steer mode other than 'auto' goes into the interpreter's
            # metadata; 'auto' adds nothing.
            _interp_meta: Dict[str, Any] = {}
            if steering.get("steer_mode", "auto") not in ("", "auto"):
                _interp_meta["steer_mode"] = steering["steer_mode"]
            interp_result = await _so().dispatch_subagent(
                interpreter,
                TaskInterpreterInputs(
                    domain=domain,
                    natural_language=natural_language,
                    pre_resolved_goals=tuple(pre_resolved_goals),
                    metadata=_interp_meta,
                ),
            )
            outcomes["interpreter"] = {
                "ok": interp_result.ok, "elapsed_s": interp_result.elapsed_s,
            }
            await emit_event(StageEnd(
                stage="orchestrator.task_interpreter", ok=interp_result.ok,
                elapsed_s=interp_result.elapsed_s, error=interp_result.error,
            ))
            if not interp_result.ok:
                await emit_event(DoneEvent(ok=False, error=interp_result.error))
                return OrchestrationResult(
                    ok=False, stage_failed="task_interpreter",
                    error=interp_result.error, stage_outcomes=outcomes,
                )
            request: TaskRequest = interp_result.output

            # Only user steering may replace the request; strip our own failure
            # context from it.
            from dataclasses import replace as _dc_replace
            from robocommons.authoring.intent_ledger import strip_replan_noise
            request = _dc_replace(
                request, natural_language=strip_replan_noise(natural_language))

            # 2. Expander (deterministic — no subagent dispatch needed)
            await emit_event(StageBegin(stage="orchestrator.manifest_expander"))
            try:
                plan = ManifestExpander().expand(domain, task_request=request)
                # Reuse the domain-only preview, not a guessed per-task bill.
                # Structured goals/domain constraints remain explicit requirements.
                _domain_assets = list(
                    (getattr(domain, "metadata", None) or {}).get("domain_assets")
                    or [
                        {
                            "cls": a.cls,
                            "role": a.role,
                            "count": a.count,
                            "properties": dict(a.properties or {}),
                        }
                        for a in (getattr(domain, "assets", None) or ())
                    ]
                )
                plan = _dc_replace(plan, assets=[], metadata={
                    **plan.metadata,
                    "authoring_mode": "session",
                    "domain_assets": _domain_assets,
                })
            except Exception as exc:
                err = f"{type(exc).__name__}: {exc}"
                await emit_event(StageEnd(
                    stage="orchestrator.manifest_expander", ok=False, error=err,
                ))
                await emit_event(DoneEvent(ok=False, error=err))
                return OrchestrationResult(
                    ok=False, stage_failed="manifest_expander",
                    error=err, stage_outcomes=outcomes,
                )
            outcomes["expander"] = {
                "ok": True,
                "goal_predicates": len(plan.predicates),
                "invariant_predicates": len(plan.invariant_predicates),
            }
            await emit_event(StageEnd(
                stage="orchestrator.manifest_expander", ok=True,
            ))
            request_plan = plan  # the request as given; later realizations never change it

            # Strip words from our injected failure text that leaked into the task name.
            if "<previous_plan_failure>" in natural_language:
                _tn = plan.task_name
                _clean = _tn
                for _tok in ("PreviousPlan", "PriorPlan", "PlanFailure",
                             "FailureBlock", "ValidationError"):
                    _clean = _clean.replace(_tok, "")
                if _clean != _tn and _clean not in ("", "Task"):
                    plan = _dc_replace(plan, task_name=_clean)
                    print(
                        f"[interpreter][name-backstop] stripped failure-context "
                        f"leak from task name: {_tn!r} -> {_clean!r}",
                        file=_sys_facade.stderr, flush=True,
                    )

            # 3. Plan gate: auto-approve unless a HITL driver set self._plan_gate.
            # The hook returns the plan_mode dict or raises PlanGateStop, so no
            # bundle is written for an unapproved plan. It is re-entered on every
            # candidate and round, and must prompt only once per turn itself.
            _plan_gate = getattr(self, "_plan_gate", None)
            outcomes["plan_mode"] = (
                _plan_gate(plan.to_dict()) if callable(_plan_gate)
                else {"approved": True, "auto": self.config.auto_approve_plan}
            )

            # 3.4 A new task gets a new session folder; a steer joins the parent's.
            session_dir = steering.get("session_dir", "")
            if not session_dir:
                from robocommons.core.session.artifact_bundle import make_session_dir_name
                session_dir = make_session_dir_name(plan.task_name)
            outcomes["session"] = {"session_dir": session_dir}


        # 4 + 5. Author and validate; each further attempt is a REPLAN that
        # regenerates from the same plan with the failure context.
        # Only a field edit of a parent that touches no codegen stays one-shot.
        from robocommons.core.session.hitl_gates import stages_affected
        _field_edits = steering.get("field_edits") or {}
        _field_only = bool(
            _field_edits
            and (steering.get("parent_code") or steering.get("parent_code_path"))
            and not (steering.get("modification") or steering.get("failure_context"))
            and "codegen" not in stages_affected(_field_edits)
        )
        max_replans = (
            0 if _field_only or not self.config.mechanical_gate
            else (self.config.max_replans if self.config.enable_replan else 0)
        )
        if _remaining_replans is not None:
            max_replans = min(max_replans, _remaining_replans)
        # The parent goals a steer must keep; none when the user replaces the task.
        intent_parent_code = ("" if steering.get("steer_mode") == "replace" else
                              steering.get("_intent_parent_code", steering.get("parent_code", "")))
        failure_context = str(steering.get("failure_context") or "")
        recovery_rounds: list = list((outcomes.get("recovery") or {}).get("rounds") or [])
        seen_failures = set()
        review: Dict[str, Any] = {}
        code = ""
        # The last non-empty code, so a run ending with empty code still ships
        # the failing code rather than an empty task.py.
        _last_nonempty_code = ""
        val_out = None
        schema_error = ""
        rejected_schema = {}
        # Provider session resumed by each replan; a steer starts from the
        # parent's session ('' = cold start). Best-of-N candidates stay isolated.
        _author_session = str(steering.get("parent_session", "") or "")
        # Per-task wall cap over the whole attempt loop (config.wall_seconds
        # bounds only the validator sandbox); each dispatch gets at most what
        # remains.
        _t_task0 = _time_mod.monotonic()
        _wall_cap = task_wall_cap()
        # An export repair passes an absolute deadline and runs on what remains of it.
        try:
            _dl_stamp = float(
                (steering or {}).get("task_deadline_monotonic", "") or 0)
        except (TypeError, ValueError):
            _dl_stamp = 0.0
        if _dl_stamp > 0:
            _wall_cap = max(0.0, _dl_stamp - _t_task0)
        for attempt in range(1 + max_replans):
            # Skip the dispatch if this round's slice would be empty (possible even
            # at attempt 0 on a re-entry) and return the best prior result.
            _rem_pre = _wall_cap - (_time_mod.monotonic() - _t_task0)
            if _wall_exhausted(_rem_pre, _acceptance_reserve_s(plan.domain)):
                print(f"[recovery] wall_exhausted: {max(0.0, _rem_pre):.0f}s "
                      f"of {_wall_cap:.0f}s cap left after {attempt} "
                      f"attempt(s) — author dispatch skipped (deadline near)",
                      flush=True)
                recovery_rounds.append({
                    "decision": "wall_exhausted",
                    "after_attempt": attempt,
                    "remaining_s": round(_rem_pre, 1),
                })
                break
            await emit_event(StageBegin(stage="orchestrator.code_author"))
            # Apply field edits (subgoals, instruction, workspace) to the plan
            # directly, so the compile uses the exact values.
            _fe = _field_edits
            if _fe:
                import dataclasses as _dcfe
                _kw: dict = {}
                if _fe.get("language_instruction"):
                    _kw["language_instruction"] = str(_fe["language_instruction"])
                if "initial_state.subgoals_satisfied" in _fe:
                    _iss = [int(i) for i in (_fe.get("initial_state.subgoals_satisfied") or [])]
                    _kw["initial_state"] = _dcfe.replace(
                        plan.initial_state, subgoals_satisfied=_iss)
                if _fe.get("workspace_binding"):
                    # A token ('counter#2', body name or word) resolved against the
                    # work-surface catalog in plan.metadata; the boot binder verifies it.
                    _wtok = _fe["workspace_binding"]
                    _pmd = dict(getattr(plan, "metadata", None) or {})
                    if isinstance(_wtok, dict):
                        wb = dict(_wtok)
                    else:
                        from robocommons.core.scene_assembly import (
                            resolve_work_surface_token)
                        _row = resolve_work_surface_token(
                            _pmd.get("work_surfaces") or [], _wtok)
                        _wsw = (_pmd.get("workspace_binding") or {}).get(
                            "word")
                        if _row is not None:
                            wb = {"word": _wsw, "body": _row["body"],
                                    "kind": _row["kind"],
                                    "plane_z": round(
                                        float(_row["plane_z"]), 3)}
                            for _lk in ("ref", "label"):
                                if _row.get(_lk):
                                    wb[_lk] = _row[_lk]
                        else:
                            # No match: a word-only binding the binder grounds itself.
                            wb = {"word": str(_wtok)}
                    _kw["metadata"] = {**_pmd, "workspace_binding": wb}
                if _kw:
                    plan = _dcfe.replace(plan, **_kw)
                    # The approved edits are part of the request: the author, the
                    # contract digest and schema binding all read request_plan.
                    _req_kw = dict(_kw)
                    if "initial_state" in _kw:
                        _req_kw["initial_state"] = _dcfe.replace(
                            request_plan.initial_state,
                            subgoals_satisfied=list(_kw["initial_state"].subgoals_satisfied))
                    # Recorded in the contract so schema binding, compile_task_ir
                    # and semantic repair keep them (core.compiler.task_plan).
                    _approved = {k: v for k, v in {
                        "workspace_binding": (_kw.get("metadata") or {}).get("workspace_binding"),
                        "initial_state.subgoals_satisfied": (
                            list(_kw["initial_state"].subgoals_satisfied)
                            if "initial_state" in _kw else None),
                    }.items() if v is not None}
                    _req_meta = dict(request_plan.metadata or {})
                    if "metadata" in _kw:
                        _req_meta["workspace_binding"] = _kw["metadata"]["workspace_binding"]
                    if _approved:
                        _req_meta["approved_field_edits"] = {
                            **(_req_meta.get("approved_field_edits") or {}), **_approved}
                    _req_kw["metadata"] = _req_meta
                    request_plan = _dcfe.replace(request_plan, **_req_kw)
                    print(f"[steer][field-edit] deterministic apply {sorted(_kw)} "
                          f"(no LLM re-derive)", file=_sys_facade.stderr, flush=True)
            code_sa = _so().get_subagent("code_author", "adapter")
            # Only drafts stashed after this instant belong to this dispatch.
            import time as _wall_mod
            _disp_wall_t0 = _wall_mod.time()
            _rem = max(0.0, _wall_cap - (_time_mod.monotonic() - _t_task0))
            # The remainder minus the post-author reserve. _sub_t drives both the
            # kill timeout and the in-session deadline, so they cannot diverge.
            _author_rem = _author_wall_split(
                _rem, _acceptance_reserve_s(plan.domain))
            if _author_rem <= 0:
                recovery_rounds.append({"decision": "wall_exhausted",
                                        "after_attempt": attempt, "remaining_s": _rem})
                break  # Never pass zero: the adapter interprets it as its default timeout.
            _sub_t = _author_rem
            ca_result = await _so().dispatch_subagent(
                code_sa,
                CodeAuthorInputs(
                    plan=request_plan,
                    provider=self.config.provider,
                    max_turns=self.config.max_turns,
                    failure_context=failure_context,
                    modification=steering.get("modification", ""),
                    parent_code=steering.get("parent_code", ""),
                    parent_code_path=steering.get("parent_code_path", ""),
                    session_id=_author_session,
                    session_dir=session_dir,
                    subprocess_timeout_s=_sub_t,
                    outer_completion_reserved=True,
                    mechanical_gate=self.config.mechanical_gate,
                ),
            )
            # Copy the in-session compiler's verdict onto the plan for REPLAN
            # prompts and _check_phase5_success_check.
            _ca_out = ca_result.output
            # Even empty/error results can retain a resumable native conversation.
            _author_session = getattr(_ca_out, "session_id", "") or _author_session
            _irx = (dict(getattr(_ca_out, "ir_expressibility", {}) or {})
                    if _ca_out is not None else {})
            if _irx:
                from dataclasses import replace as _replace_plan
                plan = _replace_plan(
                    plan,
                    metadata={**dict(plan.metadata or {}),
                              "ir_expressibility": _irx},
                )
                _auth_schema = getattr(_ca_out, "task_schema", None)
                if isinstance(_auth_schema, dict) and not getattr(_ca_out, "candidate_handoff", None):
                    _meta = {**dict(_auth_schema.get("metadata") or {}),
                             "ir_expressibility": _irx}
                    _ca_out = _replace_plan(
                        _ca_out,
                        task_schema={**_auth_schema, "metadata": _meta},
                    )
                    ca_result = _replace_plan(ca_result, output=_ca_out)
            # Headline here; the full review goes to alignment.json below.
            review = {}
            if ca_result.output is not None:
                review = dict(getattr(ca_result.output, "review", {}) or {})
            outcomes["code_author"] = {
                "ok": bool(ca_result.ok and getattr(ca_result.output, "ok", False)),
                "elapsed_s": ca_result.elapsed_s,
                "cost_usd": getattr(ca_result.output, "cost_usd", 0.0),
                "provider_metrics": dict(getattr(ca_result.output, "provider_metrics", {}) or {}),
                "via": "llm",  # telemetry only
                "provider_session_id": _author_session,
                "review_verdict": review.get("verdict"),
                "review_score": review.get("score"),
                "candidate_handoff": dict(getattr(_ca_out, "candidate_handoff", {}) or {}),
                "attempt": attempt + 1,
            }
            outcomes.setdefault("author_attempts", []).append(dict(outcomes["code_author"]))
            await emit_event(StageEnd(
                stage="orchestrator.code_author", ok=ca_result.ok,
                elapsed_s=ca_result.elapsed_s, error=ca_result.error,
            ))
            # ca_result.ok is dispatch-level and is True even for empty code. Empty
            # code is unrecoverable; rejected non-empty code still goes to the validator.
            _ca_out = ca_result.output
            _author_err = ca_result.error or (
                getattr(_ca_out, "error", None) if _ca_out is not None
                else None
            ) or "code_author returned empty code"
            handoff_error = _explicit_handoff_error(_ca_out, plan.task_name)
            if handoff_error:
                recovery_rounds.append({"decision": "invalid_candidate_handoff",
                                        "after_attempt": attempt + 1})
                outcomes["recovery"] = {"rounds": recovery_rounds, "recovered": False}
                await emit_event(DoneEvent(ok=False, error=handoff_error))
                return OrchestrationResult(
                    ok=False, stage_failed="code_author", error=handoff_error,
                    plan=plan, session_dir=session_dir, stage_outcomes=outcomes)
            pending_handoff = ((getattr(_ca_out, "candidate_handoff", {}) or {})
                               .get("status") == "pending_validation")
            if pending_handoff:
                # A refusal or timeout is no verdict on this pair: validate it here
                # rather than adopting an older draft.
                recovery_rounds.append({"decision": "pending_candidate_validation",
                                        "after_attempt": attempt + 1})
            if not pending_handoff and (not ca_result.ok or _ca_out is None
                    or not (getattr(_ca_out, "code", "") or "").strip()):
                # A decline citing measured infeasibility is terminal; an uncited
                # decline still gets salvage and REPLAN below.
                if _author_decline_terminal(_author_err):
                    # The author's evidence travels in result.error.
                    print(f"[recovery] author decline cites measured "
                          f"validator conviction — terminal structured "
                          f"decline (salvage/REPLAN/RE_DECOMPOSE "
                          f"skipped): {_author_err[:300]}", flush=True)
                    recovery_rounds.append({
                        "decision": _TERMINAL_DECLINE_DECISION,
                        "after_attempt": attempt + 1,
                        "via": "author_decline_validator_cited",
                    })
                    outcomes["recovery"] = {"rounds": recovery_rounds,
                                            "recovered": False}
                    await emit_event(DoneEvent(ok=False, error=_author_err))
                    return OrchestrationResult(
                        ok=False, stage_failed="code_author",
                        error=_author_err, plan=plan,
                        session_dir=session_dir,
                        stage_outcomes=outcomes,
                    )
                # Recover only from this task's own record, not a same-named older task.
                try:
                    _sd = _load_salvaged_draft(
                        str(plan.task_name), _disp_wall_t0,
                        plan=request_plan,
                        session_id=getattr(_ca_out, "session_id", "") or _author_session,
                        strict_selection=True)
                except ValueError as exc:
                    handoff_error = str(exc)
                    recovery_rounds.append({"decision": "invalid_candidate_handoff",
                                            "after_attempt": attempt + 1})
                    outcomes["recovery"] = {"rounds": recovery_rounds, "recovered": False}
                    await emit_event(DoneEvent(ok=False, error=handoff_error))
                    return OrchestrationResult(
                        ok=False, stage_failed="code_author", error=handoff_error,
                        plan=plan, session_dir=session_dir, stage_outcomes=outcomes)
                if _sd is None:
                    # Keep a prior attempt's code and verdict so the curator still
                    # writes a bundle.
                    if _last_nonempty_code:
                        outcomes["code_author"]["terminal_dispatch_error"] = (
                            _author_err[:300])
                        recovery_rounds.append({
                            "decision": "author_dispatch_failed_kept_prior",
                            "after_attempt": attempt + 1,
                        })
                        break
                    await emit_event(DoneEvent(ok=False, error=_author_err))
                    return OrchestrationResult(
                        ok=False, stage_failed="code_author",
                        error=_author_err, plan=plan,
                        stage_outcomes=outcomes,
                    )
                print(f"[author_loop] salvaged_draft task="
                      f"{plan.task_name} ok={_sd.get('ok')} "
                      f"(author dispatch died: {_author_err[:120]})",
                      flush=True)
                from types import SimpleNamespace as _SNS
                try:
                    # StageResult is frozen: rebind, never mutate.
                    import dataclasses as _dc_salvage
                    ca_result = _dc_salvage.replace(
                        ca_result, ok=True, error=None,
                        output=_SNS(
                            code=_sd.get("code") or "",
                            task_schema=dict(_sd.get("schema") or {}),
                            goal_state_code="",
                            session_id=getattr(_ca_out, "session_id", "") or _author_session,
                        ),
                    )
                    # Records the salvage next to the dispatch's ok=False.
                    outcomes["code_author"]["salvaged"] = True
                except Exception as _salvage_exc:
                    # Corrupt stash entry (e.g. non-mapping schema); log it.
                    print(f"[author_loop] salvage_rebind_failed task="
                          f"{plan.task_name} "
                          f"{type(_salvage_exc).__name__}: {_salvage_exc}",
                          flush=True)
                    # Same retention as the no-stash path above.
                    if _last_nonempty_code:
                        outcomes["code_author"]["terminal_dispatch_error"] = (
                            _author_err[:300])
                        recovery_rounds.append({
                            "decision": "author_dispatch_failed_kept_prior",
                            "after_attempt": attempt + 1,
                        })
                        break
                    await emit_event(DoneEvent(ok=False, error=_author_err))
                    return OrchestrationResult(
                        ok=False, stage_failed="code_author",
                        error=_author_err, plan=plan,
                        stage_outcomes=outcomes,
                    )
            code = ca_result.output.code
            from robocommons.core.compiler.task_plan import TaskPlan, bind_authored_schema_to_plan
            rejected_schema = dict(ca_result.output.task_schema or {})
            try:
                plan = TaskPlan.from_dict(bind_authored_schema_to_plan(
                    rejected_schema, request_plan.to_dict()))
            except (TypeError, ValueError) as exc:
                import json
                schema_error = f"authored_task_schema_invalid: {exc}"
                failure_context = (
                    f"{schema_error}\nRepair the complete TaskPlan schema for the "
                    "retained draft; preserve the original intent and domain constraints. "
                    "Submit the corrected schema and code together to validate_task_draft.\n"
                    f"<rejected_task_schema>{json.dumps(rejected_schema, default=str)}"
                    "</rejected_task_schema>")
                steering = {**steering, "parent_code": code, "parent_code_path": ""}
                _last_nonempty_code = code
                fingerprint = _repair_fingerprint(code, rejected_schema, error=schema_error)
                repeated = fingerprint in seen_failures
                seen_failures.add(fingerprint)
                recovery_rounds.append({
                    "decision": ("no_progress" if repeated else
                                 "schema_repair" if attempt < max_replans else "schema_repair_exhausted"),
                    "after_attempt": attempt + 1, "error": schema_error,
                    "failure_fingerprint": fingerprint,
                    "stop_reason": "no_progress" if repeated else
                                   "repair_limit" if attempt >= max_replans else None,
                })
                if repeated:
                    break
                continue  # The existing author attempt/deadline bounds this repair.
            schema_error = ""
            # Rename the authored class to the plan's task_name, which every
            # later gate expects.
            _authored = (getattr(ca_result.output, "task_schema", {})
                         or {}).get("task_name", "")
            if (_authored and _authored != plan.task_name
                    and f"class {plan.task_name}" not in code
                    and f"class {_authored}" in code):
                import re as _renorm
                code = _renorm.sub(
                    rf"\b{_renorm.escape(_authored)}\b",
                    plan.task_name, code,
                )
                print(
                    f"[codegen][normalize] authored class {_authored!r} "
                    f"renamed to plan task_name {plan.task_name!r}",
                    file=_sys_facade.stderr, flush=True,
                )
            # Registry-booted frameworks (molmo @register_config) need a config
            # beside the task; a no-op otherwise.
            from robocommons.core.compiler.scene_compiler import splice_companions
            code = splice_companions(code, plan.task_name)

            await emit_event(StageBegin(stage="orchestrator.validator"))
            if code and code.strip():
                _last_nonempty_code = code
            val_sa = _so().get_subagent("validator", "adapter")
            val_result = await _so().dispatch_subagent(
                val_sa,
                ValidatorInputs(
                    plan=plan, code=code,
                    reuse_failed_since_epoch=_task_epoch,
                    # Judge the schema the author returned, as validate_task_draft did.
                    authored_schema=(
                        (getattr(ca_result.output, "task_schema", None) or None)
                        if (ca_result is not None
                            and ca_result.output is not None) else None
                    ),
                    cpu_seconds=self.config.cpu_seconds,
                    # Only the remaining task budget, not a fresh wall.
                    wall_seconds=min(
                        self.config.wall_seconds,
                        max(60.0, _wall_cap
                            - (_time_mod.monotonic() - _t_task0)),
                    ),
                    # The absolute task deadline also caps each sandbox phase.
                    deadline_monotonic=_t_task0 + _wall_cap,
                ),
            )
            val_out = val_result.output
            outcomes["validator"] = {
                # val_result.ok only means the call returned; rank on val_out.ok.
                "ok": bool(val_out and val_out.ok),
                "subagent_ok": val_result.ok,
                "elapsed_s": val_result.elapsed_s,
                "attempt": attempt + 1,
            }
            await emit_event(StageEnd(
                stage="orchestrator.validator", ok=val_result.ok,
                elapsed_s=val_result.elapsed_s,
                error=getattr(val_out, "error", None) if val_out else None,
            ))

            if val_out and val_out.ok:
                # The fix loop may have edited the code; ship the validated version.
                if getattr(val_out, "final_code", ""):
                    code = val_out.final_code
                break  # validated — leave the recovery loop

            # The author already reconsidered and declined this exact pair: keep the
            # failed verdict and stop. Unresolved is not infeasible.
            handoff = getattr(ca_result.output, "candidate_handoff", {}) or {}
            from robocommons.core.task_runtime import digest
            if (val_out is not None and handoff.get("decline_reconsidered") is True
                    and isinstance(handoff.get("decline"), dict)
                    and handoff["decline"].get("reason")
                    and digest(code) == handoff.get("code_sha256")
                    and digest(getattr(val_out, "final_code", "") or code) == handoff.get("code_sha256")
                    and digest(ca_result.output.task_schema) == handoff.get("schema_sha256")):
                # Compare against the schema as bound to the plan, since binding adds defaults.
                from robocommons.core.compiler.task_plan import bind_authored_schema_to_plan
                try:
                    bound_schema = bind_authored_schema_to_plan(
                        ca_result.output.task_schema, plan.to_dict())
                except (ValueError, TypeError):
                    bound_schema = None
                if digest(getattr(val_out, "final_schema", None) or ca_result.output.task_schema) in (
                        handoff.get("schema_sha256"), digest(bound_schema)):
                    recovery_rounds.append({"decision": "author_declined_unresolved",
                                            "stop_reason": "reconsidered_decline",
                                            "after_attempt": attempt + 1})
                    break

            # Failures that new code cannot fix (measured decline, environment,
            # resource budget) skip REPLAN.
            from robocommons.validation.recovery import should_suppress_replan as _ssr
            if _ssr(val_out):
                print(
                    "[recovery] REPLAN suppressed: failure is not "
                    "code-shaped (measured decline / environment / resource "
                    "budget) — regenerated code faces the identical fate; "
                    "failing loud with the culprit named",
                    flush=True,
                )
                recovery_rounds.append({
                    "decision": "replan_suppressed_non_code",
                    "after_attempt": attempt + 1,
                })
                break  # fall through with the named failure

            fingerprint = _repair_fingerprint(
                getattr(val_out, "final_code", "") or code,
                getattr(val_out, "final_schema", None) or
                getattr(ca_result.output, "task_schema", {}), val_out)
            repeated = fingerprint in seen_failures
            seen_failures.add(fingerprint)
            if repeated or attempt >= max_replans:
                recovery_rounds.append({
                    "decision": "no_progress" if repeated else "repair_limit",
                    "after_attempt": attempt + 1,
                    "failure_fingerprint": fingerprint,
                })
                break

            # REPLAN: the next round designs around this failure summary.
            failure_context = _summarize_validation_failure(val_out)
            # The failing candidate becomes the next parent (resume can expire).
            # Its path is used only if the file still equals parent_code.
            candidate_path = (getattr(val_out, "experiment", None) or {}).get("code_path")
            steering = {**steering, "parent_code":
                        getattr(val_out, "final_code", "") or code,
                        "parent_code_path": candidate_path if isinstance(candidate_path, str) else ""}
            # Telemetry only; does not change the decision.
            from robocommons.validation.recovery import (
                RecoveryStrategy,
                note_recovery as _note_rec2,
            )
            _note_rec2(
                RecoveryStrategy.REPLAN, attempt + 1, max_replans,
                detail=failure_context[:120],
            )
            recovery_rounds.append({
                "decision": "replan",
                "after_attempt": attempt + 1,
                "fix_attempts_used": getattr(
                    val_out, "fix_attempts_used", 0,
                ) if val_out else 0,
                "failure_context_chars": len(failure_context),
                "failure_fingerprint": fingerprint,
            })
            await emit_event(StageEnd(
                stage="orchestrator.recovery_replan", ok=True,
                error=failure_context[:200],
            ))

        if recovery_rounds:
            outcomes["recovery"] = {
                "rounds": recovery_rounds,
                "recovered": bool(val_out and val_out.ok),
            }
        if schema_error:
            await emit_event(DoneEvent(ok=False, error=schema_error))
            return OrchestrationResult(
                ok=False, stage_failed="code_author", error=schema_error,
                code=code, task_schema=rejected_schema, plan=request_plan,
                session_dir=session_dir, stage_outcomes=outcomes)
        # The wall ran out before any code was authored; never export an empty task.
        if not (code or _last_nonempty_code):
            error = "wall_exhausted: no task authored before the deadline"
            await emit_event(DoneEvent(ok=False, error=error))
            return OrchestrationResult(
                ok=False, stage_failed="code_author", plan=plan,
                session_dir=session_dir, error=error, stage_outcomes=outcomes)
        validation_summary: Dict[str, Any] = {}
        if val_out is not None:
            validation_summary = {
                "ok": val_out.ok, "verdict": val_out.verdict,
                "phases_completed": val_out.phases_completed,
                "fix_attempts_used": val_out.fix_attempts_used,
                "timeline": val_out.timeline,
            }
        # For the best-of-N rank key.
        outcomes["validator_summary"] = {
            "fix_attempts_used": (
                getattr(val_out, "fix_attempts_used", 0) if val_out else 0
            ),
        }

        # Review consumes the exported bundle later, under its own deadline.
        _schema_dict: Dict[str, Any] = {}
        try:
            if ca_result is not None and ca_result.output is not None:
                _schema_dict = dict(
                    getattr(ca_result.output, "task_schema", {}) or {}
                )
            if not _schema_dict:
                import dataclasses as _dc
                _schema_dict = _dc.asdict(plan)
        except Exception:
            _schema_dict = {"task_name": getattr(plan, "task_name", "?")}
        review_flag = ("review_pending" if getattr(self.config, "semantic_gate", False)
                       else "review_not_requested")

        # The orchestrator cannot attest that the code matches the intent, so
        # intent is always reported as unvalidated.
        if validation_summary is not None:
            _iv = "authored_unvalidated"
            validation_summary["intent_validation"] = _iv
            if isinstance(outcomes.get("validator_summary"), dict):
                outcomes["validator_summary"]["intent_validation"] = _iv

        # Initial and goal PNG snapshots; an error yields empty bytes (no PNG).
        def _render_snapshots(src_code: str) -> Dict[str, bytes]:
            renders: Dict[str, bytes] = {}
            # Render on pass and fail alike: a failing run needs a picture too.
            # Unsettled scenes still render; uncompilable code yields no PNG.
            if not src_code:
                return renders
            try:
                # Package the exact validated images, not another sampled world.
                from pathlib import Path
                from robocommons.validation.snapshot_rendering import (
                    review_evidence_error,
                    SNAPSHOT_VIEWS,
                )
                _states = ({phase: val_out.snapshot_probes[phase]["render_state"]
                            for phase in ("initial", "goal")}
                           if val_out and all(
                               (val_out.snapshot_probes.get(phase) or {}).get("render_state")
                               for phase in ("initial", "goal")) else None)
                reviewed = _load_salvaged_draft(
                    plan.task_name, 0,
                    request_plan,
                    session_id=_author_session)
                if (_states and reviewed and reviewed.get("code") == src_code
                        and all(p in (reviewed.get("review_evidence", {}).get("snapshots") or {})
                                for p in SNAPSHOT_VIEWS)
                        and not review_evidence_error(reviewed, states=_states)):
                    evidence = reviewed["review_evidence"]
                    outcomes["snapshot_render"] = {"reused_validated_evidence": True,
                                                    **evidence.get("notes", {})}
                    return {phase: Path(evidence["snapshots"][phase]).read_bytes()
                            for phase in SNAPSHOT_VIEWS}
                from robocommons.validation.snapshot_rendering import render_state_to_png_bytes
                # Render in the same workspace the validator used; None if unknown.
                _ws_render = None
                try:
                    from robocommons.validation.geometric_audit import lookup_workspace_from_schema
                    # The full plan carries metadata.workspace, as the validator reads
                    # it; a name-only lookup misses domains not in DomainRegistry.
                    _schema_for_ws = plan.to_dict() if hasattr(plan, "to_dict") else {}
                    if isinstance(_schema_for_ws, dict):
                        _schema_for_ws.setdefault("domain", getattr(domain, "domain", None))
                    _xr, _yr = lookup_workspace_from_schema(_schema_for_ws)
                    if _xr is not None and _yr is not None:
                        _ws_render = (tuple(_xr), tuple(_yr))
                except Exception:
                    _ws_render = None
                task_name = plan.task_name
                # One boot restores the measured states (a seed alone cannot fix
                # asset variants or fixture poses). Without captured states, fall
                # back to per-phase builds, which are diagnostic only.
                from robocommons.validation.snapshot_rendering import render_initial_and_goal_png_bytes
                _both = render_initial_and_goal_png_bytes(
                    code=src_code, task_name=task_name,
                    workspace=_ws_render, seed=0,
                    states=_states,
                )
                if _states is None and not any((_both.get(p) or (None, None))[0]
                           for p in ("initial", "goal")):
                    _both = {}
                    for phase_name, call_goal in (
                            ("initial", False), ("goal", True)):
                        _both[phase_name] = render_state_to_png_bytes(
                            code=src_code, task_name=task_name,
                            phase=phase_name, call_goal_hook=call_goal,
                            workspace=_ws_render, seed=0,
                        )
                for phase_name in SNAPSHOT_VIEWS:
                    png, err = _both.get(phase_name) or (None, None)
                    if png:
                        renders[phase_name] = png
                        if err:  # a note on success, e.g. rig → auto-frame fallback
                            outcomes.setdefault(
                                "snapshot_render", {})[phase_name] = err
                    elif err:
                        outcomes.setdefault("snapshot_render", {})[phase_name] = err
            except Exception as exc:
                outcomes.setdefault("snapshot_render", {})["error"] = (
                    f"{type(exc).__name__}: {exc}"
                )
            return renders

        snapshot_renders = _render_snapshots(code)
        visual: Dict[str, Any] = {}
        _validator_ok = bool(val_out and val_out.ok)
        # Review is post-export and advisory; deterministic intent checks remain.

        # On a steer, an asset the parent's `_check_*` constrained must stay
        # constrained in the child's `_success()`. Always reported; fails the
        # commit when the INTENT_GATE setting is on (the default).
        _intent_regressed = False
        _parent_code = intent_parent_code or ""
        if _parent_code and code:
            try:
                from robocommons.validation.authoring_checks.intent_contract import (
                    detect_intent_regression,
                    asset_tokens_from_plan,
                )
                _ir = detect_intent_regression(
                    _parent_code, code, asset_tokens_from_plan(plan),
                )
                outcomes["intent_regression"] = _ir
                _intent_regressed = bool(_ir.get("regressed"))
                if _intent_regressed:
                    print(
                        f"[intent][regression] vanished_assets={_ir['vanished_assets']} "
                        f"methods={[r['method'] for r in _ir['regressed']]} "
                        f"gate={'on' if self._intent_gate_enabled() else 'surfaced'}",
                        file=_sys_facade.stderr, flush=True,
                    )
            except Exception as exc:
                outcomes["intent_regression"] = {"error": f"{type(exc).__name__}: {exc}"}

        # Every asset a `_check_*` verifies should be placed by the goal setup.
        # Reported only: asset-level matching misses list/variant placement.
        if code:
            try:
                from robocommons.validation.authoring_checks.intent_contract import (
                    detect_goal_predicate_consistency,
                    asset_tokens_from_plan,
                )
                _gc = detect_goal_predicate_consistency(
                    code, asset_tokens_from_plan(plan),
                )
                outcomes["goal_predicate_consistency"] = _gc
                if _gc.get("unsatisfied"):
                    print(
                        f"[intent][goal_consistency] checked-but-unplaced="
                        f"{_gc['unsatisfied']} (surfaced)",
                        file=_sys_facade.stderr, flush=True,
                    )
            except Exception as exc:
                outcomes["goal_predicate_consistency"] = {"error": f"{type(exc).__name__}: {exc}"}

        # The validator's success-check phase measures the real goal with the
        # full success check. Nothing here compares initial relations: the
        # initial placement may set up the opposite relations on purpose so the
        # goal starts false.
        _final_ok = _validator_ok and not (
            self._intent_gate_enabled() and _intent_regressed
        )
        _final_err = (
            val_out.error if (val_out and not val_out.ok)
            else ("intent_regression" if (_validator_ok and self._intent_gate_enabled() and _intent_regressed)
                  else None)
        )

        # 6. Artifact curator: always runs, so a failed run still gets a bundle.
        curator = _so().get_subagent("artifact_curator", "adapter")
        # Prefer the code the validator actually judged.
        _persist_code = (
            (getattr(val_out, "final_code", "") if val_out else "")
            or code or _last_nonempty_code
        )
        async with _CURATION_LOCK:
            cur_result = await _so().dispatch_subagent(
            curator,
            BundleInputs(
                plan=plan, code=_persist_code,
                task_schema=(
                    (getattr(val_out, "final_schema", None) or _schema_dict)
                    if val_out is not None else _schema_dict
                ),
                # A steer that dropped a parent goal is exported as failed, so
                # search does not offer it.
                validation=({**validation_summary, "verdict": "fail", "intent_regression": True}
                            if (self._intent_gate_enabled() and _intent_regressed)
                            else validation_summary),
                provider=self.config.provider,
                natural_language=natural_language,
                lineage_root=self.config.lineage_root,
                # snapshot_probes: each phase's raw probe, keyed by snapshot name.
                # snapshot_renders: initial + goal PNG bytes captured above.
                # review_data: reviewer verdict + validation headline.
                # event_log: drained CollectingEventSink.
                snapshot_probes=(
                    val_out.snapshot_probes if val_out else {}
                ),
                snapshot_renders=snapshot_renders,
                review_data={
                    "reviewer": review,
                    "status": ("pending" if getattr(self.config, "semantic_gate", False)
                               else "not_requested"),
                    "gates_export": False,
                    "semantic_accepted": False,
                    "validation": {
                        "verdict": validation_summary.get("verdict", ""),
                        "ok": validation_summary.get("ok"),
                        "fix_attempts_used": validation_summary.get(
                            "fix_attempts_used", 0,
                        ),
                    },
                    # review_pending or review_not_requested at export time.
                    "review_flag": review_flag,
                    # VLM verdict on the rendered snapshots.
                    "visual": visual,
                },
                # Keep the shared session history; each candidate bundle gets
                # only its own terminal event, appended after curation below.
                event_log=[ev for ev in sink.events if ev.get("event") != "DoneEvent"],
                repro=self._build_repro(domain, natural_language),
                provider_session_id=_author_session,
                parent_run_id=steering.get("parent_run_id", ""),
                modification=steering.get("modification", ""),
                session_dir=session_dir,
            ),
        )
        cur_out = cur_result.output
        _curator_ok = bool(cur_result.ok and cur_out and cur_out.ok)
        _curator_error = getattr(cur_out, "error", None) or cur_result.error
        outcomes["artifact_curator"] = {
            "ok": _curator_ok, "elapsed_s": cur_result.elapsed_s,
            "error": _curator_error,
        }
        # Read by the best-of-N rank and the CLI's final JSON.
        if cur_out is not None and getattr(cur_out, "artifact_completeness", None):
            outcomes["artifact_curator"]["completeness"] = (
                cur_out.artifact_completeness
            )

        # Acceptance includes export: an export failure goes back to the same
        # author with the exact code, under the same deadline and attempt cap.
        if _final_ok and not _curator_ok:
            remaining = _t_task0 + _wall_cap - _time_mod.monotonic()
            can_repair = (attempt < max_replans and not _wall_exhausted(
                remaining, _acceptance_reserve_s(plan.domain)))
            import hashlib
            export_failure = {
                "stage": "artifact_curator", "error": _curator_error,
                "code_sha256": hashlib.sha256(_persist_code.encode()).hexdigest(),
                "mechanical_validation": dict(outcomes.get("validator") or {}),
                "provider_session_id": _author_session,
                "run_id": getattr(cur_out, "run_id", ""),
                "version_id": getattr(cur_out, "version_id", ""),
                "artifact_completeness": getattr(cur_out, "artifact_completeness", {}) or {},
                "run_dir": getattr(cur_out, "run_dir", ""),
                "task_schema": (getattr(val_out, "final_schema", None) or _schema_dict),
            }
            outcomes.setdefault("export_attempts", []).append(export_failure)
            recovery_rounds.append({"decision": "export_repair" if can_repair else "export_repair_exhausted",
                                    "after_attempt": len(outcomes.get("author_attempts", [])),
                                    "stop_reason": None if can_repair else
                                    "repair_limit" if attempt >= max_replans else "wall_exhausted"})
            outcomes["recovery"] = {"rounds": recovery_rounds, "recovered": False}
            if can_repair:
                import json
                repaired = await self._author_inner(
                    domain, natural_language, pre_resolved_goals=pre_resolved_goals, sink=sink,
                    steering={**steering, "session_dir": session_dir,
                              "parent_session": _author_session,
                              "parent_code": _persist_code, "parent_code_path": "",
                              "_intent_parent_code": intent_parent_code,
                              "task_deadline_monotonic": str(_t_task0 + _wall_cap),
                              "failure_context": "Export failed after mechanical validation. "
                              "Repair the exact candidate and native resource declarations; "
                              "preserve the original request and revalidate changed bytes before export.\n"
                              + json.dumps(export_failure, ensure_ascii=False, default=str)},
                    _prepared=(request, plan, request_plan, outcomes),
                    _remaining_replans=max_replans - attempt - 1,
                )
                if repaired.code:
                    return repaired
                # A failed repair keeps the previous bundle and its exact code.
                from dataclasses import replace
                repaired.stage_outcomes["repair_failure"] = {
                    "stage_failed": repaired.stage_failed, "error": repaired.error,
                    "retained_code_sha256": export_failure["code_sha256"],
                }
                for key in ("validator", "validator_summary", "artifact_curator", "snapshot_render"):
                    if key in outcomes:
                        repaired.stage_outcomes[key] = outcomes[key]
                return replace(
                    repaired, ok=False, plan=plan, code=_persist_code,
                    task_schema=dict(export_failure["task_schema"]),
                    run_id=getattr(cur_out, "run_id", ""), run_dir=getattr(cur_out, "run_dir", ""),
                    version_id=getattr(cur_out, "version_id", ""), session_dir=session_dir,
                    error=f"{_curator_error}; export repair stopped: {repaired.error}",
                    review_flag=review_flag,
                )

        _ok = bool(_final_ok) and _curator_ok
        _stage_failed = None
        if not _ok:
            if not _validator_ok:
                _stage_failed = "validator"
            elif self._intent_gate_enabled() and _intent_regressed:
                _stage_failed = "intent_regression"
            elif not _curator_ok:
                _stage_failed = "artifact_curator"
            else:
                _stage_failed = "validator"

        _err = _final_err or _curator_error
        # A wall-exhausted skip at attempt 0 leaves no error; name it.
        if not _ok and not _err and any(
                r.get("decision") == "wall_exhausted"
                for r in recovery_rounds):
            _err = ("wall_exhausted: task deadline near — author round "
                    "skipped (no useful wall left)")
        # The terminal event is known only after curation; append it to the bundle's stream.
        done = DoneEvent(ok=_ok, error=_err)
        await emit_event(done)
        if cur_out and cur_out.run_dir:
            import json
            from dataclasses import asdict
            from pathlib import Path
            try:
                with (Path(cur_out.run_dir) / "events/stream.jsonl").open("a") as stream:
                    stream.write(json.dumps({"event": "DoneEvent", **asdict(done)}) + "\n")
            except OSError as exc:
                outcomes["event_log_error"] = str(exc)
        return OrchestrationResult(
            ok=_ok,
            stage_failed=_stage_failed,
            plan=plan, code=_persist_code,
            task_schema=dict((getattr(val_out, "final_schema", None) or _schema_dict)
                             if val_out is not None else _schema_dict),
            run_id=cur_out.run_id if cur_out else "",
            run_dir=cur_out.run_dir if cur_out else "",
            version_id=cur_out.version_id if cur_out else "",
            session_dir=session_dir,
            error=_err,
            stage_outcomes=outcomes,
            review_flag=review_flag,
            # Validator-vs-visual arbitration, if a stage recorded one.
            arbitration=outcomes.get("arbitration"),
        )


def _so():
    """Return the orchestrator package module resolved at call time."""
    return _sys_facade.modules["robocommons.authoring.orchestrator"]


# ── Splitting the wall clock ─────────────────────────────────────────────────


def _acceptance_reserve_s(domain: str = "") -> float:
    """Seconds to reserve for post-author phases, from the same estimate the session clock uses."""
    from robocommons.core.tool_costs import completion_reserve_s
    return sum(completion_reserve_s(domain).values())


def _author_wall_split(rem: float, reserve: float,
                       capped: bool = True) -> float:
    """Author seconds left after ``reserve``, capped by the ``CODEGEN_WALL_S`` setting.

    capped=False ignores the cap; it is used for admission only.
    """
    out = max(0.0, rem - reserve)
    if not capped:
        return out
    # Cap each round's slice (default AUTHOR_WALL_S, 0 = uncapped); a malformed
    # value counts as uncapped rather than failing the task.
    try:
        knob = float(genv("CODEGEN_WALL_S", str(AUTHOR_WALL_S)) or "0")
    except (TypeError, ValueError):
        knob = 0.0
    return min(out, knob) if knob > 0 else out


def _wall_exhausted(rem: float, reserve: float) -> bool:
    """Refuse only when no author time remains after the completion reserve."""
    return _author_wall_split(rem, reserve, capped=False) <= 0


# ── Declines and checkpoint handoffs ─────────────────────────────────────────


# Error prefixes that mark a structured author decline.
_AUTHOR_DECLINE_PREFIXES = (
    "measured_infeasible: author declined",
    "author_declined:",
)


# The recovery-round decision recorded for a terminal, evidence-citing decline.
_TERMINAL_DECLINE_DECISION = "replan_suppressed_non_code"


def _author_decline_terminal(author_err: str) -> bool:
    """True when a structured author decline cites a measured infeasibility.

    Such a decline is terminal: salvage and replanning would hit the same wall.
    Only the text after the prefix is matched, since every decline carries it."""
    matched_prefix = next((p for p in _AUTHOR_DECLINE_PREFIXES if author_err.startswith(p)), None)
    if matched_prefix is None:
        return False
    from types import SimpleNamespace as _SNS_decl
    from robocommons.validation.recovery import _is_measured_infeasible
    return _is_measured_infeasible(_SNS_decl(
        error=author_err[len(matched_prefix):], timeline={}))


def _explicit_handoff_error(output, task_name: str) -> str:
    """Error text when the output's explicit checkpoint does not match its code and schema, else ''."""
    handoff = getattr(output, "candidate_handoff", None)
    if not handoff:
        return ""
    from robocommons.core.task_runtime import digest
    try:
        if (handoff.get("explicit") is not True
                or handoff.get("status") not in {"pending_validation", "validated"}
                or handoff.get("task_name") != task_name
                or not isinstance(output.code, str) or not output.code.strip()
                or not isinstance(output.task_schema, dict)
                or handoff.get("code_sha256") != digest(output.code)
                or handoff.get("schema_sha256") != digest(output.task_schema)):
            return "invalid_explicit_candidate_handoff: missing, invalid, or changed code/schema pair"
    except (AttributeError, TypeError, ValueError):
        return "invalid_explicit_candidate_handoff: malformed checkpoint"
    return ""


# ── Recovering and retrying a draft ──────────────────────────────────────────


def _load_salvaged_draft(task_name: str, since_epoch: float, plan=None, *, session_id=None,
                         strict_selection=False):
    """Return the best recoverable draft of ``task_name``, or None. Recovery never implies acceptance.

    With ``session_id``, only that session's selected handoff or recorded packets
    count; otherwise stash drafts newer than ``since_epoch``. Drafts must match
    the plan's contract and assets and be adoptable. With ``strict_selection``,
    an invalid explicit selection raises ValueError.
    """
    selected = False
    try:
        import json as _json
        # Same stash dir as the writer; a cwd-relative default would miss drafts.
        from robocommons.core.env import (
            draft_is_adoptable, draft_matches_plan_assets, draft_stash_dir,
        )
        stash = draft_stash_dir()
        rows = []
        if session_id is not None:
            if not session_id:
                return None
            from pathlib import Path
            from robocommons.authoring.claude.session_context import session_root
            from robocommons.core.task_runtime import read_candidate_packet
            root = session_root({"session_id": session_id})
            selected = (root / "pending-handoff.json").exists()
            if selected:
                from robocommons.authoring.claude.session_context import read_pending_handoff
                _, packet = read_pending_handoff(root)
                if packet["execution"]["task_name"] != task_name:
                    raise ValueError("Selected checkpoint belongs to another requested task")
                rows.append(packet)
                lines = ()  # Invalid or inadoptable selections never fall back.
            else:
                lines = (root / "candidate-packets.jsonl").read_text().splitlines()
            for line in lines:
                try:
                    receipt = _json.loads(line)
                    path = Path(receipt["path"]).resolve()
                    if path.parent != stash.resolve():
                        continue
                    packet = read_candidate_packet(path, task_name=task_name)
                    if packet["execution"]["identity"] == receipt["identity"]:
                        rows.append(packet)
                except (OSError, KeyError, TypeError, ValueError):
                    continue
        else:
            for p in stash.glob(f"{task_name}_*.json"):
                try:
                    row = _json.loads(p.read_text())
                    if float(row.get("epoch") or 0) >= float(since_epoch):
                        rows.append(row)
                except (OSError, TypeError, ValueError):
                    continue
        from robocommons.core.task_runtime import contract_digest
        expected_plan = plan.to_dict() if plan is not None else None
        cands = []
        for d in sorted(rows, key=lambda row: float(row.get("epoch") or 0),
                        reverse=True):
            # A draft of an older plan with the same name and assets is not this request.
            if expected_plan is not None and (
                    d.get("task_plan") is not None
                    and contract_digest(d["task_plan"]) != contract_digest(expected_plan)
                    or (expected_plan.get("metadata") or {}).get("authoring_mode") == "session"
                    and not d.get("task_plan")):
                continue
            code = d.get("code") or ""
            if (code.strip()
                    and draft_matches_plan_assets(d, getattr(plan, "assets", ()))
                    # Salvage ships its pick, so drop defective drafts before ranking.
                    and draft_is_adoptable(code)):
                if (getattr(plan, "metadata", {}) or {}).get("authoring_mode") == "session":
                    from robocommons.core.compiler.task_plan import bind_authored_schema_to_plan
                    try:
                        bind_authored_schema_to_plan(dict(d.get("schema") or {}), plan.to_dict())
                    except (ValueError, TypeError):
                        continue  # Keep the archived partial; select a loadable contract.
                cands.append(d)
        if not cands:
            if selected:
                raise ValueError("Selected checkpoint is not an adoptable task contract")
            return None
        # An author pick outranks a passing draft (it may reflect newer failures);
        # every recovered draft is revalidated.
        cands.sort(key=lambda d: (bool(d.get("author_pick")),
                                  bool(d.get("ok")) if not d.get("author_pick") else False,
                                  float(d.get("epoch") or 0)))
        return cands[-1]
    except Exception as exc:
        if selected and strict_selection:
            raise ValueError(f"invalid_explicit_candidate_handoff: {exc}") from exc
        return None


def _repair_fingerprint(code, schema, val_out=None, *, error="") -> str:
    """Hash of the candidate and its measured failure, ignoring paths and timing.

    A changed hash allows a bounded retry; it does not prove progress.
    """
    import hashlib
    import json
    volatile = {"reference", "path", "timing", "_probe_id", "elapsed_s", "_elapsed_s",
                "original_elapsed_s", "measured_at_epoch", "current_execution_s",
                "failure_evidence_reused"}
    def measured(value):
        if isinstance(value, dict):
            return {k: measured(v) for k, v in value.items()
                    if k not in volatile and not k.endswith("_path")}
        if isinstance(value, list):
            return [measured(v) for v in value]
        return value
    phases = (getattr(val_out, "timeline", None) or {}).get("phases", [])
    payload = {"code": code, "schema": schema,
               "error": error or getattr(val_out, "error", None),
               "phases": [{k: row.get(k) for k in
                           ("phase", "ok", "error_kind", "error", "failed_conditions")}
                          for row in phases],
               "measurements": measured((getattr(val_out, "experiment", None) or {})
                                        .get("measurements", []))}
    return hashlib.sha256(json.dumps(payload, sort_keys=True, default=str).encode()).hexdigest()
