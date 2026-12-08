"""Outer authoring envelope: best-of-N candidate selection, semantic review, and pattern harvesting.

:class:`_EnvelopeMixin` supplies the public :meth:`~_EnvelopeMixin.author`
entrypoint inherited by ``SandboxedOrchestrator``. It establishes a shared
monotonic task deadline, delegates candidate generation and ranking to
:meth:`~_EnvelopeMixin._best_of_n_author`, optionally drives the post-export
semantic review and bounded repair loop (:meth:`~_EnvelopeMixin._review_export`,
:meth:`~_EnvelopeMixin._semantic_feedback`, :func:`_review_handoff`), and
finalizes acceptance plus verified idiom/predicate harvesting
(:meth:`~_EnvelopeMixin._finish_acceptance`).
"""
from __future__ import annotations

from typing import Any, Dict, Optional

from robocommons.core.env import genv, task_wall_cap
from robocommons.core.intake.manifest_input import DomainManifest

from robocommons.authoring.orchestrator.config import OrchestrationResult


def _review_handoff(record: dict) -> dict:
    """The parts of a review round passed to the next round: findings, controls and provenance.

    Raw tool receipts stay in the archived round record.
    """
    review = record.get("review") or {}
    return {**{key: record[key] for key in (
                "run_dir", "mechanical_ok", "repair", "record_path", "record_sha256") if key in record},
            "review": {**{key: review[key] for key in (
                "status", "reviewer", "conditioning_evidence", "experiments", "observability") if key in review},
                "progress": {key: value for key, value in (review.get("progress") or {}).items()
                             if key in ("reason", "tool_use_id", "tool_name", "execution_error", "scope")}}}


class _EnvelopeMixin:
    async def author(
        self,
        domain: DomainManifest,
        natural_language: str,
        *,
        pre_resolved_goals: tuple = (),
        session_dir: str = "",
        provider_session_id: str = "",
        field_edits: Optional[Dict[str, Any]] = None,
    ) -> OrchestrationResult:
        """Author, validate and export a task, then run the semantic review if enabled.

        ``field_edits`` are HITL plan edits (e.g. ``language_instruction``),
        applied to the plan as given rather than re-derived by the author."""
        from robocommons.core.session.event_loop import (
            CollectingEventSink,
            SessionStart,
            emit_event,
            reset_current_event_sink,
            set_current_event_sink,
        )

        sink = CollectingEventSink()
        token = set_current_event_sink(sink)
        try:
            await emit_event(SessionStart(
                provider=self.config.provider, domain=domain.domain,
            ))
            # One absolute deadline shared by every candidate and re-entry.
            import time as _t_bn
            _generation_started = _t_bn.monotonic()
            _task_deadline = _generation_started + task_wall_cap()
            result = await self._best_of_n_author(
                domain, natural_language, pre_resolved_goals, sink,
                # A caller's session wins; otherwise _best_of_n_author mints one.
                steering={
                    **({"session_dir": session_dir} if session_dir else {}),
                    **({"parent_session": provider_session_id} if provider_session_id else {}),
                    **({"field_edits": dict(field_edits)} if field_edits else {}),
                    "task_deadline_monotonic": str(_task_deadline),
                },
            )

            result.stage_outcomes["generation_elapsed_s"] = round(
                _t_bn.monotonic() - _generation_started, 3)
            return await self._semantic_feedback(
                result, domain, natural_language, pre_resolved_goals, sink)
        finally:
            reset_current_event_sink(token)

    async def _review_export(self, result: OrchestrationResult) -> None:
        """Run the post-export semantic review; it affects acceptance only, never the export."""
        if ((getattr(self.config, "mechanical_gate", True) and not result.ok)
                or not result.artifact_complete or not result.run_dir
                or self.config.provider != "claude_cli"):
            return
        from pathlib import Path
        from robocommons.validation.semantic_review import review_export
        print(f"[export] artifacts available: {result.run_dir} (review pending)", flush=True)
        try:
            review = await review_export(Path(result.run_dir))
        except Exception as exc:
            # Even a report write failure cannot retract a completed export.
            review = {"status": "unavailable", "gates_export": False,
                      "semantic_accepted": False,
                      "review_flag": "review_unverified",
                      "reviewer": {"verdict": "UNVERIFIED", "reason": str(exc)}}
        result.stage_outcomes["post_export_review"] = review
        result.review_flag = review["review_flag"]
        print(f"[review] {review['reviewer']['verdict']}; "
              f"semantic_accepted={result.semantic_accepted}; artifacts remain at "
              f"{result.run_dir}", flush=True)

    def _finish_acceptance(self, result):
        """Record acceptance, and harvest patterns only from an accepted final candidate."""
        import hashlib
        import json

        acceptance = self.config.acceptance(result)
        result.stage_outcomes["acceptance"] = acceptance
        if not (acceptance["accepted"] and result.ok and result.code
                and result.plan is not None and result.run_id):
            return result
        plan = result.plan
        schema = result.task_schema or plan.to_dict()
        evidence = {
            "candidate_sha256": hashlib.sha256(json.dumps(
                {"code": result.code, "task_schema": schema},
                sort_keys=True, default=str).encode()).hexdigest(),
            "acceptance": acceptance, "run_dir": result.run_dir,
        }
        try:
            from robocommons.bank.harvest import harvest_code_patterns
            entries = harvest_code_patterns(
                result.code, [a.cls for a in plan.assets], result.run_id,
                intent=plan.intent, evidence=evidence)
            result.stage_outcomes["idiom_harvest"] = {
                e.slug: {"status": e.status, "runs": len(e.evidence)} for e in entries}
        except Exception as exc:
            result.stage_outcomes["idiom_harvest"] = {"error": str(exc)}
        if schema.get("novel_relations"):
            from robocommons.bank.predicate_patterns import maybe_promote_learned_relations
            relations = maybe_promote_learned_relations(
                result.code, plan.task_name, schema, domain=plan.domain, evidence=evidence)
            result.stage_outcomes["relation_harvest"] = [r.name for r in relations]
        return result

    async def _semantic_feedback(self, result, domain, natural_language, pre_resolved_goals, sink):
        """If enabled, loop review → author repair → revalidation; every export is kept."""
        if not getattr(self.config, "semantic_gate", False):
            return self._finish_acceptance(result)
        import json
        import hashlib
        from pathlib import Path
        import time

        started = time.monotonic()
        generation_elapsed = result.stage_outcomes.get("generation_elapsed_s")
        # Keep the intake instruction fixed through every repair.
        policy_instruction = getattr(result.plan, "language_instruction", "")
        history = []
        repair_budget = task_wall_cap()
        repair_elapsed = 0.0
        stop_reason = "repair_limit"
        for attempt in range(max(0, self.config.max_semantic_repairs) + 1):
            if history and result.run_dir:
                try:
                    (Path(result.run_dir) / "review/previous-review.json").write_text(
                        json.dumps({**_review_handoff(history[-1]),
                                    "prior_rounds": [_review_handoff(r) for r in history[:-1]]}, indent=2))
                except OSError as exc:
                    history[-1]["persistence_error"] = str(exc)
                    stop_reason = "review_context_unavailable"
                    break
            await self._review_export(result)
            review = result.stage_outcomes.get("post_export_review") or {}
            history.append({"run_dir": result.run_dir, "mechanical_ok": result.mechanical_passed,
                            "review": review})
            if (result.semantic_passed or attempt >= self.config.max_semantic_repairs
                    or (self.config.mechanical_gate and not result.ok) or review.get("status") != "complete"
                    or (review.get("reviewer") or {}).get("verdict") not in {"BLOCK", "UNVERIFIED"}):
                stop_reason = ("accepted" if result.semantic_passed else
                               "repair_limit" if attempt >= self.config.max_semantic_repairs else
                               "incomplete_review_or_mechanics")
                break
            if attempt and not review.get("progress"):
                stop_reason = "no_observed_progress"
                break
            findings = (review.get("reviewer") or {}).get("findings") or []
            unresolved = [f for f in findings if f.get("assessment") != "supported"]
            if unresolved and all(f.get("repair_target") in {"evidence", "infrastructure"}
                                  for f in unresolved):
                # Missing review evidence or broken infrastructure is not fixed by
                # regenerating the task.
                stop_reason = "review_evidence_or_infrastructure_unresolved"
                break
            remaining = repair_budget - repair_elapsed
            if remaining <= 0:
                stop_reason = "repair_budget_exhausted"
                break
            # Archive the full round before trimming it for the handoff.
            try:
                payload = json.dumps(history[-1], indent=2, ensure_ascii=False).encode()
                digest = hashlib.sha256(payload).hexdigest()
                path = Path(result.run_dir) / "review" / f"round-{digest}.json"
                path.write_bytes(payload)
                history[-1].update(record_path=str(path), record_sha256=digest)
            except (OSError, TypeError) as exc:
                history[-1]["persistence_error"] = str(exc)
                stop_reason = "review_context_unavailable"
                break
            # Only a completed BLOCK/UNVERIFIED review reaches here.
            repair_started = time.monotonic()
            try:
                root = Path(result.run_dir)
                packet = json.loads((root / "review/validated-draft.json").read_text())
                # The repaired version is exported as this bundle's child, and the
                # writer reads a child's turns from the session ledger, which can
                # hold another task of the session: reset it to this bundle's turns.
                from contextlib import suppress as _suppress_l
                _turns: list = []
                for _src, _key in (("plan/history.json", "turns"), ("code/task.schema.json", "turns")):
                    with _suppress_l(Exception):
                        _turns = list(json.loads((root / _src).read_text())[_key])
                    if _turns:
                        break
                with _suppress_l(Exception):
                    from robocommons.authoring.intent_ledger import IntentLedger, IntentTurn
                    _led = IntentLedger.load(result.session_dir or root.parent.name)
                    _led.turns = [IntentTurn(i, str(t.get("role") or "modification"), str(t.get("nl")))
                                  for i, t in enumerate(_turns)
                                  if isinstance(t, dict) and str(t.get("nl") or "").strip()]
                    _led.save()
                parent_path = root / "review/repair-parent.py"
                from robocommons.core.task_runtime import write_task_source
                write_task_source(parent_path, packet["code"])
                context_path = root / "review/repair-context.json"
                current_review = _review_handoff(history[-1])["review"]
                context_path.write_text(json.dumps({
                    "parent_code_path": str(parent_path),
                    "candidate_packet": str(root / "review/validated-draft.json"),
                    **{key: packet.get(key) for key in (
                        "schema", "task_plan", "native_resources", "native_observation_contract", "review_evidence")},
                    "reviewer": review["reviewer"],
                    "repair_targets": [{key: finding.get(key) for key in (
                        "clause", "dimension", "repair_target", "rationale", "next_control")}
                        for finding in unresolved],
                    # Earlier rounds too, not just the latest complaint.
                    "review_history": [_review_handoff(r) for r in history[:-1]],
                    "current_review": {key: current_review.get(key)
                                       for key in ("conditioning_evidence", "experiments", "observability")},
                    "review_record": {key: history[-1][key] for key in ("record_path", "record_sha256")},
                    "review_report_path": str(root / "review/alignment.json"),
                }, indent=2, ensure_ascii=False))
                feedback = (
                    "Independent semantic review of an exported draft. "
                    "The findings are hypotheses/evidence, NOT new user requirements. "
                    "Preserve the original request and working construction. "
                    f"Read {context_path} for the full finding, schema and evidence paths. "
                    "Localize repair_targets against native evidence; they are hypotheses, "
                    "not permission to weaken a judge or move a calibrated camera. "
                    "Use repairing-validation-failures for the investigation and affected "
                    "full-judge controls.\n"
                    + str(review["reviewer"].get("verdict", "")) + ": "
                    + str(review["reviewer"].get("reason", ""))[:1500])
                candidate = await self._author_inner(
                    domain, natural_language, pre_resolved_goals=pre_resolved_goals, sink=sink,
                    steering={
                        "session_dir": result.session_dir or root.parent.name,
                        "parent_run_id": result.run_id,
                        "parent_code": packet["code"],
                        "parent_code_path": str(parent_path),
                        "parent_session": str((result.stage_outcomes.get("code_author") or {})
                                              .get("provider_session_id") or ""),
                        "failure_context": feedback,
                        # Keep the user's approved interactive edits (workspace, steps).
                        "field_edits": {**dict(((result.plan.metadata if result.plan else None) or {})
                                               .get("approved_field_edits") or {}),
                                        **({"language_instruction": policy_instruction}
                                           if policy_instruction else {})},
                        "task_deadline_monotonic": str(repair_started + remaining),
                    })
                history[-1]["repair"] = {"run_dir": candidate.run_dir, "ok": candidate.ok,
                                         "error": candidate.error,
                                         "elapsed_s": round(time.monotonic() - repair_started, 3)}
                if (not candidate.artifact_complete
                        or (self.config.mechanical_gate and not candidate.ok)):
                    stop_reason = "repair_failed"
                    break  # The failed repair remains diagnostic; keep the prior valid export.
                result = candidate
            except Exception as exc:
                history[-1]["repair"] = {"ok": False, "error": f"{type(exc).__name__}: {exc}"}
                stop_reason = "repair_unavailable"
                break
            finally:
                repair_elapsed += time.monotonic() - repair_started
        result.stage_outcomes["generation_elapsed_s"] = generation_elapsed
        result.stage_outcomes["semantic_feedback"] = record = {
            "rounds": history, "elapsed_s": round(time.monotonic() - started, 3),
            "semantic_accepted": result.semantic_accepted,
            "stop_reason": stop_reason, "repair_budget_s": repair_budget,
            "repair_elapsed_s": round(repair_elapsed, 3),
        }
        if result.run_dir:
            try:
                (Path(result.run_dir) / "review/feedback-loop.json").write_text(json.dumps(record, indent=2))
            except OSError as exc:
                record["persistence_error"] = str(exc)  # Never retract an export over a report.
        return self._finish_acceptance(result)

    async def _best_of_n_author(
        self,
        domain: DomainManifest,
        natural_language: str,
        pre_resolved_goals: tuple,
        sink: Any,
        *,
        steering: Optional[Dict[str, str]] = None,
    ) -> OrchestrationResult:
        """Author N candidates and return the best by candidate_rank_key.

        N is ``config.codegen_best_of_n``, else the ``CODEGEN_BEST_OF_N``
        setting (default 1: one ``_author_inner`` call, returned unchanged). Candidates
        differ only by sampling; ties go to the lowest index. ``steering`` is
        passed unchanged to every candidate.
        """
        import sys
        _cfg_n = getattr(self.config, "codegen_best_of_n", None)
        try:
            n = _cfg_n if _cfg_n is not None else int(genv("CODEGEN_BEST_OF_N", "1"))
            n = max(1, int(n))
        except (ValueError, TypeError):
            n = 1
        if n > 1 and (steering or {}).get("parent_session"):
            # Candidates would resume one Claude session and share its evidence
            # folder and selected checkpoint, so a resumed steer runs one candidate.
            print(f"[codegen][best_of_n] n={n} -> 1: steer resumes the parent's session",
                  file=sys.stderr, flush=True)
            n = 1
        # One session folder per request, shared by every candidate; a caller's
        # session_dir is kept.
        steering = dict(steering or {})
        if not steering.get("session_dir"):
            from robocommons.core.session.artifact_bundle import make_session_dir_name
            steering["session_dir"] = make_session_dir_name()
        # modify() arrives without author()'s deadline; set one shared deadline here.
        if not steering.get("task_deadline_monotonic"):
            import time as _t_fn
            steering["task_deadline_monotonic"] = str(
                _t_fn.monotonic()
                + task_wall_cap())

        # Fail before the first paid model call if the sandbox cannot import the framework.
        from robocommons.core.sandbox import preflight_sandbox_python
        preflight_sandbox_python()

        if n == 1:
            return await self._author_inner(
                domain, natural_language,
                pre_resolved_goals=pre_resolved_goals, sink=sink,
                steering=steering,
            )

        from robocommons.validation.visual_review import candidate_rank_key
        # Candidates run concurrently: authoring is async subprocesses, while
        # physics stays serialized by run_in_sandbox's _MUJOCO_GATE. gather keeps
        # index order for the tie-break. BEST_OF_N_PARALLEL=0 runs serially.
        import asyncio

        def _author_one():
            return self._author_inner(
                domain, natural_language,
                pre_resolved_goals=pre_resolved_goals, sink=sink,
                steering=steering,
            )

        parallel = genv("BEST_OF_N_PARALLEL", "1") != "0"
        # Author candidate 0 first and stop if it is a clean win (validated,
        # non-BLOCK, no fixes); the extra candidates' serialized validation is
        # the main cost. ADAPTIVE_BEST_OF_N=0 fans out all n up front.
        # A non-clean candidate 0 adds one author latency before the fan-out.
        if genv("ADAPTIVE_BEST_OF_N", "1") != "0":
            first = await _author_one()
            if not first.ok and "INFRA_LIMIT" in str(first.error or ""):
                # The service is down; the other candidates would fail the same way.
                print(
                    f"[codegen][best_of_n] INFRA_LIMIT on candidate 0 — "
                    f"skipping {n - 1} candidate(s); not a task failure",
                    file=sys.stderr, flush=True,
                )
                return first
            if not first.ok and "timed out after" in str(first.error or ""):
                # A wall timeout recurs for every candidate under the same wall.
                print(
                    f"[codegen][best_of_n] wall timeout on candidate 0 — "
                    f"skipping {n - 1} candidate(s); raise the wall, not n",
                    file=sys.stderr, flush=True,
                )
                return first
            # Candidate 0 failed for a non-code reason (see should_suppress_replan);
            # other candidates would hit the same failure.
            _rounds = ((first.stage_outcomes.get("recovery") or {})
                       .get("rounds") or []) if not first.ok else []
            if any(r.get("decision") == "replan_suppressed_non_code"
                   for r in _rounds):
                print(
                    f"[codegen][best_of_n] non-code failure on candidate 0 "
                    f"(replan suppressed) — skipping {n - 1} candidate(s)",
                    file=sys.stderr, flush=True,
                )
                return first
            _v_ok, _v_score, _fix_n, _hard_ok, _comp_n, _quality = \
                self._rank_inputs(first)
            if _v_ok and _hard_ok and _fix_n == 0:
                print(
                    f"[codegen][best_of_n] n={n} early-accept candidate 0 "
                    f"(clean win: validator_ok + non-BLOCK + fix_attempts=0) "
                    f"— skipped {n - 1} candidate(s)",
                    file=sys.stderr, flush=True,
                )
                first.stage_outcomes["best_of_n"] = {
                    "n": n, "picked": 0, "adaptive_early_accept": True,
                    "scores": [_v_score], "validator_ok": [_v_ok],
                    "completeness": [_comp_n], "quality": [_quality],
                    "session_dir": steering.get("session_dir", ""),
                    "candidate_run_dirs": [getattr(first, "run_dir", "")],
                }
                return first
            if parallel:
                rest = list(await asyncio.gather(*[
                    _author_one() for _i in range(n - 1)
                ]))
            else:
                rest = [await _author_one() for _i in range(n - 1)]
            candidates = [first] + rest
        elif parallel:
            candidates = list(await asyncio.gather(*[
                _author_one() for _i in range(n)
            ]))
        else:
            candidates = [await _author_one() for _i in range(n)]

        keyed = []
        ranked = [self._rank_inputs(c) for c in candidates]
        for idx, cand in enumerate(candidates):
            v_ok, v_score, fix_n, hard_ok, comp_n, quality = ranked[idx]
            keyed.append((
                candidate_rank_key(
                    v_ok, v_score, fix_n,
                    hard_ok=hard_ok, completeness=comp_n,
                    quality_score=quality,
                ),
                idx, cand,
            ))
        # Rank key descending; the lowest index wins ties.
        keyed.sort(key=lambda t: (t[0], -t[1]), reverse=True)
        best_key, best_idx, best = keyed[0]
        scores = [r[1] for r in ranked]
        validator_oks = [r[0] for r in ranked]
        completenesses = [r[4] for r in ranked]
        qualities = [r[5] for r in ranked]
        print(
            f"[codegen][best_of_n] n={n} picked={best_idx} "
            f"scores={scores} validator_ok={validator_oks} "
            f"completeness={completenesses} quality={qualities}",
            file=sys.stderr, flush=True,
        )
        best.stage_outcomes["best_of_n"] = {
            "n": n, "picked": best_idx, "scores": scores,
            "validator_ok": validator_oks,
            "completeness": completenesses,
            "quality": qualities,
            "session_dir": steering.get("session_dir", ""),
            "candidate_run_dirs": [getattr(c, "run_dir", "") for c in candidates],
        }
        return best
