#!/usr/bin/env python3
"""Claude Code hook for authoring sessions: enforces permissions and handoff, suggests skills.

Claude Code runs this file as a command on every hook event of the author
session (see ``agent.AUTHOR_HOOK_ARGS``) and of the independent review session
(``validation.semantic_review``). It reads one event as JSON on stdin and
writes its reply as JSON on stdout: a permission decision, a block, or extra
context for the model. Skill suggestions are advisory; acceptance belongs to
the validator. Per-session state (loaded and pending skills, milestones, the
current draft and its hashes) lives in files under
``session_context.session_root``. When the ``EXPORT_REVIEW_ROOT`` setting is
present, only the review session's rules apply: edits in the reviewer's
scratch only, a Bash deadline, and every evidence file read before a passing verdict.

Sections, in order:

- Handling a hook event: ``handle`` collects the reply, adds repair context
  and traces the event; ``_handle`` applies the rules for each event kind.
- Routing stages and failures to skills: which skills own a tool's stage or a
  failure (``skills_for_stage``, ``skills_for_failure``,
  ``validation_owner``), and the pending and loaded skill lists.
- Reading tool inputs and responses: failure detection, reviewer verdicts,
  and the declarations in a submitted plan.
- Permissions and the hook's reply: the allowed specialists and research
  tools, ``_emit`` and ``_deny``, and the scratch-only edit rule.
- Per-session state on disk: the session root and milestone markers.
- The current draft: the hash of the validated code, the hash of the
  compiler-generated placement helpers, the static check of an edited file,
  and the checkpoint handoff to outer validation.
- Independent review of a candidate: the reviewed hash, recording a verdict on
  the stashed draft, and checking that the reviewer read every evidence file.
- Time budget and one-time reminders: the session clock, the
  incomplete-workflow reminder, and the request to reconsider a decline.
- Script entry: read one event from stdin.
"""
from __future__ import annotations

from robocommons.authoring.claude.session_context import canonical_skill_name, skill_loaded
from robocommons.core.env import genv

import ast
from contextlib import suppress
from contextvars import ContextVar
import json
import hashlib
import math
import os
import re
import sys
import tempfile
import time
from pathlib import Path


# ── Handling a hook event ────────────────────────────────────────────────────


if not __package__:
    # Hooks run this file as a script from Claude's cwd.
    sys.path.insert(0, str(Path(__file__).resolve().parents[3]))


from robocommons.core.env import validation_gate_enabled


def handle(event: dict) -> None:
    decision = {}
    token = _HOOK_DECISION.set(decision)
    try:
        _handle(event)
    finally:
        _HOOK_DECISION.reset(token)
        payload = decision.pop("payload", {})
        if not genv('EXPORT_REVIEW_ROOT', environ=os.environ):
            try:
                from robocommons.authoring.claude.repair_context import observe
                denied = (payload.get("decision") == "block" or
                          (payload.get("hookSpecificOutput") or {}).get("permissionDecision") == "deny")
                extra = {} if denied else observe(_session_root(event), event)
                if extra:
                    output = payload.setdefault("hookSpecificOutput", {"hookEventName": event["hook_event_name"]})
                    if extra.get("additionalContext"):
                        output["additionalContext"] = "\n".join(filter(None, (
                            output.get("additionalContext"), extra["additionalContext"])))
                    if extra.get("updatedInput"):
                        output["updatedInput"] = {**extra["updatedInput"], **output.get("updatedInput", {})}
                        if event.get("hook_event_name") == "PreToolUse":
                            output.setdefault("permissionDecision", "allow")
                    if extra.get("permissionDecision") == "deny":
                        output.update(permissionDecision="deny", permissionDecisionReason=extra["permissionDecisionReason"])
                        decision.update(decision="deny", reason=extra["permissionDecisionReason"])
            except (OSError, ValueError, TypeError, KeyError, AttributeError) as exc:
                print(f"Repair context unavailable: {type(exc).__name__}: {exc}", file=sys.stderr)
        if payload:
            sys.stdout.write(json.dumps(payload, separators=(",", ":")))
        # Tracing runs after the decision is written and cannot change it.
        try:
            from robocommons.authoring.claude.workflow_trace import observe_hook
            review = genv('EXPORT_REVIEW_ROOT', environ=os.environ)
            observe_hook({**event, "hook_decision": decision}, Path(review) if review else _session_root(event))
        except Exception as exc:
            print(f"Workflow observation unavailable: {type(exc).__name__}: {exc}", file=sys.stderr)


def _handle(event: dict) -> None:
    kind = str(event.get("hook_event_name") or "")
    review_root = genv('EXPORT_REVIEW_ROOT', environ=os.environ)
    if (review_root and kind in {"PostToolUse", "PostToolUseFailure"}
            and event.get("tool_name") in {"Bash", "Read"}
            and event.get("tool_use_id")):
        _emit({"hookSpecificOutput": {
            "hookEventName": kind,
            "additionalContext": "Native execution receipt: tool_use_id="
                + str(event["tool_use_id"])
                + ". Result provenance only; reading or launching is not experimental progress.",
        }})
        return
    if review_root and kind == "PreToolUse":
        # Review uses its own deadline, not the author's.
        args = event.get("tool_input") or {}
        if event.get("tool_name") in {"Write", "Edit"}:
            scratch = genv('REVIEW_SCRATCH', environ=os.environ)
            _scratch_edit_permission(event, Path(scratch) if scratch else None)
            return
        if event.get("tool_name") == "Bash":
            try:
                remaining = float(genv('REVIEW_DEADLINE_EPOCH', environ=os.environ)) - time.time()
            except (KeyError, TypeError, ValueError):
                remaining = float("inf")
            if remaining <= 0:
                _deny(kind, "Review budget exhausted; return the observed result and unresolved claims.")
                return
            timeout = min(int(args.get("timeout") or 15000), 120000, max(1, int(remaining * 1000)))
            _emit({"hookSpecificOutput": {"hookEventName": kind, "permissionDecision": "allow",
                "updatedInput": {**args, "timeout": timeout},
                "additionalContext": f"Independent review: {remaining:.0f}s left. Run Python -u; "
                    "retain partial output and a timed traceback for uncertain native calls. "
                    "Resolve the blocking claim before unrelated inspection."}})
        return
    if review_root and kind == "Stop":
        # Unread evidence sends the reviewer back to read it; it is not a task defect.
        message = event.get("last_assistant_message")
        verdict = _agent_verdict(message) or _string_field(message, "verdict")
        if not event.get("stop_hook_active") and verdict not in {"BLOCK", "UNVERIFIED"}:
            missing = _unread_review_evidence(Path(review_root), str(event.get("transcript_path") or ""))
            if missing:
                _emit({"decision": "block", "reason": missing +
                       ". Complete the evidence reads, reconcile observations, then return your verdict. "
                       "Do not edit the task or treat missing reads as proof it is invalid."})
        return
    if review_root:
        return  # authoring policy does not apply to review sessions
    if (kind == "PostToolUse" and event.get("tool_name") not in {"Write", "Edit", "Skill", "Agent", "StructuredOutput"}
            and not str(event.get("tool_name") or "").startswith("mcp__")):
        return  # other native tools have no post-use policy
    if kind == "PostToolUseFailure" and not str(event.get("tool_name") or "").startswith("mcp__"):
        return
    root = _session_root(event)
    if (kind == "PreToolUse" and event.get("agent_id")
            and event.get("tool_name") == "StructuredOutput"
            and (event.get("tool_input") or {}).get("packet_path")):
        _deny(kind, "Only the primary author may hand a task checkpoint to outer validation.")
        return
    if kind == "SubagentStart":
        agent_id = str(event.get("agent_id") or "")
        role = str(event.get("agent_type") or "")
        if re.fullmatch(r"[A-Za-z0-9_-]+", agent_id) and role in _ALLOWED_AGENTS:
            roster = root / "agents"
            roster.mkdir(parents=True, exist_ok=True)
            (roster / agent_id).write_text(role)
            (root / "experiments" / agent_id).mkdir(parents=True, exist_ok=True)
    if kind == "SubagentStart" or (event.get("agent_id") and kind == "PreToolUse"):
        agent_id = str(event.get("agent_id") or "")
        scratch = (root / "experiments" / agent_id
                   if re.fullmatch(r"[A-Za-z0-9_-]+", agent_id)
                   and (root / "agents" / agent_id).is_file() else None)
        if event.get("tool_name") in {"Write", "Edit"} and kind == "PreToolUse":
            _scratch_edit_permission(event, scratch)
            return
        context = _clock_context(root, event, force=kind == "SubagentStart")
        if kind == "SubagentStart" and scratch:
            context += (f"\nYour writable experiment scratch: {scratch}. Use native "
                        "Write/Edit for scripts and proposed candidate copies. Return "
                        "paths and measured results; only the primary changes the shared candidate.")
        resources = root / "native-resources.json"
        if kind == "SubagentStart" and resources.is_file():
            context += (f"\nNative source map: {resources}. Glob exact roots, then Read "
                        "the relevant helper and caller; vendor sources may be gitignored. "
                        "Return executable evidence and the decision it supports, not just API names.")
        if kind == "SubagentStart":
            for name in ("task-plan.json", "worknote.md", "review.path", "last-failure.txt",
                         "review-diagnosis.json", "decline-review.json"):
                path = root / name
                if path.is_file():
                    context += f"\nShared task context ({name}): {path}."
            context += ("\nThese are evidence pointers and working hypotheses, not inherited "
                        "conversation or proof. Follow review.path to its recorded candidate; "
                        "diagnoses may precede edits. Confirm the assigned candidate/hash and "
                        "measured conditions before applying a finding. Read shared artifacts; "
                        "write only your owned experiment scratch.")
        if context:
            _emit({"hookSpecificOutput": {
                "hookEventName": kind, "additionalContext": context,
            }})
        return
    if event.get("agent_id") and kind == "PostToolUse" and event.get("tool_name") in {"Write", "Edit"}:
        return  # a specialist's scratch edit is not a new primary draft
    if kind == "SubagentStop" and event.get("agent_type") == "framework-contract-researcher":
        agent_id = str(event.get("agent_id") or "")
        roster = root / "agents" / agent_id
        report = event.get("last_assistant_message")
        if (re.fullmatch(r"[A-Za-z0-9_-]+", agent_id) and roster.is_file()
                and roster.read_text() == "framework-contract-researcher"
                and isinstance(report, str) and report.strip()):
            receipt = {"agent_id": agent_id, "report": report,
                       "transcript_path": event.get("agent_transcript_path"),
                       "completed_at_epoch": time.time(),
                       "scope": "Native returned report, not proof of correctness or integration."}
            (root / "research-completed.json").write_text(json.dumps(receipt))
        return
    # Specialists preload their own skills; only the primary session is gated.
    if event.get("agent_id"):
        return
    if kind == "UserPromptExpansion":
        # Native slash expansion bypasses the Skill tool's PostToolUse event.
        if event.get("expansion_type") == "slash_command":
            _satisfy(root, str(event.get("command_name") or ""))
        return
    if kind in {"PreCompact", "PostCompact"}:
        from robocommons.authoring.claude.session_context import checkpoint
        try:
            if kind == "PreCompact":
                (root / "compacting.path").unlink(missing_ok=True)
                target = checkpoint(root, event)
                (root / "compacting.path").write_text(str(target))
            else:
                target = Path((root / "compacting.path").read_text().strip())
                (target / "compact-summary.txt").write_text(str(event.get("compact_summary") or ""))
                (target / "post-compact.json").write_text(json.dumps(event))
                (root / "compacting.path").unlink()
        except OSError as exc:
            # Never block compaction; that would turn a context limit into a crash.
            print(f"Task checkpoint failed: {exc}", file=sys.stderr)
        return
    if kind == "SessionStart":
        # Re-inject pointers to the task's durable evidence (also after compaction).
        root.mkdir(parents=True, exist_ok=True)
        archive_dir = genv('CONTEXT_ARCHIVE_DIR', environ=os.environ)
        if archive_dir:
            (root / "archive-dir.path").write_text(archive_dir)
        if event.get("source") == "compact":
            for name in _names(root, "loaded"):
                (root / "loaded" / name).rmdir()
            _queue(root, ("robocommons-task-authoring",))
        from robocommons.core.env import role_agents_enabled
        if role_agents_enabled() and genv('REQUIRE_COORDINATOR_SKILL', environ=os.environ) == "1":
            (root / "research-required").touch()
        else:
            (root / "research-required").unlink(missing_ok=True)
        lines = ["Build the current task from measured evidence. "
                 "Load only the skill needed for the next unresolved question."]
        if (root / "research-required").is_file():
            from robocommons.authoring.claude.session_context import native_workflow_status
            status = native_workflow_status(root)
            lines.append(f"Required native researcher status: {status}. Deterministic compile_task_ir "
                         "may run directly; before hand-writing free-form construction or resolving an "
                         "unknown native contract, start framework-contract-researcher early for one "
                         "bounded question on this task's physical risk (support, container "
                         "cavity/aperture, reach) from native source and this session's evidence. "
                         "Reuse its completed report on same-task resume; integrate or reject its evidence.")
        if (root / "previous-task.path").is_file():
            lines.append("This task has its own evidence record. Earlier tasks in this conversation "
                         "are reference only, not current requirements, scene handles or acceptance. "
                         f"Prior task archive: {(root / 'previous-task.path').read_text().strip()}")
        if (root / "checkpoint.path").is_file():
            checkpoint_path = Path((root / "checkpoint.path").read_text().strip())
            lines.append(f"Compaction checkpoint: {checkpoint_path / 'CHECKPOINT.md'}. "
                         "Read it and the current candidate before further task work; recover "
                         "unknowns and the next discriminating action, not just a green verdict.")
        plan = genv('AUTHOR_TASK_PLAN', environ=os.environ)
        if plan:
            if not (root / "task-plan.json").exists():
                (root / "task-plan.json").write_text(plan)
            lines.append(f"Original requirements and proposed bindings: {root / 'task-plan.json'}")
        resources = genv('AUTHOR_NATIVE_RESOURCES', environ=os.environ)
        if resources:
            (root / "native-resources.json").write_text(resources)
            lines.append(f"Native source map: {root / 'native-resources.json'}")
        for name in ("scaffold.path", "validated.sha256", "review.path"):
            path = root / name
            if path.is_file():
                lines.append(f"{name}: {path.read_text().strip()}")
        note = root / "worknote.md"
        if not note.exists():
            text = ("# Task investigation\n"
                    "Keep under 6000 characters; link full evidence, do not paste tool dumps.\n"
                    "Active skill: robocommons-task-authoring\n"
                    "clause / sampler contract | binding | evidence or unknown | next experiment\n\n"
                    "Current candidate, framework/preset, seed and dependency paths:\n"
                    "Observations (visual + privileged state + dynamics; uncertainty):\n"
                    "Failures and rejected causes (why; evidence path):\n"
                    "Decisions and changed dependencies requiring recheck:\n"
                    "Next discriminating control (command/path; expected competing outcomes):\n")
            # Carry over a worknote kept beside the scaffold draft.
            with suppress(OSError, ValueError):
                draft = Path((root / "scaffold.path").read_text().strip())
                legacy = draft.parent / "worknote.md"
                if legacy.is_file():
                    text = legacy.read_text()
            note.write_text(text)
        with note.open() as stream:
            text = stream.read(6000)
        lines.append(f"Working hypotheses, not acceptance evidence ({note}):\n{text}")
        lines.append("Update this note at decisions before expanding dependent code. "
                     "Set 'Active skill: <owner>' when the question changes; record a concise "
                     "decision, supporting/contradicting evidence paths and next control, not private reasoning. "
                     "Reload linked evidence after compaction; recheck changed dependencies.")
        for name in ("last-failure.txt", "scratch-guard.txt", "review-diagnosis.json"):
            if (root / name).is_file():
                lines.append(f"Diagnostic evidence (may precede edits): {root / name}")
        pending = _names(root, "pending")
        if pending:
            lines.append("Skill suggestions (coordinator is the entrypoint): " + ", ".join(pending))
        lines.append("Revalidate changed bytes; research and validate_task_draft "
                     "remain available. A prior verdict proves only its recorded bytes.")
        _emit({"hookSpecificOutput": {
            "hookEventName": kind, "additionalContext": "\n".join(lines),
        }})
        return
    tool = str(event.get("tool_name") or "")
    tool_input = event.get("tool_input") or {}

    if kind == "PreToolUse":
        if genv('REQUIRE_COORDINATOR_SKILL', environ=os.environ) == "1":
            _queue(root, ("robocommons-task-authoring",))
        bare = tool.rsplit("__", 1)[-1]
        if bare == "mujoco_close_scene":
            return  # cleanup is never gated
        if tool == "SendMessage":
            target = str(tool_input.get("to") or "")
            try:
                role = ((root / "agents" / target).read_text()
                        if re.fullmatch(r"[A-Za-z0-9_-]+", target) else "")
            except OSError:
                role = ""
            if role not in _ALLOWED_AGENTS:
                _deny(kind, "SendMessage may continue only a research specialist "
                            "started in this session, using its returned agent ID. "
                            "Other sessions and external recipients are out of scope.")
            return
        if tool == "Agent" and str(tool_input.get("subagent_type") or "") \
                not in _ALLOWED_AGENTS:
            _deny(kind, "Only the three task-authoring research specialists "
                        "declared by this harness may be spawned.")
            return
        # A draft validated without compile_task_ir has no scaffold yet; register
        # its /tmp code_path as the editable draft.
        if bare == "validate_task_draft" and not _marked(root, "scaffolded"):
            with suppress(OSError, TypeError, ValueError):
                path = Path(str(tool_input.get("code_path")
                                or tool_input.get("task_code_path")
                                or "")).resolve()
                tmp = Path(tempfile.gettempdir()).resolve()
                if path.is_file() and path.is_relative_to(tmp):
                    root.mkdir(parents=True, exist_ok=True)
                    (root / "scaffold.path").write_text(str(path))
                    (root / "scaffold-placement.sha256").write_text(
                        _scaffold_placement_hash(path) or "")
                    _mark(root, "scaffolded")
                    _mark(root, "draft_written")
        if _plan_requires_articulated_state(tool_input):
            _mark(root, "articulation_state_required")
        if bare == "validate_task_draft":
            # After a failed validation, the routed repair skill must be loaded
            # before revalidating.
            if _marked(root, "validation_repair_required"):
                from robocommons.authoring.claude.session_context import native_workflow_status
                missing = native_workflow_status(root)["missing_repair_skills"]
                if missing:
                    _deny(kind, "Before revalidating this failed candidate, activate "
                          + ", ".join(f"Skill({name})" for name in missing)
                          + f". Apply its guidance to {root / 'last-failure.txt'}; "
                            "source reads and scratch probes remain available. "
                            "If the remaining budget is insufficient, retain the exact "
                            "candidate and report the unresolved failure.")
                    return
            # A new validation invalidates earlier receipts.
            for name in ("validated.sha256", "return.sha256"):
                (root / name).unlink(missing_ok=True)
            _unmark(root, "wall_exit_allowed")
            return
        if _gate_role_research(root, kind, tool, tool_input):
            return
        if tool == "StructuredOutput":
            if _outer_checkpoint_handoff(root, event, tool_input):
                from robocommons.authoring.claude.session_context import remember_pending_handoff
                remember_pending_handoff(root, tool_input)
            # The remembered selection stands until a new valid selection replaces it.
            reminder = _workflow_continuation(root)
            if reminder:
                _deny(kind, reminder)
                return
        if (tool in _RESEARCH_TOOLS or bare in _EVIDENCE_TOOLS) and (
                tool != "Bash" or skill_loaded(root, "robocommons-task-authoring")
                or genv('REQUIRE_COORDINATOR_SKILL', environ=os.environ) != "1"):
            # Research and probes are always allowed; the OS sandbox limits Bash writes.
            context = "\n".join(filter(None, (
                _clock_context(root, event), _stage_skill_hint(root, tool, tool_input))))
            if context:
                _emit({"hookSpecificOutput": {
                    "hookEventName": kind,
                    "additionalContext": context,
                }})
            return
        if bare == "compile_task_ir":
            has_witness = any(
                isinstance(row.get("params"), dict)
                and row["params"].get("interaction_witness") is True
                for row in _plan_declarations(tool_input, include_init=False)
            )
            if (_marked(root, "interaction_witness_required")
                    and not has_witness):
                _deny(kind, "Every recompile must preserve the full TaskSpec, "
                            "including its params.interaction_witness=true row. "
                            "Recompile with that row and patch only the "
                            "unlowerable relation in scaffold_code_path.")
                return
            if has_witness:
                _mark(root, "interaction_witness_required")
            _mark(root, "compile_pending")
            if _plan_requires_label_observability(tool_input):
                _mark(root, "label_observability_required")
            if _plan_requires_semantic_part_axis(tool_input):
                _mark(root, "semantic_part_axis_required")
        if tool in {"Write", "Edit"}:
            try:
                from robocommons.core.sandbox import framework_source_roots
                path = Path(str(tool_input.get("file_path") or "")).resolve()
                roots = {Path("/tmp").resolve(),
                         Path(tempfile.gettempdir()).resolve()}
                allowed = any(path == base or path.is_relative_to(base)
                              for base in roots)
                allowed = allowed and not any(path == base or path.is_relative_to(base)
                                              for base in framework_source_roots())
            except (OSError, TypeError, ValueError):
                allowed = False
            if not allowed:
                _deny(kind, f"{tool} is restricted to the session scratch root "
                            "under /tmp; framework and harness source are read-only.")
                return
            if _marked(root, "scaffolded"):
                try:
                    scaffold_path = Path(
                        (root / "scaffold.path").read_text()).resolve()
                except (OSError, ValueError):
                    scaffold_path = None
                if tool == "Write" and scaffold_path == path:
                    _deny(kind, "Edit scaffold_code_path directly; do not "
                                "re-emit the compiler scaffold. Scratch helpers "
                                "and donor artifacts may be written separately.")
                    return
                if scaffold_path and scaffold_path != path and (
                        skill_loaded(root, "robocommons-task-authoring")
                        or genv('REQUIRE_COORDINATOR_SKILL', environ=os.environ) != "1"):
                    return  # scratch experiments do not mutate the task contract
            if _marked(root, "compile_pending"):
                _deny(kind, "The compiler call has not completed. Wait for its "
                            "result; do not infer it and draft around it.")
                return
        # Only the coordinator skill is required; other skills are suggestions.
        pending = tuple(n for n in _names(root, "pending")
                        if n == "robocommons-task-authoring")
        if not pending:
            if tool == "StructuredOutput" and tool_input.get("packet_path"):
                if _outer_checkpoint_handoff(root, event, tool_input):
                    reconsider = _reconsider_decline(root, tool_input.get("decline"), submission=tool_input)
                    if reconsider:
                        _deny(kind, reconsider)
                    return  # checks pair integrity only; outer validation decides
                if genv('OUTER_COMPLETION_RESERVED', environ=os.environ) == "1":
                    _deny(kind, "Checkpoint handoff is invalid for this task: "
                          + event.get("_checkpoint_handoff_error", "verify the current stash and exact code/schema aliases."))
                    return
            # Only the final handoff must carry exactly the validated bytes.
            if validation_gate_enabled("mechanical", True) and tool == "StructuredOutput" and (
                    tool_input.get("code") or tool_input.get("code_path") or tool_input.get("packet_path")):
                expected = _validated_hash(root)
                if not expected and _marked(root, "wall_exit_allowed"):
                    try:
                        expected = (root / "return.sha256").read_text().strip()
                    except OSError:
                        expected = ""
                actual = _validated_hash(root, tool_input)
                if not expected:
                    _deny(kind, "Validate the final task bytes with "
                                "validate_task_draft before returning them.")
                    return
                if expected != actual:
                    _deny(kind, "Returned code differs from the validated bytes; "
                                "validate this exact code first.")
                    return
            elif tool == "StructuredOutput" and tool_input.get("decline"):
                reconsider = _reconsider_decline(root, tool_input["decline"])
                if reconsider:
                    _deny(kind, reconsider)
                    return
                _mark(root, "decline_allowed")
            context = _stage_skill_hint(root, tool, tool_input)
            if context:
                _emit({"hookSpecificOutput": {
                    "hookEventName": kind, "additionalContext": context,
                }})
            return
        requested = canonical_skill_name(str(tool_input.get("skill") or ""))
        if tool == "Skill" and requested in pending:
            return
        if (tool == "Agent"
                and skill_loaded(root, "robocommons-task-authoring")):
            return
        required = ", ".join(f"Skill({name})" for name in pending)
        _deny(kind, f"Load the required stage skill first: {required}.")
        return

    if kind == "PostToolUse" and tool == "StructuredOutput":
        response = event.get("tool_response")
        if isinstance(response, dict) and (response.get("is_error") or response.get("isError")
                                           or response.get("ok") is False):
            return
        if _outer_checkpoint_handoff(root, event, tool_input):
            from robocommons.authoring.claude.session_context import remember_pending_handoff
            remember_pending_handoff(root, tool_input)
            from robocommons.authoring.claude.session_context import reconsidered_decline
            reconsidered_decline(root, tool_input, record=True)
        return

    if kind == "PostToolUse" and tool == "Skill":
        response = event.get("tool_response")
        if isinstance(response, dict) and (response.get("is_error") or response.get("isError")
                                           or response.get("ok") is False):
            return  # a failed Skill call does not count as loaded
        _satisfy(root, str((event.get("tool_input") or {}).get("skill") or ""))
        return

    if kind == "PostToolUse" and tool in {"Write", "Edit"}:
        if _marked(root, "scaffolded"):
            try:
                if Path(str(tool_input.get("file_path") or "")).resolve() != Path(
                        (root / "scaffold.path").read_text()).resolve():
                    return  # auxiliary scratch work is not a new task draft
            except OSError:
                return
        _mark(root, "draft_written")
        feedback = []
        if tool == "Edit" and _marked(root, "scaffolded"):
            try:
                scaffold_path = Path(
                    (root / "scaffold.path").read_text()).resolve()
                before = (root / "scaffold-placement.sha256").read_text().strip()
                after = _scaffold_placement_hash(scaffold_path)
            except OSError:
                before = after = None
            if after is not None and (not before or before != after):
                _queue(root, ("choosing-workspaces",))
                feedback.append("The edit changed compiler-owned "
                    "reset/placement code. Skill(choosing-workspaces) can "
                    "help if the placement assumptions need revisiting.")
        report = _scratch_guard_report(tool_input)
        marker = root / "scratch-guard.txt"
        if not report:
            with suppress(FileNotFoundError):
                marker.unlink()
        else:
            root.mkdir(parents=True, exist_ok=True)
            marker.write_text(report)
            _queue(root, ("repairing-validation-failures",))
            feedback.append("Repair the draft using this static feedback; "
                            "full validation remains available. " + report)
        if feedback:
            _emit({"hookSpecificOutput": {
                "hookEventName": kind, "additionalContext": "\n".join(feedback),
            }})
        return

    if kind == "Stop":
        if event.get("stop_hook_active"):
            return  # remind only once
        reminder = _workflow_continuation(root)
        if reminder:
            _emit({"hookSpecificOutput": {"hookEventName": kind, "additionalContext": reminder}})
            return
        # The final JSON may arrive as plain text instead of via StructuredOutput.
        from robocommons.utils.extract import extract_json_object
        final = extract_json_object(str(event.get("last_assistant_message") or ""))
        explicit_final = isinstance(final, dict)
        if not explicit_final:
            try:
                final = json.loads((root / "pending-handoff.json").read_text())
            except (OSError, ValueError):
                final = None
        if _outer_checkpoint_handoff(root, event, final):
            from robocommons.authoring.claude.session_context import remember_pending_handoff
            remember_pending_handoff(root, final)
            reconsider = _reconsider_decline(root, final.get("decline"), submission=final)
            if reconsider:
                _emit({"decision": "block", "reason": reconsider})
            elif explicit_final:
                from robocommons.authoring.claude.session_context import reconsidered_decline
                reconsidered_decline(root, final, record=True)
            return  # outer validation decides
        if (isinstance(final, dict) and final.get("packet_path")
                and genv('OUTER_COMPLETION_RESERVED', environ=os.environ) == "1"):
            _emit({"decision": "block", "reason": "Checkpoint handoff is invalid for this task: "
                   + event.get("_checkpoint_handoff_error", "the current task and immutable pair no longer match.")})
            return
        if (isinstance(final, dict) and final.get("decline")
                and not (final.get("code") or final.get("code_path"))):
            reconsider = _reconsider_decline(root, final["decline"])
            if reconsider:
                _emit({"hookSpecificOutput": {"hookEventName": kind,
                                             "additionalContext": reconsider}})
            else:
                _mark(root, "decline_allowed")
            return
        pending = tuple(n for n in _names(root, "pending")
                        if n == "robocommons-task-authoring")
        if pending:
            _emit({
                "decision": "block",
                "reason": "Load the required stage skill(s): "
                          + ", ".join(f"Skill({name})" for name in pending),
            })
        elif (validation_gate_enabled("mechanical", True)
              and not _marked(root, "decline_allowed")
              and not _validated_hash(root)
              and not _marked(root, "wall_exit_allowed")):
            _emit({
                "decision": "block",
                "reason": "Run validate_task_draft on the exact final task "
                          "bytes before stopping.",
            })
        return

    if not tool.startswith("mcp__"):
        return
    response = event.get("tool_response")
    if kind == "PostToolUseFailure":
        # CLI versions report MCP failures in different fields; check all of them.
        response = [event.get("error_result"), response, event.get("error")]
    detail = _text(response)
    failed = kind == "PostToolUseFailure" or _failed(response)
    bare = tool.rsplit("__", 1)[-1]
    if kind in {"PostToolUse", "PostToolUseFailure"} and bare in {
            "compile_task_ir", "validate_task_draft", "stash_draft"}:
        # Primary session only (specialists returned earlier).
        from robocommons.authoring.claude.session_context import remember_candidate
        for field in ("candidate_packet", "validated_draft", "stashed"):
            if path := _string_field(response, field):
                try:
                    remember_candidate(root, path)
                except (OSError, KeyError, TypeError, ValueError) as exc:
                    print(f"Candidate recovery receipt unavailable: {exc}", file=sys.stderr)
    if bare == "compile_task_ir":
        _unmark(root, "compile_pending")
    if failed and re.search(
            r"no inverted stable pose|stable_orientations|census size", detail,
            re.I):
        _mark(root, "stable_pose_semantics_required")
    if failed:
        root.mkdir(parents=True, exist_ok=True)
        (root / "last-failure.txt").write_text(f"{tool}\n{detail}")
    if bare == "compile_task_ir" and _string_field(
            response, "scaffold_code_path"):
        _mark(root, "scaffolded")
        _mark(root, "draft_written")
        _mark(root, "ir-compiled")
        with suppress(OSError):
            scaffold_path = Path(_string_field(
                response, "scaffold_code_path")).resolve()
            root.mkdir(parents=True, exist_ok=True)
            (root / "ir-compiled").touch()
            (root / "scaffold.path").write_text(str(scaffold_path))
            (root / "scaffold-placement.sha256").write_text(
                _scaffold_placement_hash(scaffold_path) or "")
    if not failed:
        if (bare == "mujoco_scene_state"
                and bool(tool_input.get("prop"))
                and _marked(root, "articulation_state_required")):
            _queue(root, ("understanding-asset-parts",))
            if not _contains_articulated_joint(response):
                _mark(root, "census")
                _emit({"hookSpecificOutput": {
                    "hookEventName": kind,
                    "additionalContext": "That exact prop has no measured "
                    "hinge/slide joint. Reconsider the assembly/link binding "
                    "before interpreting this as an articulation limitation.",
                }})
                return
        if bare == "compile_task_ir":
            _mark(root, "compiled")
            _mark(root, "ir-compiled")
            with suppress(OSError):
                root.mkdir(parents=True, exist_ok=True)
                (root / "ir-compiled").touch()
            _unmark(root, "free_form")
        if bare in {"query_scene_inventory", "mujoco_scene_state",
                    "mujoco_group_census"}:
            _mark(root, "census")
            if (_marked(root, "free_form")
                    and not _marked(root, "scaffolded")):
                owner = ("understanding-asset-parts"
                         if _marked(root, "label_observability_required")
                         else "choosing-workspaces")
                added = _queue(root, (owner,))
                if added:
                    _emit({"hookSpecificOutput": {
                        "hookEventName": kind,
                        "additionalContext": "Scene census available. Suggested skill: "
                        + ", ".join(f"Skill({name})" for name in added)
                        + ". Load it if placement remains uncertain; reuse "
                        "existing native evidence when it answers the question.",
                    }})
        if (bare == "mujoco_scene_state"
                and tool_input.get("part_geometry") is True
                and bool(tool_input.get("prop"))
                and _marked(root, "semantic_part_axis_required")):
            _queue(root, ("composing-predicates",))
        if (bare == "mujoco_scene_state"
                and tool_input.get("orientations") is True
                and _marked(root, "stable_pose_semantics_required")):
            _unmark(root, "stable_pose_semantics_required")
            _queue(root, ("composing-predicates",))
        if (bare == "probe_predicate_scenarios"
                and _marked(root, "scaffolded")):
            _mark(root, "census")
        if bare == "validate_task_draft":
            validated = _string_field(response, "validated_draft")
            if validated:
                try:
                    packet = json.loads(Path(validated).read_text())
                    code = packet.get("code")
                    if packet.get("ok") is not True or not isinstance(code, str) or not code:
                        raise ValueError("missing successful source receipt")
                    digest = hashlib.sha256(code.encode()).hexdigest()
                    recorded = (packet.get("review_evidence") or {}).get("code_sha256")
                    if recorded and recorded != digest:
                        raise ValueError("source disagrees with measured evidence")
                except (OSError, TypeError, ValueError, AttributeError) as exc:
                    _emit({"hookSpecificOutput": {"hookEventName": kind,
                        "additionalContext": f"Cannot bind validation to {validated}: {exc}. "
                        "Do not treat the submitted bytes as validated; recover the completed receipt."}})
                    return
            else:
                digest = _validated_hash(root, tool_input)  # result without a packet
            if digest:
                root.mkdir(parents=True, exist_ok=True)
                (root / "validated.sha256").write_text(digest)
                (root / "review.sha256").write_text(digest)
                if validated:
                    (root / "review.path").write_text(validated)
                else:
                    with suppress(FileNotFoundError):
                        (root / "review.path").unlink()
        elif bare == "stash_draft":
            digest = _validated_hash(root, tool_input)
            if digest:
                stashed = _string_field(response, "stashed")
                if stashed:
                    (root / "review.path").write_text(stashed)
        return
    if bare == "compile_task_ir":
        _mark(root, "free_form")
    if (bare == "validate_task_draft"
            and re.search(r"wall_too_close|no time to validate", detail, re.I)):
        digest = _validated_hash(root, tool_input)
        if digest:
            root.mkdir(parents=True, exist_ok=True)
            (root / "return.sha256").write_text(digest)
            _mark(root, "wall_exit_allowed")
    if bare == "validate_task_draft" and (failed_at := _string_field(response, "failed_at")):
        # Route on the failed phase only, not the earlier phases that passed.
        detail = "\n".join(filter(None, (failed_at, *(
            _string_field(response, key)
            for key in ("error_kind", "failed_phase_error", "error")))))
    routed = _next_action_skills(response) or skills_for_failure(
        tool, detail + ("\n" + _text(tool_input)
                        if bare == "compile_task_ir" else ""))
    if bare == "validate_task_draft" and routed:
        _mark(root, "validation_repair_required")
        routed = ("repairing-validation-failures", *routed)
    added = _queue(root, tuple(dict.fromkeys(routed)))
    if bare in {"validate_task_draft", "compile_task_ir"} and routed:
        # Only the latest routed failure gates; earlier ones described older bytes.
        # An unrouted failure (timeout, transport) keeps the previous gate.
        normalized_routed = sorted({
            canon for name in routed if (canon := canonical_skill_name(name))
        })
        if normalized_routed:
            (root / "required-repair-skills").write_text(
                "\n".join(normalized_routed) + "\n")
    contexts = []
    if bare == "validate_task_draft":
        # Remind about every unloaded routed skill, even if already suggested.
        added = tuple(
            canon for name in dict.fromkeys(routed)
            if (canon := canonical_skill_name(name)) and not skill_loaded(root, canon)
        )
    if added:
        instruction = (
            "Invoke " + ", ".join(f"Skill({name})" for name in added)
            + " now before the next validation. Apply its guidance to the exact "
              "failure; source reads and scratch probes remain available. "
              "Preserve unrelated working evidence."
            if bare == "validate_task_draft" else
            "Suggested skill for native fallback: "
            + ", ".join(added)
            + ". Resolve the earliest unsupported assumption. With no native "
              "shell, execute one scratch bootstrap from a native example; "
              "an unavailable preset census is not an empty scene."
            if bare == "compile_task_ir" else
            "Suggested skill from this failure: "
            + ", ".join(added)
            + ". The phase is not a diagnosis. Choose the cheapest experiment "
              "that distinguishes causes; preserve unrelated working evidence."
        )
        contexts.append(instruction + "\n" + _skill_context(root, added))
    if (bare == "validate_task_draft" and _string_field(response, "runtime") ==
            "robocommons.core.task_runtime.open_task / restore_task_state"):
        contexts.append(
            "The tool's experiment field retains available endpoint measurements. "
            "An absent goal was not observed, not failed. When packet_path and "
            "capture_states are present, use open_task / restore_task_state from "
            "resolving-native-contracts to test a native intervention on captured endpoints; "
            "restore BEFORE applying it and verify actual configuration/targets. "
            "Same configuration must satisfy required initial and goal points. "
            "Point IK does not certify collision-free motion or task acceptance.")
    if contexts:
        _emit({"hookSpecificOutput": {
            "hookEventName": kind,
            "additionalContext": "\n".join(contexts),
        }})


# ── Routing stages and failures to skills ────────────────────────────────────


_EXCLUDED_AUTHORING_SKILLS = frozenset({"framework-onboarding"})
_SKILL_CATALOG_CACHE: tuple[frozenset[str], tuple[tuple[str, tuple], ...], tuple[tuple[str, tuple], ...]] | None = None


def _parse_skill_frontmatter(text: str) -> dict:
    """Parse YAML frontmatter from a ``SKILL.md`` file without hard failure."""
    if not text.startswith("---"):
        return {}
    match = re.match(r"^---\s*\r?\n(.*?)\r?\n---(?:\s*\r?\n|$)", text, re.S)
    if not match:
        return {}
    raw = match.group(1)
    with suppress(Exception):
        import yaml
        parsed = yaml.safe_load(raw)
        if isinstance(parsed, dict):
            return parsed
    m = re.search(r"^name:\s*['\"]?([A-Za-z0-9_:-]+)", raw, re.M)
    return {"name": m.group(1)} if m else {}


def _discover_skill_catalog() -> tuple[frozenset[str], tuple[tuple[str, tuple], ...], tuple[tuple[str, tuple], ...]]:
    """Scan ``robocommons/skills/*/SKILL.md`` for authoring skills and optional routing rules."""
    global _SKILL_CATALOG_CACHE
    if _SKILL_CATALOG_CACHE is not None:
        return _SKILL_CATALOG_CACHE
    skills_root = Path(__file__).resolve().parents[2] / "skills"
    known: set[str] = set()
    stage_entries: list[tuple[str, tuple]] = []
    failure_entries: list[tuple[str, tuple]] = []
    if skills_root.is_dir():
        for md in sorted(skills_root.glob("*/SKILL.md")):
            try:
                meta = _parse_skill_frontmatter(md.read_text())
            except OSError:
                continue
            name = canonical_skill_name(str(meta.get("name") or ""))
            if not name or name in _EXCLUDED_AUTHORING_SKILLS:
                continue
            known.add(name)
            raw_stages = meta.get("stages")
            if isinstance(raw_stages, (list, tuple)) and raw_stages:
                stage_entries.append((name, tuple(raw_stages)))
            raw_failures = meta.get("failure_patterns")
            if isinstance(raw_failures, (list, tuple)) and raw_failures:
                failure_entries.append((name, tuple(raw_failures)))
    _SKILL_CATALOG_CACHE = (frozenset(known), tuple(stage_entries), tuple(failure_entries))
    return _SKILL_CATALOG_CACHE


def _known_skills() -> frozenset[str]:
    return _discover_skill_catalog()[0]


# Exposed module-level set of dynamically discovered authoring skills.
_KNOWN = set(_known_skills())


def _frontmatter_stage_skills(tool: str, tool_input: dict) -> tuple[str, ...]:
    matched: list[str] = []
    for skill_name, rules in _discover_skill_catalog()[1]:
        for rule in rules:
            if isinstance(rule, str):
                target = rule.rsplit("__", 1)[-1].strip()
                if target == tool:
                    matched.append(skill_name)
                    break
            elif isinstance(rule, dict):
                target = str(rule.get("tool") or "").rsplit("__", 1)[-1].strip()
                param = str(rule.get("param") or "").strip()
                if (not target or target == tool) and (not param or bool(tool_input.get(param))):
                    matched.append(skill_name)
                    break
    return tuple(matched)


def _frontmatter_failure_skills(tool: str, text: str) -> tuple[str, ...]:
    matched: list[str] = []
    for skill_name, rules in _discover_skill_catalog()[2]:
        for rule in rules:
            if isinstance(rule, str) and rule:
                with suppress(re.error):
                    if re.search(rule, text, re.I):
                        matched.append(skill_name)
                        break
            elif isinstance(rule, dict):
                pattern = str(rule.get("pattern") or "")
                raw_tools = rule.get("tool")
                if isinstance(raw_tools, str):
                    allowed_tools = {raw_tools.rsplit("__", 1)[-1].strip()}
                elif isinstance(raw_tools, (list, tuple)):
                    allowed_tools = {str(t).rsplit("__", 1)[-1].strip() for t in raw_tools if t}
                else:
                    allowed_tools = set()
                if allowed_tools and tool not in allowed_tools:
                    continue
                if pattern:
                    with suppress(re.error):
                        if re.search(pattern, text, re.I):
                            matched.append(skill_name)
                            break
    return tuple(matched)


def _ir_compiled(root: Path) -> bool:
    return (
        (root / "ir-compiled").is_file()
        or _marked(root, "ir-compiled")
        or _marked(root, "compiled")
    )


def _gate_role_research(root: Path, kind: str, tool: str, tool_input: dict) -> bool:
    """Gate hand-written edits to ``scaffold.path`` on repair skills and role research.

    Deterministic ``compile_task_ir`` is never gated here so the coordinator can
    compile immediately after loading ``robocommons-task-authoring`` without
    spawning a ``framework-contract-researcher`` subprocess first. Hand-written
    ``Write``/``Edit`` on ``scaffold.path`` still requires ``framework-contract-researcher``
    when no ``ir-compiled`` marker exists.
    """
    if tool not in {"Write", "Edit"} or not (root / "scaffold.path").is_file():
        return False
    try:
        is_scaffold = Path(str(tool_input.get("file_path") or "")).resolve() == Path(
            (root / "scaffold.path").read_text().strip()
        ).resolve()
    except OSError:
        return False
    if not is_scaffold:
        return False
    from robocommons.authoring.claude.session_context import native_workflow_status
    status = native_workflow_status(root)
    if status["missing_repair_skills"]:
        _deny(kind, "Before changing this failed candidate, activate "
              + ", ".join(f"Skill({name})" for name in status["missing_repair_skills"])
              + f". Apply the guidance to the exact failure in {root / 'last-failure.txt'}; "
                "source reads and scratch probes remain available.")
        return True
    if not _ir_compiled(root) and status["researcher_required"] and not status["researcher_started"]:
        _deny(kind, "Start native Agent(subagent_type=framework-contract-researcher) now: "
              "one bounded question on this task's physical risk (support, container cavity/aperture, "
              "reach) from native source and this session's evidence, current "
              "candidate/evidence and remaining budget. Integrate its completed report. "
              "Source reads, scratch probes and first validation remain available.")
        return True
    return False


def skills_for_stage(tool_name: str, tool_input: dict) -> tuple[str, ...]:
    """The skills that own the stage this MCP tool call enters."""
    tool = tool_name.rsplit("__", 1)[-1]
    extra = _frontmatter_stage_skills(tool, tool_input)
    # Never delay validation unless a skill explicitly binds validate_task_draft.
    if tool == "validate_task_draft":
        return extra
    builtin: tuple[str, ...] = ()
    if tool == "compile_task_ir" and any(
            isinstance(row.get("params"), dict)
            and row["params"].get("interaction_witness") is True
            for row in _plan_declarations(tool_input)):
        builtin = ("choosing-workspaces", "composing-predicates")
    elif tool == "compile_task_ir" and any(
            isinstance(row.get("params"), dict)
            and row["params"].get("selection_criteria")
            for row in _plan_declarations(tool_input)):
        builtin = ("selecting-scenes-and-assets",)
    # Setup guidance before a candidate exists; advisory only, never a gate.
    elif tool == "mujoco_spawn_scene":
        builtin = (("selecting-scenes-and-assets",)
                   if tool_input.get("asset_class") else ("choosing-workspaces",))
    elif tool in {"mujoco_group_census", "mujoco_classify_prop_role"}:
        builtin = ("selecting-scenes-and-assets",)
    elif tool == "mujoco_scene_state":
        if (tool_input.get("orientations") or tool_input.get("interiors")
                or tool_input.get("part_geometry")):
            builtin = ("understanding-asset-parts",)
        elif tool_input.get("work_surfaces"):
            builtin = ("choosing-workspaces",)
        else:
            builtin = ("selecting-scenes-and-assets",)
    elif tool == "mujoco_exercise_method":
        builtin = ("understanding-asset-parts",)
    elif tool in {"mujoco_place_prop", "mujoco_sample_placements",
                  "mujoco_robot_state", "mujoco_camera_state"}:
        builtin = ("choosing-workspaces",)
    elif tool == "mujoco_render_snapshot":
        builtin = ("verifying-snapshots",)
    return tuple(dict.fromkeys((*builtin, *extra)))


def skills_for_failure(tool_name: str, detail: str) -> tuple[str, ...]:
    """The skills that own the repair of this tool failure."""
    tool = tool_name.rsplit("__", 1)[-1]
    text = detail.lower()

    if re.search(r"timed? out|connection|server unavailable|rate.?limit|authentication", text):
        return ()
    if tool == "validate_task_draft" and re.search(
            r"wall_too_close|no time to validate", text):
        return ()

    extra = _frontmatter_failure_skills(tool, text)
    builtin: tuple[str, ...] = ()
    if re.search(r"\benvironment_error\b|\binfra_blocked\b", text):
        builtin = ("resolving-native-contracts",)
    elif re.search(r"asset.{0,40}not registered|unknown asset|no census match", text):
        builtin = ("selecting-scenes-and-assets",)
    elif re.search(r"no inverted stable pose|stable_orientations|census size", text):
        builtin = ("understanding-asset-parts",)
    elif (tool == "compile_task_ir" and re.search(
            r"unlowerable_predicate|missing relation|inexpressible|"
            r"plan_has_invariants", text)):
        if re.search(
                r"(?:^|[^a-z0-9])(?:affordance|handle|grasp|lever|hinge|knob|"
                r"blade|part)(?:[^a-z0-9]|$)",
                text):
            builtin = ("understanding-asset-parts", "composing-predicates")
        else:
            builtin = ("composing-predicates",)
    elif tool == "validate_task_draft" and re.search(
            r"phase1_compile|forbidden_pattern", text):
        if "declared part-reach binding" in text:
            builtin = ("composing-predicates", "choosing-workspaces")
        elif re.search(r"causal contact history|sticky violation history", text):
            builtin = ("composing-predicates",)
        elif re.search(r"flip|upside.down|ordinary flat start", text):
            builtin = ("choosing-workspaces",)
        elif not extra:
            builtin = ("repairing-validation-failures",)
    elif tool == "probe_predicate_scenarios" and "false_at_goal" in text:
        builtin = ("composing-predicates",)
    elif tool == "validate_task_draft" and "unverified_observation_scope:" in text:
        # This explicit diagnostic outranks the broader placement patterns below.
        builtin = ("composing-predicates", "understanding-asset-parts")
    elif re.search(r"\b(?:t0|goal)[ _]penetration\b|\bburial\b", text):
        builtin = ("choosing-workspaces",)
    elif tool == "mujoco_render_snapshot":
        builtin = ("verifying-snapshots",)
    elif re.search(
        r"phase5_success_check|false_at_goal|true_at_initial|"
        r"predicate|missing relation|inexpressible|unsupported relation",
        text,
    ):
        builtin = ("composing-predicates",)
    # Cavities and containment are asset-part geometry. Compile output and
    # penetration/randomization messages use "inside" generically, so skip them.
    elif (tool != "compile_task_ir" and not re.search(r"randomization|penetrat", text)
            and re.search(r"\bsealed\b|\bcavit(?:y|ies)\b|\baperture|"
                          r"\bcontainment\b|\binside\b", text)):
        builtin = ("understanding-asset-parts",)
    elif re.search(r"\bvisibility\b|\bcamera\b|\bocclu(?:de|ded|sion)\b", text):
        builtin = ("verifying-snapshots",)
    elif re.search(
        r"randomization_deterministic|phase6_randomization|t0_staging|"
        r"measured_infeasible|\binfeasible:|\breach|workspace|\bik\b|"
        r"ungraspable|collision|overlap|placement",
        text,
    ):
        builtin = ("choosing-workspaces",)

    merged = tuple(dict.fromkeys((*builtin, *extra)))
    if merged:
        return merged
    if tool in {"validate_task_draft", "probe_predicate_scenarios"}:
        return ("repairing-validation-failures",)
    return ()


def validation_owner(detail: str) -> str:
    """The single skill that owns a validation failure."""
    routed = skills_for_failure("validate_task_draft", detail)
    return routed[0] if routed else "repairing-validation-failures"


def _next_action_skills(value: object) -> tuple[str, ...]:
    """Known skills named in the response's ``next_action``, searched recursively."""
    known_set = _known_skills()
    if isinstance(value, dict):
        action = value.get("next_action")
        names = action.get("skills") if isinstance(action, dict) else None
        if isinstance(names, list):
            known = tuple(
                dict.fromkeys(
                    canon for n in names
                    if isinstance(n, str) and (canon := canonical_skill_name(n)) in known_set
                )
            )
            if known:
                return known
        values = value.values()
    elif isinstance(value, list):
        values = value
    elif isinstance(value, str):
        try:
            return _next_action_skills(json.loads(value))
        except ValueError:
            return ()
    else:
        return ()
    return next((names for item in values if (names := _next_action_skills(item))), ())


def _queue(root: Path, names: tuple[str, ...]) -> tuple[str, ...]:
    known_set = _known_skills()
    added = []
    for name in names:
        name = canonical_skill_name(name)
        if name not in known_set or skill_loaded(root, name):
            continue
        pending = root / "pending" / name
        pending.parent.mkdir(parents=True, exist_ok=True)
        with suppress(FileExistsError):
            pending.mkdir()
            added.append(name)
    return tuple(added)


def _satisfy(root: Path, name: str) -> None:
    name = canonical_skill_name(name)
    if name not in _known_skills():
        return
    loaded = root / "loaded" / name
    loaded.parent.mkdir(parents=True, exist_ok=True)
    if not skill_loaded(root, name):
        loaded.mkdir(exist_ok=True)
    with suppress(FileNotFoundError):
        (root / "pending" / name).rmdir()


def _stage_skill_hint(root: Path, tool: str, tool_input: dict) -> str:
    """Suggest, once each, the skills that own this tool's stage."""
    return _skill_context(root, _queue(root, skills_for_stage(tool, tool_input)))


def _skill_context(root: Path, names: tuple[str, ...]) -> str:
    """A hint naming skills to invoke; it does not activate them."""
    known_set = _known_skills()
    names = tuple(
        dict.fromkeys(
            canon for n in names
            if (canon := canonical_skill_name(n)) in known_set
        )
    )
    if not names:
        return ""
    return ("Native skill suggestion: " + ", ".join(f"Skill({n})" for n in names)
            + ". Invoke the relevant skill unless it is already active through native "
              "slash expansion or Skill. This hint is not activation or a diagnosis; "
              "choose the next experiment from the observed evidence.")


# ── Reading tool inputs and responses ────────────────────────────────────────


_FAILED = re.compile(
    r'"ok"\s*:\s*false|"is_error"\s*:\s*true|'
    r"\bok\s*=\s*false\b|\bFAILED\s+phase|\berror_kind\s*=|"
    r"Traceback \(most recent call last\)|\b(?:Exception|Error):",
    re.I,
)


_FAILED_VERDICTS = {
    "FALSE_AT_GOAL", "TRUE_AT_INITIAL_AND_GOAL", "INDETERMINATE",
    "RELATION_NOT_REFERENCED_IN_CODE",
}


def _text(value: object) -> str:
    if isinstance(value, str):
        return value
    try:
        return json.dumps(value, sort_keys=True, default=str)
    except TypeError:
        return str(value)


def _failed(value: object) -> bool:
    """True when an MCP response reports failure, in any of its wire shapes."""
    if isinstance(value, dict):
        if value.get("ok") is False or value.get("is_error") is True \
                or value.get("isError") is True or value.get("error"):
            return True
        if str(value.get("verdict") or "").upper() in _FAILED_VERDICTS:
            return True
        return any(_failed(v) for v in value.values())
    if isinstance(value, (list, tuple)):
        return any(_failed(v) for v in value)
    if isinstance(value, str):
        if _FAILED.search(value):
            return True
        try:
            decoded = json.loads(value)
        except (TypeError, ValueError):
            return False
        return decoded != value and _failed(decoded)
    return False


def _agent_verdict(value: object) -> str:
    if isinstance(value, dict):
        verdicts = [_agent_verdict(v) for v in value.values()]
    elif isinstance(value, (list, tuple)):
        verdicts = [_agent_verdict(v) for v in value]
    elif isinstance(value, str):
        match = re.search(
            r"(?m)^\s*(?:#{1,6}\s+)?(?:\*\*|__)?"
            r"(?:Verdict:\s*)?(PASS|BLOCK|UNVERIFIED)(?:\*\*|__)?(?=\s|[.:-]|$)", value)
        return match.group(1) if match else ""
    else:
        return ""
    return next((v for v in reversed(verdicts) if v), "")


def _string_field(value: object, key: str) -> str:
    if isinstance(value, dict):
        direct = value.get(key)
        if isinstance(direct, str):
            return direct
        return next((found for item in value.values()
                     if (found := _string_field(item, key))), "")
    if isinstance(value, (list, tuple)):
        return next((found for item in value
                     if (found := _string_field(item, key))), "")
    if isinstance(value, str):
        try:
            decoded = json.loads(value)
        except (TypeError, ValueError):
            return ""
        return _string_field(decoded, key)
    return ""


def _plan_declarations(tool_input: dict, include_init: bool = True) -> tuple:
    """The dict declarations from the tool input and its schema (inline or schema_path)."""
    schema = tool_input.get("schema")
    if tool_input.get("schema_path"):
        try:
            from robocommons.tools.task_tools import _resolve_schema_input
            schema = _resolve_schema_input(schema, tool_input["schema_path"])
        except (OSError, TypeError, ValueError):
            schema = None  # the MCP handler rejects invalid input
    sources = (tool_input, schema if isinstance(schema, dict) else {})
    keys = ("goal_decls", "predicates", "goal_conditions")
    if include_init:
        keys += ("init_decls", "invariant_predicates")
    return tuple(row for source in sources for key in keys
                 for row in (source.get(key) or ())
                 if isinstance(source.get(key), (list, tuple))
                 and isinstance(row, dict))


def _plan_requires_label_observability(tool_input: dict) -> bool:
    """True when a declaration requires observation (a ``reads`` kind or requires_observation)."""
    for decl in _plan_declarations(tool_input):
        params = decl.get("params")
        if not isinstance(params, dict):
            continue
        if (str(decl.get("kind") or "").lower() == "reads"
                or params.get("requires_observation") is True):
            return True
    return False


def _plan_requires_semantic_part_axis(tool_input: dict) -> bool:
    """True when the validator would require a semantic part axis for these goals."""
    from robocommons.validation.checks_static import schema_requires_semantic_part_axis
    return schema_requires_semantic_part_axis({
        "goal_decls": _plan_declarations(tool_input, include_init=False),
    })


def _plan_requires_articulated_state(tool_input: dict) -> bool:
    """Whether the task opens or closes a live hinge/slide."""
    return any(
        str(decl.get("kind") or "").lower() in {"state_open", "state_closed"}
        for decl in _plan_declarations(tool_input)
    )


def _contains_articulated_joint(value: object) -> bool:
    """True when an MCP response contains a hinge or slide joint."""
    if isinstance(value, dict):
        if str(value.get("type") or "").lower() in {"hinge", "slide"}:
            return True
        return any(_contains_articulated_joint(item) for item in value.values())
    if isinstance(value, (list, tuple)):
        return any(_contains_articulated_joint(item) for item in value)
    if isinstance(value, str):
        try:
            decoded = json.loads(value)
        except (TypeError, ValueError):
            return bool(re.search(r"\b(?:hinge|slide)\b", value, re.I))
        return decoded != value and _contains_articulated_joint(decoded)
    return False


# ── Permissions and the hook's reply ─────────────────────────────────────────


_ALLOWED_AGENTS = {
    "framework-contract-researcher",
    "scene-asset-semantics-researcher",
    "spatial-feasibility-researcher",
}


_EVIDENCE_TOOLS = {
    "query_scene_inventory",
    "inspect_framework_module",
    "mujoco_camera_state",
    "mujoco_check_collision",
    "mujoco_group_census",
    "mujoco_render_snapshot",
    "mujoco_robot_state",
    "mujoco_sample_placements",
    "mujoco_spawn_scene",
    "mujoco_scene_state",
}


_RESEARCH_TOOLS = {"Read", "Grep", "Glob", "Bash", "WebFetch", "WebSearch"}


_HOOK_DECISION: ContextVar[dict | None] = ContextVar("hook_decision", default=None)


def _emit(payload: dict) -> None:
    receipt = _HOOK_DECISION.get()
    if receipt is not None:
        output = payload.get("hookSpecificOutput") or {}
        receipt.update(decision=payload.get("decision") or output.get("permissionDecision"),
                       reason=str(payload.get("reason") or output.get("permissionDecisionReason") or "")[:2000])
    if receipt is None:
        sys.stdout.write(json.dumps(payload, separators=(",", ":")))
    else:
        previous = receipt.get("payload", {})
        old_context = (previous.get("hookSpecificOutput") or {}).get("additionalContext", "")
        if old_context and payload.get("hookSpecificOutput"):
            output = payload["hookSpecificOutput"]
            output["additionalContext"] = old_context + "\n" + output.get("additionalContext", "")
        receipt["payload"] = payload


def _deny(kind: str, reason: str) -> None:
    _emit({"hookSpecificOutput": {
        "hookEventName": kind,
        "permissionDecision": "deny",
        "permissionDecisionReason": reason,
    }})


def _scratch_edit_permission(event: dict, scratch: Path | None) -> None:
    """Allow Write/Edit only inside the reviewer's scratch dir; deny everything else."""
    raw = (event.get("tool_input") or {}).get("file_path")
    try:
        path = Path(raw)
        allowed = (scratch is not None and path.is_absolute()
                   and path.resolve().is_relative_to(scratch.resolve())
                   and path.resolve() != scratch.resolve())
    except (TypeError, ValueError, OSError, RuntimeError):
        allowed = False
    if not allowed:
        _deny("PreToolUse", f"Write/Edit only in your experiment scratch: {scratch}. "
              "Copy a candidate there to propose a repair; shared candidates, "
              "framework source and acceptance evidence stay read-only.")
        return
    _emit({"hookSpecificOutput": {"hookEventName": "PreToolUse",
                                  "permissionDecision": "allow"}})


# ── Per-session state on disk ────────────────────────────────────────────────


def _session_root(event: dict) -> Path:
    from robocommons.authoring.claude.session_context import session_root
    return session_root(event)


def _names(root: Path, state: str) -> tuple[str, ...]:
    path = root / state
    if not path.is_dir():
        return ()
    return tuple(sorted({canonical_skill_name(p.name) for p in path.iterdir() if p.is_dir()}))


def _mark(root: Path, name: str) -> None:
    (root / "milestones" / name).mkdir(parents=True, exist_ok=True)


def _marked(root: Path, name: str) -> bool:
    return (root / "milestones" / name).is_dir()


def _unmark(root: Path, name: str) -> None:
    with suppress(OSError):
        (root / "milestones" / name).rmdir()


# ── The current draft ────────────────────────────────────────────────────────


def _validated_hash(root: Path, tool_input: dict | None = None) -> str:
    path = root / "validated.sha256"
    if tool_input is None:
        try:
            return path.read_text().strip()
        except OSError:
            return ""
    try:
        from robocommons.tools.probing_tools import _resolve_task_code
        code = tool_input.get("code") or ""
        source = tool_input.get("code_path") or tool_input.get("task_code_path") or ""
        if not code and not source and tool_input.get("packet_path"):
            from robocommons.core.task_runtime import read_candidate_packet
            code = read_candidate_packet(tool_input["packet_path"],
                task_name=tool_input.get("task_name", ""))["code"]
        code = _resolve_task_code(code, source)
    except (OSError, KeyError, TypeError, ValueError):
        return ""
    return hashlib.sha256(str(code).encode()).hexdigest() if code is not None else ""


def _scaffold_placement_hash(path: Path) -> str | None:
    """Hash the compiler-generated placement helpers, so edits elsewhere leave it unchanged."""
    try:
        tree = ast.parse(path.read_text())
    except (OSError, SyntaxError, UnicodeError):
        return None
    nodes = [node for node in ast.walk(tree)
             if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))
             and (node.name.startswith("_place_")
                  or node.name == "_robocommons_rng")]
    return hashlib.sha256("\n".join(
        ast.dump(node, include_attributes=False) for node in nodes
    ).encode()).hexdigest()


def _scratch_guard_report(tool_input: dict) -> str:
    """Syntax and anti-pattern findings for an edited .py file, else ""."""
    try:
        path = Path(str(tool_input.get("file_path") or "")).resolve()
        if path.suffix != ".py":
            return ""
        code = path.read_text()
        try:
            ast.parse(code)
        except SyntaxError as exc:
            return f"syntax_error@L{exc.lineno}: {exc.msg}"
        # Scan against the task plan's declarations, as final validation does.
        try:
            plan = json.loads(genv('AUTHOR_TASK_PLAN', "{}", environ=os.environ))
        except ValueError:
            plan = {}
        kinds = frozenset(str(row.get("kind") or "") for row in
                          _plan_declarations(plan if isinstance(plan, dict) else {}))
        from robocommons.validation.codegen_guards import (
            format_findings_for_fix_prompt,
            scan_for_anti_patterns,
        )
        return format_findings_for_fix_prompt(
            scan_for_anti_patterns(code, emit_telemetry=False,
                                   declared_kinds=kinds))
    except (OSError, TypeError, ValueError):
        return ""


def _outer_checkpoint_handoff(root: Path, event: dict, submission: object) -> bool:
    """True when the primary session handed off a checkpoint for the reserved outer validation."""
    event.pop("_checkpoint_handoff_error", None)
    if (event.get("agent_id") or genv('OUTER_COMPLETION_RESERVED', environ=os.environ) != "1"
            or not isinstance(submission, dict) or not submission.get("packet_path")):
        return False
    try:
        from robocommons.authoring.claude.session_context import handoff_packet
        handoff_packet(root, submission)
        return True
    except (OSError, TypeError, ValueError, KeyError) as exc:
        event["_checkpoint_handoff_error"] = f"{type(exc).__name__}: {exc}"[:1200]
        return False


# ── Independent review of a candidate ────────────────────────────────────────


def _review_hash(root: Path) -> str:
    for name in ("review.sha256", "validated.sha256"):
        try:
            digest = (root / name).read_text().strip()
        except OSError:
            continue
        if digest:
            return digest
    return ""


def _unread_review_evidence(root: Path, transcript_path: str) -> str:
    """A message naming review evidence the transcript did not fully read, else "".

    A file counts as read only when every line's content was delivered.
    """
    try:
        draft = Path((root / "review.path").read_text().strip()).resolve()
        entry = json.loads(draft.read_text())
        if hashlib.sha256(str(entry.get("code") or "").encode()).hexdigest() != _review_hash(root):
            return "Review draft changed; revalidate the exact bytes."
        evidence = entry.get("review_evidence") or {}
        from robocommons.validation.snapshot_rendering import review_evidence_error
        error = review_evidence_error(entry)
        if error:
            return error
        snapshots = evidence.get("snapshots") or {}
        image_paths = {Path(p).resolve() for p in snapshots.values()}
        required = ({Path(p).resolve() for p in evidence["required_reads"]}
                    if "required_reads" in evidence else
                    {draft, Path(evidence["privileged_state"]).resolve(), *image_paths})
        if not required or not image_paths.issubset(required):
            return "Review evidence has an invalid required reading set."
        # Packets with required_reads also pin each file's hash; older ones do not.
        hashes = {Path(p).resolve(): digest for p, digest in
                  (evidence.get("files_sha256") or {}).items()}
        if "required_reads" in evidence:
            for path in required | hashes.keys():
                if hashes.get(path) != hashlib.sha256(path.read_bytes()).hexdigest():
                    return f"Review evidence changed or lacks provenance: {path}"
        expected = {path: path.read_text().splitlines() for path in required - image_paths}
        calls, reads = {}, {}
        with Path(transcript_path).open() as transcript:
            for line in transcript:
                row = json.loads(line)
                content = (row.get("message") or {}).get("content")
                if not isinstance(content, list):
                    continue
                for block in content:
                    if block.get("type") == "tool_use" and block.get("name") == "Read":
                        args = block.get("input") or {}
                        path = args.get("file_path")
                        if path:
                            path = Path(path).resolve()
                            calls[block.get("id")] = path
                    elif (block.get("type") == "tool_result"
                          and not block.get("is_error") and block.get("content")):
                        path = calls.get(block.get("tool_use_id"))
                        if path in required:
                            result = block["content"]
                            parts = result if isinstance(result, list) else [{"type": "text", "text": result}]
                            for part in parts:
                                if path in image_paths and part.get("type") == "image":
                                    reads.setdefault(path, set()).add(0)
                                elif path not in image_paths and part.get("type") == "text":
                                    delivered = reads.setdefault(path, set())
                                    for number, line in re.findall(
                                            r"(?m)^[ \t]*(\d+)(?:\t|→)([^\r\n]*)$",
                                            part.get("text", "")):
                                        index = int(number) - 1
                                        # Read can truncate within a line, so compare the content.
                                        if 0 <= index < len(expected[path]) and line == expected[path][index]:
                                            delivered.add(index)
        missing = []
        for path in required:
            end = 0
            while end in reads.get(path, ()):
                end += 1
            needed = 1 if path in image_paths else len(expected[path])
            if path not in reads or end < needed:
                missing.append(str(path) + ("" if path in image_paths else
                               f" (read lines {end + 1}-{needed}, paging to EOF)"))
        missing.sort()
        return "Read and cross-check these evidence files: " + ", ".join(missing) if missing else ""
    except (OSError, KeyError, TypeError, ValueError):
        return "Evidence receipt unavailable; review is incomplete, not PASS."


# ── Time budget and one-time reminders ───────────────────────────────────────


def _clock_context(root: Path, event: dict, *, force: bool = False) -> str:
    """A remaining-time reminder, at most every 30s per agent.

    Native tools carry no MCP wall_remaining_s, so the hook supplies it.
    """
    try:
        now = time.time()
        remaining = float(genv('WALL_DEADLINE_EPOCH', environ=os.environ)) - now
        if not math.isfinite(remaining):
            return ""
        agent = re.sub(r"[^A-Za-z0-9_.-]", "_", str(event.get("agent_id") or "primary"))
        stamp = root / f"clock-{agent}"
        if not force and stamp.exists() and now - float(stamp.read_text()) < 30:
            return ""
        root.mkdir(parents=True, exist_ok=True)
        stamp.write_text(str(now))
    except (KeyError, OSError, TypeError, ValueError):
        return ""
    if event.get("agent_id"):
        return (f"Session clock: {max(0, remaining):.0f}s remaining. "
                "Inspect the supplied evidence now; a physics-validation estimate "
                "is not a review-time minimum. Return evidence or the exact "
                "missing probe; avoid broad crawling. Missing proof is "
                "UNVERIFIED, never PASS.")
    from robocommons.core.tool_costs import completion_reserve_s
    costs = completion_reserve_s(genv('DOMAIN', "", environ=os.environ))
    reserve = costs["validation"]
    return (f"Session clock: {max(0, remaining):.0f}s remaining; physics validation "
            f"estimate {reserve:.0f}s (advisory, not an admission floor). "
            f"Also budget handoff {costs['handoff']:.0f}s; an additional repair may need another "
            "validation. These estimates do not guarantee completion. "
            "Choose the smallest experiment that could change the candidate; "
            "reuse current evidence. Independent review runs after export on a "
            "separate budget. Never weaken the request to fit the clock.")


def _author_return_reserve_s() -> float:
    from robocommons.core.tool_costs import completion_reserve_s
    costs = completion_reserve_s(genv('DOMAIN', "", environ=os.environ))
    # When the orchestrator reserves outer validation, only handoff time is needed here.
    return costs["handoff"] if genv('OUTER_COMPLETION_RESERVED', environ=os.environ) == "1" else sum(costs.values())


def _workflow_continuation(root: Path) -> str:
    """A one-time reminder listing missing workflow steps, if time allows; else ""."""
    from robocommons.authoring.claude.session_context import native_workflow_status
    status = native_workflow_status(root)
    if status["status"] != "incomplete" or _marked(root, "workflow_reminded"):
        return ""
    try:
        left = float(genv('WALL_DEADLINE_EPOCH', environ=os.environ)) - time.time()
        if not math.isfinite(left) or left <= _author_return_reserve_s():
            return ""
    except (KeyError, TypeError):
        pass
    except ValueError:
        return ""
    _mark(root, "workflow_reminded")
    missing = ", ".join(f"Skill({name})" for name in status["missing_repair_skills"])
    research = ("Complete the required framework-contract-researcher investigation and read its "
                "report; reuse/continue an existing task researcher. A launch is not completion. "
                if status["researcher_required"] and not status["researcher_completed"] else "")
    authoring = status["missing_authoring_skills"]
    self_check = (
        "Activate " + ", ".join(f"Skill({name})" for name in authoring)
        + " before handoff. Apply clause-specific full-judge controls with measured "
          "premises, and inspect informative matched initial/goal views. Record each "
          "clause, reader/frame, control outcome and capture path in worknote.md or "
          "schema.metadata.semantic_evidence; name untested clauses explicitly. "
          "This is the author's self-check, not an independent reviewer or semantic "
          "acceptance gate. Revalidate any modified code/schema. " if authoring else "")
    return ("Configured native workflow is incomplete. " + research + self_check
            + (f"Activate {missing} and apply its guidance to the observed failure. " if missing else "")
            + "Use only the remaining budget; retain the exact candidate and unresolved evidence "
              "if completion is unavailable. This is a single continuation, not a new task or a physics verdict.")


def _reconsider_decline(root: Path, decline: object, *, submission: dict | None = None) -> str:
    """Ask once per task to reconsider a decline, if time allows; else ""."""
    if not isinstance(decline, dict) or not decline.get("reason"):
        return ""
    receipt = root / "decline-review.json"
    if receipt.exists():
        return ""
    try:
        remaining = float(genv('WALL_DEADLINE_EPOCH', environ=os.environ)) - time.time()
        if not math.isfinite(remaining) or remaining <= _author_return_reserve_s():
            return ""  # keep the time for handoff
    except (KeyError, TypeError):
        pass  # no deadline set
    except ValueError:
        return ""
    root.mkdir(parents=True, exist_ok=True)
    review = {"proposed_decline": decline, "epoch": time.time()}
    if submission is not None:
        from robocommons.authoring.claude.session_context import handoff_packet
        review["execution_identity"] = handoff_packet(root, submission)["execution"]["identity"]
    receipt.write_text(json.dumps(review, indent=2))
    _queue(root, ("repairing-validation-failures",))
    return (f"Reconsider this early decline once in the same session: {receipt}. "
            "It is an author claim, not a measured impossibility. Apply the repair "
            "skill's 'Before declining' investigation to the decisive premise. "
            "Preserve the request, record the result in worknote.md and retain any "
            "complete code/schema checkpoint using stash_draft before returning packet_path. "
            "A second decline is allowed; do not run a probe merely to "
            "satisfy this reminder.\n" + _skill_context(
                root, ("repairing-validation-failures",)))


# ── Script entry ─────────────────────────────────────────────────────────────


if __name__ == "__main__":
    handle(json.load(sys.stdin))
