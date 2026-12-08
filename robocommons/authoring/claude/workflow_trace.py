"""Observational trace of authoring hook events (events.jsonl plus a summary); never a gate.

Records tool invocations, the worknote and public assistant text, never images
or thinking blocks. The stage is what the agent declares in its worknote, not
inferred. Missing declarations and interrupted tools stay unknown.
"""
from __future__ import annotations

from robocommons.core.env import genv

from collections import defaultdict
import hashlib
import json
import os
from pathlib import Path
import re
import time

from robocommons.utils.process import exclusive_file_lock


def _read(path: Path) -> str:
    try:
        return path.read_text()
    except FileNotFoundError:
        return ""


def trace_root(root: Path) -> Path:
    review = genv('EXPORT_REVIEW_ROOT', environ=os.environ)
    if review:
        dest = Path(review) / "observability"
    elif archive := genv('CONTEXT_ARCHIVE_DIR', environ=os.environ):
        # One conversation can author several tasks; keep their traces apart.
        key = hashlib.sha256(str(root).encode()).hexdigest()[:16]
        dest = Path(archive).parent / "observability" / key
    else:
        dest = root / "observability"
    invocation = genv('TRACE_RUN_ID', "", environ=os.environ)
    if invocation and not re.fullmatch(r"[0-9a-f]{32}", invocation):
        raise ValueError("Invalid internal trace invocation ID")
    return dest / invocation if invocation else dest


def _public_messages(event: dict, state: dict) -> list[dict]:
    """Assistant text from transcript lines added since the last call, with byte ranges.

    Advances the per-transcript cursor in ``state``.
    """
    name = event.get("agent_transcript_path") or event.get("transcript_path")
    if not name or not Path(name).is_file():
        return []
    path = Path(name)
    if (event.get("agent_id") and not event.get("agent_transcript_path")
            and path.stem != f"agent-{event['agent_id']}"):
        return []  # at SubagentStart this can be the parent's transcript
    if str(path) not in state.setdefault("transcripts", {}) and event.get("hook_event_name") == "SessionStart":
        state["transcripts"][str(path)] = path.stat().st_size
        return []  # skip text from before this invocation
    cursor = state.setdefault("transcripts", {}).get(str(path), 0)
    messages = []
    with path.open("rb") as stream:
        stream.seek(cursor if cursor <= path.stat().st_size else 0)
        while True:
            start = stream.tell()
            line = stream.readline()
            if not line.endswith(b"\n"):
                stream.seek(start)
                break  # partial line: read it at the next hook
            try:
                row = json.loads(line)
            except ValueError:
                continue
            if not isinstance(row, dict) or row.get("type") != "assistant":
                continue
            for block in (row.get("message") or {}).get("content") or []:
                if isinstance(block, dict) and block.get("type") == "text" and block.get("text"):
                    messages.append({"kind": "public_summary", "text": block["text"][:4000],
                                     "truncated": len(block["text"]) > 4000,
                                     "native_timestamp": row.get("timestamp"),
                                     "source": {"path": str(path), "byte_start": start,
                                                "byte_end": stream.tell()}})
        state["transcripts"][str(path)] = stream.tell()
    return messages


def observe_hook(event: dict, root: Path) -> None:
    """Append trace rows for one hook event, including denied calls; never blocks the hook."""
    dest = trace_root(root)
    dest.mkdir(parents=True, exist_ok=True)
    # Parallel tool hooks share these files; hold the lock across read, update and append.
    with (dest / ".lock").open("a") as lock, exclusive_file_lock(lock):
        state_path = dest / "state.json"
        state = json.loads(_read(state_path) or "{}")
        actor = str(event.get("agent_id") or "primary")
        local = state.setdefault("actors", {}).setdefault(actor, {})
        now, mono = time.time(), time.monotonic()
        review = bool(genv('EXPORT_REVIEW_ROOT', environ=os.environ))
        role = event.get("agent_type") or local.get("role")
        stage = "semantic-review" if review else f"specialist:{role}" if actor != "primary" and role else "unattributed"
        note = _read(root / "worknote.md") if actor == "primary" and not review else ""
        match = re.search(r"(?m)^Active skill:\s*([\w-]+)\s*$", note)
        if match:
            stage = match.group(1)
        base = {"timestamp": now, "monotonic_s": mono, "session_id": event.get("session_id"),
                "actor": actor, "role": role
                    or ("semantic-reviewer" if review else "author" if actor == "primary" else "specialist"),
                "stage": stage, "stage_basis": "review-process" if review else
                    "agent-worknote" if match else "specialist-role" if actor != "primary" and role else "unknown",
                "context_path": str(root), "transcript_path": event.get("agent_transcript_path")
                    or event.get("transcript_path"),
                "last_validated_sha256": _read(root / "validated.sha256").strip() or None,
                "reviewed_sha256": _read(root / "review.sha256").strip() or None,
                "observer_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest()}
        candidate = _read(root / "scaffold.path").strip()
        if candidate and Path(candidate).is_file():
            base.update(candidate_path=candidate,
                        current_file_sha256=hashlib.sha256(Path(candidate).read_bytes()).hexdigest())
        local["role"] = base["role"]
        kind = str(event.get("hook_event_name") or "unknown")
        args = event.get("tool_input") or {}
        row = {**base, "kind": kind, "tool": event.get("tool_name"),
               "tool_use_id": event.get("tool_use_id"), "hook_decision": event.get("hook_decision"), "detail": {
                   k: args[k] for k in ("skill", "file_path", "description", "subagent_type") if k in args}}
        if event.get("tool_name") in {"Skill", "Agent", "SendMessage"}:
            row["invocation_input"] = args
            if kind in {"PostToolUse", "PostToolUseFailure"}:
                row["invocation_result"] = (event.get("error_result") or event.get("tool_response")
                                            or event.get("error"))
        if kind in {"SessionStart", "SubagentStop", "Stop", "SessionEnd"}:
            from robocommons.authoring.claude.session_context import native_workflow_status
            row["native_workflow"] = native_workflow_status(root)
        if kind == "UserPromptExpansion":
            row["detail"] = {k: event[k] for k in ("expansion_type", "command_name") if k in event}
        key = str(event.get("tool_use_id") or "")
        pending = local.setdefault("pending", {})
        denied = (event.get("hook_decision") or {}).get("decision") == "deny"
        if kind == "PreToolUse" and denied:
            row["outcome"] = "denied_before_execution"
        elif kind == "PreToolUse" and key:
            pending[key] = {"monotonic_s": mono, "stage": stage, "stage_basis": base["stage_basis"]}
        elif kind in {"PostToolUse", "PostToolUseFailure"}:
            began = pending.pop(key, None)
            row.update(elapsed_s=round(max(0, mono - began["monotonic_s"]), 6) if began else None,
                       started_monotonic_s=began["monotonic_s"] if began else None,
                       stage=began["stage"] if began else stage,
                       stage_basis=began["stage_basis"] if began else base["stage_basis"],
                       outcome="tool_failure" if kind == "PostToolUseFailure" else "returned")
        rows = [{**base, **message} for message in _public_messages(event, local)]
        if note and hashlib.sha256(note.encode()).hexdigest() != local.get("note_sha256"):
            local["note_sha256"] = hashlib.sha256(note.encode()).hexdigest()
            rows.append({**base, "kind": "decision_note", "text": note[:6000],
                         "truncated": len(note) > 6000, "sha256": local["note_sha256"],
                         "source": str(root / "worknote.md"), "evidence_status": "agent-authored"})
        from robocommons.authoring.claude.session_context import canonical_skill_name
        loaded = (sorted({canonical_skill_name(p.name) for p in (root / "loaded").glob("*") if p.is_dir()})
                  if actor == "primary" and not review else [])
        if loaded != local.get("loaded", []):
            rows.append({**base, "kind": "skill_guidance_available", "skills": loaded,
                         "note": "Native slash/Skill activation; not comprehension, completion, or task acceptance."})
            local["loaded"] = loaded
        rows.append(row)
        with (dest / "events.jsonl").open("a") as stream:
            for item in rows:
                stream.write(json.dumps(item, ensure_ascii=False) + "\n")
            stream.flush()
        temporary = state_path.with_suffix(".next")
        temporary.write_text(json.dumps(state))
        temporary.replace(state_path)
        if kind in {"Stop", "SessionEnd", "SubagentStop"}:
            write_summary(dest)


def _union(intervals: list[tuple[float, float]]) -> float:
    total, end = 0.0, float("-inf")
    for left, right in sorted(intervals):
        total += max(0.0, right - max(left, end))
        end = max(end, right)
    return round(total, 6)


def write_summary(dest: Path) -> dict:
    """Rebuild the summary from events.jsonl and return it; safe after a kill.

    Calls with no recorded end stay open rather than being given one.
    """
    rows = []
    for line in _read(dest / "events.jsonl").splitlines():
        try:
            rows.append(json.loads(line))
        except ValueError:
            continue
    stages, tools = defaultdict(list), defaultdict(list)
    actors, actor_tools = {}, defaultdict(list)
    outcomes = defaultdict(lambda: {"returned_tool_calls": 0, "failed_tool_calls": 0, "denied_tool_calls": 0})
    pending, active = {}, {}
    for row in rows:
        actor, kind, now = row["actor"], row["kind"], row["monotonic_s"]
        stage = row["stage"]
        metrics = actors.setdefault(actor, {"role": row.get("role"), "returned_tool_calls": 0,
            "failed_tool_calls": 0, "denied_tool_calls": 0, "stages": set()})
        metrics["role"] = row.get("role") or metrics["role"]
        metrics["stages"].add(stage)
        if actor not in active and kind in {"SessionStart", "SubagentStart", "PreToolUse"}:
            active[actor] = (stage, now)
        elif actor in active and active[actor][0] != stage and kind not in {"PostToolUse", "PostToolUseFailure"}:
            old, start = active[actor]
            stages[old].append((start, now))
            active[actor] = (stage, now)
        blocked = (row.get("hook_decision") or {}).get("decision") in {"block", "deny"}
        if kind in {"Stop", "SessionEnd", "SubagentStop"} and not blocked and actor in active:
            old, start = active.pop(actor)
            stages[old].append((start, now))
        key = (actor, row.get("tool_use_id"))
        if kind == "PreToolUse" and blocked:
            metrics["denied_tool_calls"] += 1
            outcomes[stage]["denied_tool_calls"] += 1
        if kind == "PreToolUse" and key[1] and not blocked:
            pending[key] = row
        elif kind in {"PostToolUse", "PostToolUseFailure"}:
            pending.pop(key, None)
            outcome = "failed_tool_calls" if kind == "PostToolUseFailure" else "returned_tool_calls"
            metrics[outcome] += 1
            outcomes[stage][outcome] += 1
            if row.get("started_monotonic_s") is not None:
                interval = (row["started_monotonic_s"], now)
                tools[stage].append(interval)
                actor_tools[actor].append(interval)
    for actor, metrics in actors.items():
        metrics["stages"] = sorted(metrics["stages"])
        metrics["tool_intervals_union_s"] = _union(actor_tools[actor])
        metrics["unfinished_tool_calls"] = sum(key[0] == actor for key in pending)
    all_tools = [span for spans in tools.values() for span in spans]
    report = {"events_path": str(dest / "events.jsonl"), "event_count": len(rows),
              "observer_versions": sorted({r["observer_sha256"] for r in rows if r.get("observer_sha256")}),
              "legacy_events_without_observer_version": sum(not r.get("observer_sha256") for r in rows),
              "wall_observed_s": round(max((r["monotonic_s"] for r in rows), default=0)
                  - min((r["monotonic_s"] for r in rows), default=0), 6),
              "tool_intervals_union_s": _union(all_tools),
              "actors": actors,
              "native_workflow": next((row["native_workflow"] for row in reversed(rows)
                                        if "native_workflow" in row), None),
              "stages": {name: {**outcomes[name], "closed_active_intervals_s": _union(stages[name]),
                                "tool_intervals_union_s": _union(tools[name]),
                                "completed_tools": len(tools[name])} for name in sorted(set(stages) | set(tools) | set(outcomes))},
              "unfinished_tools": [{k: row.get(k) for k in ("actor", "tool", "tool_use_id", "stage")}
                                   for row in pending.values()],
              "open_stages": {actor: {"stage": item[0], "started_monotonic_s": item[1]}
                              for actor, item in active.items()},
              "limits": "Stage time follows declared worknote activity, not proof of completion. "
                        "Overlapping stage/tool times are not additive. Hook latency includes scheduling; "
                        "Returned calls are transport receipts, not successful experiments; failed calls are counted separately. "
                        "Background launch completion is not job completion. Missing ends are unknown. "
                        "Unobserved time is not model reasoning time. Public summaries are agent claims."}
    (dest / "workflow.json").write_text(json.dumps(report, indent=2))
    table = ["# Workflow observations", report["limits"],
             "| Declared stage | Closed activity (s) | Tool intervals (s) | Returned calls | Failed calls | Denied calls |",
             "|---|---:|---:|---:|---:|---:|"]
    for name, metrics in report["stages"].items():
        table.append(f"| {name} | {metrics['closed_active_intervals_s']:.2f} | "
                     f"{metrics['tool_intervals_union_s']:.2f} | {metrics['returned_tool_calls']} | "
                     f"{metrics['failed_tool_calls']} | {metrics['denied_tool_calls']} |")
    table += [f"\nUnfinished tool calls: {len(pending)}; open stages: {len(active)}.",
              f"\nDecision notes, public summaries and evidence pointers: {dest / 'events.jsonl'}"]
    (dest / "WORKFLOW.md").write_text("\n\n".join(table[:2]) + "\n\n" + "\n".join(table[2:]) + "\n")
    return report


if __name__ == "__main__":
    import sys
    print(json.dumps(write_summary(Path(sys.argv[1])), indent=2))
