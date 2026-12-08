"""Per-task evidence, skill-loading state, and handoff receipts for Claude authoring sessions.

Each ``claude -p`` conversation writes durable state under a session directory
resolved by :func:`session_root`, isolated per task via :func:`begin_next_task`.
Higher-level helpers (:func:`native_workflow_status`, :func:`checkpoint`) summarize
loaded skills, specialist receipts, IR-compilation state, and compaction archives,
while lower-level receipt helpers (:func:`canonical_skill_name`, :func:`skill_loaded`,
:func:`remember_candidate`, :func:`handoff_packet`, :func:`remember_pending_handoff`,
:func:`read_pending_handoff`, :func:`reconsidered_decline`) normalize skill names
and pin immutable candidate/handoff digests across hook invocations.
"""
from __future__ import annotations

from robocommons.core.env import genv

import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import tempfile
import time
import uuid


def canonical_skill_name(name: str) -> str:
    """Normalize a skill identifier to its canonical ``kebab-case`` package name."""
    cleaned = str(name or "").strip()
    if not cleaned:
        return ""
    cleaned = cleaned.lstrip("/").strip()
    if not cleaned:
        return ""
    cleaned = cleaned.split()[0]
    if cleaned.lower().startswith("robocommons:"):
        cleaned = cleaned.split(":", 1)[1].lstrip("/")
    if "/" in cleaned:
        parts = [p for p in cleaned.split("/") if p]
        if parts and parts[-1].lower() == "skill.md" and len(parts) >= 2:
            cleaned = parts[-2]
        elif parts:
            cleaned = parts[-1]
    cleaned = cleaned.replace("_", "-").lower()
    if cleaned == "task-authoring":
        return "robocommons-task-authoring"
    return cleaned


def skill_loaded(root: Path, name: str) -> bool:
    """True if the canonical skill was loaded in this task."""
    canon = canonical_skill_name(name)
    if not canon:
        return False
    loaded_dir = root / "loaded"
    if (loaded_dir / canon).is_dir():
        return True
    if not loaded_dir.is_dir():
        return False
    return any(p.is_dir() and canonical_skill_name(p.name) == canon for p in loaded_dir.iterdir())


def session_root(event: dict) -> Path:
    session = re.sub(r"[^A-Za-z0-9_.-]", "_", str(event.get("session_id") or "unknown"))
    base = Path(genv('SKILL_GATE_STATE_DIR', environ=os.environ) or tempfile.gettempdir())
    root = base / "robocommons-required-skills" / session
    try:
        task = (root / "current-task").read_text().strip()
    except FileNotFoundError:
        return root  # no task boundary yet: the session dir itself
    if not re.fullmatch(r"[0-9a-f]{32}", task):
        raise ValueError(f"Invalid task context pointer: {root / 'current-task'}")
    return root / "tasks" / task


def begin_next_task(session_id: str) -> Path:
    """Start a new task dir for the session and return it; old evidence stays in place.

    Call only after the boundary compaction succeeded.
    """
    previous = session_root({"session_id": session_id})
    base = previous.parent.parent if previous.parent.name == "tasks" else previous
    task = uuid.uuid4().hex
    root = base / "tasks" / task
    root.mkdir(parents=True)
    (root / "previous-task.path").write_text(str(previous))
    pending = base / "current-task.next"
    pending.write_text(task)
    pending.replace(base / "current-task")
    return root


def remember_candidate(root: Path, path: str) -> None:
    """Record a draft-stash candidate packet against this task; the packet is not modified."""
    from robocommons.core.env import draft_stash_dir
    from robocommons.core.task_runtime import read_candidate_packet
    candidate = Path(path).resolve()
    if candidate.parent != draft_stash_dir().resolve():
        return
    packet = read_candidate_packet(candidate)
    root.mkdir(parents=True, exist_ok=True)
    receipt = {"path": str(candidate), "identity": packet["execution"]["identity"]}
    with (root / "candidate-packets.jsonl").open("a") as stream:
        stream.write(json.dumps(receipt) + "\n")


def handoff_packet(root: Path, submission: dict) -> dict:
    """The selected checkpoint packet, checked against the current task; not a validation verdict.

    Raises ValueError if the task name or contract differs, or the packet was
    replaced since it was selected.
    """
    from robocommons.authoring.claude.agent import _explicit_candidate_packet
    from robocommons.core.task_runtime import contract_digest
    packet = _explicit_candidate_packet(submission)
    plan = json.loads((root / "task-plan.json").read_text())
    if not isinstance(plan, dict) or not plan:
        raise ValueError("Current task contract is missing or invalid")
    if packet["schema"].get("task_name") != plan.get("task_name"):
        raise ValueError(
            f"Checkpoint schema.task_name={packet['schema'].get('task_name')!r}; "
            f"expected task_plan.task_name={plan.get('task_name')!r}. "
            "Rename the Python task class and schema together, then validate/stash again.")
    if contract_digest(packet.get("task_plan")) != contract_digest(plan):
        raise ValueError("Selected checkpoint task_plan differs from the current task contract")
    identities = [submission.get("_execution_identity")]
    previous = root / "pending-handoff.json"
    if previous.exists():
        recorded = json.loads(previous.read_text())
        if (isinstance(recorded, dict) and recorded.get("packet_path")
                and Path(recorded["packet_path"]).resolve() == Path(submission["packet_path"]).resolve()):
            identities.append(recorded.get("_execution_identity"))
    if any(identity is not None and identity != packet["execution"]["identity"]
           for identity in identities):
        raise ValueError("Selected checkpoint was replaced after selection")
    return packet


def remember_pending_handoff(root: Path, submission: dict) -> None:
    """Save the selected packet and its identity as the pending handoff.

    Saved before a hook can block the handoff, so the selection survives.
    """
    packet = handoff_packet(root, submission)
    # Pin the packet, not the code/schema paths, which may change during repair.
    receipt = {"packet_path": str(Path(submission["packet_path"]).resolve()),
               "task_name": packet["task_name"],
               "_execution_identity": packet["execution"]["identity"]}
    if "decline" in submission:
        receipt["decline"] = submission["decline"]
    root.mkdir(parents=True, exist_ok=True)
    temporary = root / "pending-handoff.next"
    temporary.write_text(json.dumps(receipt))
    temporary.replace(root / "pending-handoff.json")


def read_pending_handoff(root: Path) -> tuple[dict, dict]:
    """``(submission, packet)`` for the pending handoff, rechecked against the task.

    Raises ValueError if the packet does not match (see :func:`handoff_packet`).
    """
    submission = json.loads((root / "pending-handoff.json").read_text())
    if not isinstance(submission, dict) or not submission.get("_execution_identity"):
        raise ValueError("Pending handoff lacks a pinned candidate identity")
    return submission, handoff_packet(root, submission)


def reconsidered_decline(root: Path, submission: dict, *, record: bool = False) -> bool:
    """True if this decline was already reconsidered once for the same packet.

    ``record=True`` marks it reconsidered. Not proof of infeasibility.
    """
    from robocommons.core.task_runtime import digest
    try:
        decline = submission.get("decline")
        if not isinstance(decline, dict) or not decline.get("reason"):
            return False
        packet = handoff_packet(root, submission)
        path = root / "decline-review.json"
        review = json.loads(path.read_text())
        if review.get("execution_identity") != packet["execution"]["identity"]:
            return False
        if record:
            review["completed_decline_sha256"] = digest(decline)
            temporary = path.with_suffix(".next")
            temporary.write_text(json.dumps(review))
            temporary.replace(path)
        return review.get("completed_decline_sha256") == digest(decline)
    except (OSError, ValueError, TypeError, KeyError, AttributeError):
        return False  # unknown or stale: treat as not reconsidered


def native_workflow_status(root: Path) -> dict:
    """Which required researcher and skills were invoked in this task, and which are missing.

    Records invocation only, not whether the work was correct or useful. When a
    draft was produced by deterministic ``compile_task_ir`` (``ir_compiled``) and
    mechanical validation has passed, ``StructuredOutput`` is not retroactively
    blocked on ``framework-contract-researcher`` or ``composing-predicates``
    (``verifying-snapshots`` remains required for visual verification).
    """
    raw_required = (root / "research-required").is_file()
    started = sorted(p.name for p in (root / "agents").glob("*")
                     if p.is_file() and p.read_text() == "framework-contract-researcher")
    receipt = root / "research-completed.json"
    try:
        completed = json.loads(receipt.read_text())
    except (OSError, ValueError):
        completed = {}
    done = bool(isinstance(completed, dict) and completed.get("agent_id") in started
                and isinstance(completed.get("report"), str) and completed["report"].strip())
    ir_compiled = (
        (root / "ir-compiled").is_file()
        or (root / "milestones" / "ir-compiled").is_dir()
        or (root / "milestones" / "compiled").is_dir()
    )
    try:
        validated = bool((root / "validated.sha256").read_text().strip())
    except OSError:
        validated = False
    ir_validated = ir_compiled and validated
    required = raw_required and not ir_validated
    try:
        owners = sorted({
            canon for line in (root / "required-repair-skills").read_text().splitlines()
            if (canon := canonical_skill_name(line))
        })
    except FileNotFoundError:
        owners = []
    missing = [name for name in owners if not skill_loaded(root, name)]
    has_draft = any((root / name).is_file() for name in ("scaffold.path", "review.path"))
    if has_draft:
        authoring = ["verifying-snapshots"] if ir_validated else [
            "composing-predicates", "verifying-snapshots",
        ]
    else:
        authoring = []
    missing_authoring = [name for name in authoring if not skill_loaded(root, name)]
    return {"status": "incomplete" if missing or missing_authoring or required and not done else "complete",
            "ir_compiled": ir_compiled, "validated": validated,
            "researcher_required": required, "researcher_started": started,
            "researcher_completed": done, "research_receipt": str(receipt) if done else None,
            "required_repair_skills": owners, "missing_repair_skills": missing,
            "required_authoring_skills": authoring, "missing_authoring_skills": missing_authoring,
            "scope": "Native invocation only; completion does not prove executed clause controls, useful research, integration, semantics or mechanical validity."}


def checkpoint(root: Path, event: dict) -> Path:
    """Copy the task's evidence and full transcript into a new archive dir and return it.

    Writes checkpoint.json (paths, hashes) and CHECKPOINT.md for recovery after
    compaction. Missing notes stay missing.
    """
    try:
        archive = Path((root / "archive-dir.path").read_text().strip())
    except FileNotFoundError:
        archive = root / "checkpoints"  # no session artifact dir configured
    target = archive / str(time.time_ns())
    target.mkdir(parents=True)
    records = {}

    def save(source: Path, name: str) -> None:
        if not source.is_file():
            return
        dest = target / name
        shutil.copyfile(source, dest)
        digest = hashlib.sha256()
        with dest.open("rb") as stream:
            for chunk in iter(lambda: stream.read(1024 * 1024), b""):
                digest.update(chunk)
        records[name] = {"source": str(source), "sha256": digest.hexdigest()}

    for source in root.iterdir():
        if source.is_file():
            save(source, source.name)
    for pointer, name in (("scaffold.path", "candidate.py"), ("review.path", "review-evidence")):
        if (root / pointer).is_file():
            save(Path((root / pointer).read_text().strip()), name)
    transcript = str(event.get("transcript_path") or "")
    if transcript:
        save(Path(transcript), "transcript.jsonl")
    metadata = {
        "session_id": event.get("session_id"), "trigger": event.get("trigger"),
        "created_at_epoch": time.time(), "files": records,
        "milestones": sorted(p.name for p in (root / "milestones").glob("*")),
    }
    (target / "checkpoint.json").write_text(json.dumps(metadata, indent=2))
    sections = [
        "# Task checkpoint before context compaction",
        "This archive is evidence, not acceptance. Read checkpoint.json for original paths and hashes. "
        "Reconcile the current candidate/dependencies before reusing a recorded verdict. "
        "Native MCP scene IDs are process-local: on process resume reconstruct the scene from "
        "its code, configuration and seed; compaction alone does not restart MCP.",
    ]
    for name in ("task-plan.json", "worknote.md", "last-failure.txt", "review-diagnosis.json"):
        path = target / name
        if path.is_file():
            with path.open() as stream:
                excerpt = stream.read(8000)
            sections.append(f"## {name}\n{excerpt}\n\nFull record: {path}")
    sections.append("## Recovery\nThe worknote should name decisions, observations, rejected causes, "
                    "changed dependencies and the next discriminating action. If absent or stale, "
                    "those plans are UNKNOWN: reconstruct them from the archived transcript and "
                    "linked evidence, do not treat an empty checklist as completed work. "
                    "Read only relevant transcript ranges. Separate visual, privileged-state, "
                    "mechanical and semantic evidence; an occluded view alone is not a rejection.")
    (target / "CHECKPOINT.md").write_text("\n\n".join(sections) + "\n")
    (root / "checkpoint.path").write_text(str(target))
    return target
