"""MCP tools for per-task attempt notes: ``write_attempt_note`` and ``read_attempt_notes``.

The handlers look up the TaskLock by ``task_lock_id`` and call ``write_note``
/ ``read_notes`` on its notes directory, so MCP clients read and write the
same notes as in-process code. Errors come back as ``{"ok": False, "error":
...}`` rather than raising, so the model can decide whether to retry.
"""
from __future__ import annotations

from contextlib import suppress
from typing import Any, Dict

from robocommons.core.session.note_taking import (
    DEFAULT_INJECTION_CHAR_CAP,
    Note,
    read_notes,
    write_note,
)
from robocommons.core.session.task_lock import get_task_lock
from robocommons.core.session.telemetry import emit as _emit_canonical
from robocommons.core.tool_registry import ToolDefinition, ToolRegistry


def _emit(payload: Dict[str, Any]) -> None:
    """Emit a note-taking telemetry event."""
    _emit_canonical("mcp][note_taking", payload)


# ─── Handlers ─────────────────────────────────────────────────────────


def _write_attempt_note_handler(
    task_lock_id: str,
    phase: str,
    attempt: int,
    verdict: str = "",
    error_kind: str = "",
    summary: str = "",
    delta_chars: int = 0,
    body: str = "",
) -> Dict[str, Any]:
    """Write a single attempt note for the given task + phase + attempt."""
    if not task_lock_id or not phase:
        return {
            "ok": False,
            "error": "task_lock_id and phase are required",
        }
    try:
        tl = get_task_lock(task_lock_id)
        nd = tl.notes_dir()
        note = Note(
            phase=phase,
            attempt=int(attempt),
            verdict=verdict or None,
            error_kind=error_kind or None,
            summary=summary,
            delta_chars=int(delta_chars),
            body=body,
        )
        path = write_note(nd, note)
        _emit({
            "op": "write_attempt_note",
            "task_lock_id": task_lock_id[:64],
            "phase": phase,
            "attempt": attempt,
            "chars": len(note.render()),
        })
        return {
            "ok": True,
            "path": str(path),
            "task_lock_id": task_lock_id,
            "phase": phase,
            "attempt": int(attempt),
        }
    except Exception as exc:
        return {
            "ok": False,
            "error": f"{type(exc).__name__}: {exc}",
        }


def _read_attempt_notes_handler(
    task_lock_id: str,
    phase: str = "",
    max_chars: int = DEFAULT_INJECTION_CHAR_CAP,
    newest_first: bool = True,
) -> Dict[str, Any]:
    """Read concatenated notes for the given task.

    ``phase`` empty → cross-phase read (all phases for this task).
    """
    if not task_lock_id:
        return {"ok": False, "error": "task_lock_id is required"}
    try:
        tl = get_task_lock(task_lock_id)
        nd = tl.notes_dir()
        text = read_notes(
            nd,
            phase=phase or None,
            max_chars=int(max_chars),
            newest_first=bool(newest_first),
        )
        _emit({
            "op": "read_attempt_notes",
            "task_lock_id": task_lock_id[:64],
            "phase": phase or "*",
            "chars_returned": len(text),
        })
        return {
            "ok": True,
            "text": text,
            "task_lock_id": task_lock_id,
            "phase": phase or None,
        }
    except Exception as exc:
        return {
            "ok": False,
            "error": f"{type(exc).__name__}: {exc}",
            "text": "",
        }


# ─── ToolDefinition specs ─────────────────────────────────────────────


_NOTE_TAKING_SPECS = [
    ToolDefinition(
        name="write_attempt_note",
        description=(
            "Append a structured fix-attempt note for the current task. "
            "Use AFTER each fix attempt to record what was tried + the "
            "verdict observed. Notes persist across all phases of this "
            "task run, so a later fix attempt can read what an earlier "
            "one tried. Per-note 500 char cap; total task budget "
            "is the FS — keep notes terse."
        ),
        handler=_write_attempt_note_handler,
        json_schema={
            "type": "object",
            "properties": {
                "task_lock_id": {
                    "type": "string",
                    "description": (
                        "Unique per-task identifier — typically "
                        "f'{task_name}__{correlation_id}'. The same id "
                        "must be used across read + write for cross-phase "
                        "memory to work."
                    ),
                },
                "phase": {
                    "type": "string",
                    "description": "Phase id (e.g., 'phase5_success_check').",
                },
                "attempt": {
                    "type": "integer",
                    "description": "Attempt number within this phase (1-based).",
                    "minimum": 1,
                },
                "verdict": {
                    "type": "string",
                    "description": (
                        "Probe verdict (validation phase 5) or runtime classification "
                        "(e.g., 'FALSE_AT_GOAL', 'INSTANTIATE_ERROR')."
                    ),
                },
                "error_kind": {
                    "type": "string",
                    "description": "ErrorKind enum value when applicable.",
                },
                "summary": {
                    "type": "string",
                    "description": (
                        "One-line natural-language description of what "
                        "was tried + why it failed (≤200 chars)."
                    ),
                },
                "delta_chars": {
                    "type": "integer",
                    "description": "Signed code delta from prior attempt.",
                },
                "body": {
                    "type": "string",
                    "description": (
                        "Optional free-text body for decision rationale "
                        "beyond the structured fields."
                    ),
                },
            },
            "required": ["task_lock_id", "phase", "attempt"],
        },
        tags=("note_taking", "memory"),
    ),
    ToolDefinition(
        name="read_attempt_notes",
        description=(
            "Read the concatenated <prior_attempt_notes> for this task. "
            "Use BEFORE acting in any fix specialist for phases 2/3/5 "
            "to see what was tried in prior attempts AND prior phases "
            "of this same task run. Empty phase filter = "
            "cross-phase read (recommended)."
        ),
        handler=_read_attempt_notes_handler,
        json_schema={
            "type": "object",
            "properties": {
                "task_lock_id": {"type": "string"},
                "phase": {
                    "type": "string",
                    "description": (
                        "Optional phase filter. Empty/omitted = read ALL "
                        "phases for this task (cross-phase memory)."
                    ),
                },
                "max_chars": {
                    "type": "integer",
                    "description": (
                        "Total injection budget. Default 3000 matches "
                        "feedback_prompt_bloat_regression ceiling."
                    ),
                    "default": DEFAULT_INJECTION_CHAR_CAP,
                    "minimum": 100,
                },
                "newest_first": {
                    "type": "boolean",
                    "description": (
                        "When true (default), most-recent notes lead "
                        "the output. When false, chronological order."
                    ),
                    "default": True,
                },
            },
            "required": ["task_lock_id"],
        },
        tags=("note_taking", "memory"),
    ),
]


def register_note_taking_tools(reg: ToolRegistry) -> list:
    """Register the NoteTaking tools into the supplied ToolRegistry.

    Returns the list of tool names registered. Idempotent: existing
    entries with the same name are overwritten.
    """
    registered = []
    for spec in _NOTE_TAKING_SPECS:
        if hasattr(reg, "unregister") and spec.name in getattr(reg, "_tools", {}):
            with suppress(Exception):
                reg.unregister(spec.name)
        reg.register(spec)
        registered.append(spec.name)
    _emit({"op": "register", "tools": ",".join(registered), "count": len(registered)})
    return registered


__all__ = [
    "register_note_taking_tools",
    "_write_attempt_note_handler",
    "_read_attempt_notes_handler",
]
