"""Per-task notes on fix attempts, readable from every validation phase.

A fix specialist's ``prior_attempts`` cover only its own phase. Notes let
it also see what fixes in other phases tried, so a bug one phase's fix
introduced and another phase works around stays visible.

One note per attempt, at ``<TaskLock.notes_dir()>/<phase>_<attempt>.md``:
``key: value`` header lines and an optional free-text body. Filenames sort
by phase, then attempt. A note is capped at 500 characters and one read at
3000 characters in total, to bound the prompt. The MCP tools
``write_attempt_note`` and ``read_attempt_notes`` wrap these functions.

The functions keep no state beyond the files. File errors are not fatal:
writes are best effort and reads return "".
"""
from __future__ import annotations

from contextlib import suppress
import re
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import List, Optional


# Per-note size cap; balances information density against prompt bloat.
DEFAULT_PER_NOTE_CHAR_CAP = 500
# Total injection budget when read_notes builds a single render block.
DEFAULT_INJECTION_CHAR_CAP = 3000

# Filename parser: <phase>_<attempt>.md
_NOTE_FILENAME_RE = re.compile(
    r"^(?P<phase>[a-zA-Z0-9_]+?)_(?P<attempt>\d+)\.md$"
)


@dataclass
class Note:
    """One attempt's record, rendered as markdown header lines plus a body.

    Header fields:
      verdict: e.g. a probe verdict such as PREDICATE_CONSISTENT_WITH_GOAL
               or FALSE_AT_GOAL
      error_kind: the failure classification, if any
      summary: one line on what was tried (rendered up to 200 characters)
      delta_chars: signed change in code size from the prior attempt

    ``body`` is free text for reasoning that does not fit the fields.
    """

    phase: str
    attempt: int
    verdict: Optional[str] = None
    error_kind: Optional[str] = None
    summary: str = ""
    delta_chars: int = 0
    body: str = ""
    ts: float = field(default_factory=time.time)

    def render(self, *, max_chars: int = DEFAULT_PER_NOTE_CHAR_CAP) -> str:
        """Render the note as one markdown block, truncated to ``max_chars``."""
        lines = [
            f"## {self.phase} attempt={self.attempt}",
            f"verdict: {self.verdict or '-'}",
            f"error_kind: {self.error_kind or '-'}",
            f"delta_chars: {self.delta_chars:+d}",
        ]
        if self.summary:
            lines.append(f"summary: {self.summary[:200]}")
        if self.body:
            lines.append("")
            lines.append(self.body)
        text = "\n".join(lines)
        if len(text) > max_chars:
            text = text[: max_chars - len(" [...truncated]")] + " [...truncated]"
        return text


def write_note(
    notes_dir: Path,
    note: Note,
    *,
    max_chars: int = DEFAULT_PER_NOTE_CHAR_CAP,
) -> Path:
    """Write ``note`` to ``<notes_dir>/<phase>_<attempt>.md``.

    Overwrites an existing note for the same phase and attempt. Returns
    the path even if the write failed. ``notes_dir`` must exist; get it
    from ``TaskLock.notes_dir()``.
    """
    safe_phase = re.sub(r"[^A-Za-z0-9_]+", "_", note.phase)
    path = notes_dir / f"{safe_phase}_{note.attempt}.md"
    text = note.render(max_chars=max_chars)
    with suppress(OSError):  # Best effort: a failed note write must not break the pipeline.
        path.write_text(text)
    return path


def list_notes(notes_dir: Path) -> List[dict]:
    """Return note metadata (phase, attempt, path, size_bytes) sorted by
    (phase, attempt).

    Phase names sort alphabetically, which for the numbered validation
    phases is also the order they run in.
    """
    if not notes_dir.exists():
        return []
    out: List[dict] = []
    try:
        for p in notes_dir.iterdir():
            if not p.is_file() or not p.name.endswith(".md"):
                continue
            m = _NOTE_FILENAME_RE.match(p.name)
            if not m:
                continue
            try:
                attempt = int(m.group("attempt"))
            except ValueError:
                continue
            out.append({
                "phase": m.group("phase"),
                "attempt": attempt,
                "path": str(p),
                "size_bytes": p.stat().st_size,
            })
    except OSError:
        return []
    out.sort(key=lambda d: (d["phase"], d["attempt"]))
    return out


def read_notes(
    notes_dir: Path,
    *,
    phase: Optional[str] = None,
    max_chars: int = DEFAULT_INJECTION_CHAR_CAP,
    newest_first: bool = True,
) -> str:
    """Concatenate notes into one block for a prompt.

    Args:
        notes_dir: Path returned by ``TaskLock.notes_dir()``.
        phase: Only notes for that phase. None (the usual case) reads
               every phase.
        max_chars: Total budget. The note that crosses it is cut short
                   if more than 50 characters remain, else dropped.
        newest_first: True (default) puts later phases and attempts first,
                      so the most recent context survives the cap. False
                      gives the order the attempts ran in.

    Returns "" when there are no notes. Unreadable files are skipped.
    """
    metas = list_notes(notes_dir)
    if phase is not None:
        metas = [m for m in metas if m["phase"] == phase]
    if newest_first:
        # Phase names sort alphabetically, so later phases come first.
        metas.sort(key=lambda d: (d["phase"], d["attempt"]), reverse=True)
    if not metas:
        return ""
    parts: List[str] = []
    used_chars = 0
    sep = "\n\n---\n\n"
    for m in metas:
        try:
            text = Path(m["path"]).read_text()
        except OSError:
            continue
        if not text:
            continue
        candidate = (sep if parts else "") + text
        if used_chars + len(candidate) > max_chars:
            remaining = max_chars - used_chars
            if remaining > 50:
                # Keep the start of the next note rather than dropping it.
                parts.append(candidate[: remaining - len(" [...]")] + " [...]")
            break
        parts.append(candidate)
        used_chars += len(candidate)
    return "".join(parts)


def render_prior_attempt_notes_block(
    notes_dir: Path,
    *,
    current_phase: Optional[str] = None,
    max_chars: int = DEFAULT_INJECTION_CHAR_CAP,
) -> str:
    """Wrap every note, newest first, in a ``<prior_attempt_notes>`` block.

    ``current_phase`` only adds a header line naming the phase; it does not
    filter. Returns "" when there are no notes, so the caller can leave the
    block out.
    """
    body = read_notes(notes_dir, phase=None, max_chars=max_chars, newest_first=True)
    if not body:
        return ""
    parts = ["<prior_attempt_notes>"]
    if current_phase:
        parts.append(
            f"# Notes from THIS task's prior fix attempts across all "
            f"phases (current phase: {current_phase}).\n"
            f"# Read these BEFORE deciding what to try — they are "
            f"failures from earlier in this same task run."
        )
    parts.append(body)
    parts.append("</prior_attempt_notes>")
    return "\n".join(parts)


__all__ = [
    "Note",
    "DEFAULT_PER_NOTE_CHAR_CAP",
    "DEFAULT_INJECTION_CHAR_CAP",
    "write_note",
    "list_notes",
    "read_notes",
    "render_prior_attempt_notes_block",
]
