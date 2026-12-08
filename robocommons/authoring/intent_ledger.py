"""Durable record of the user's intent across multi-turn steering.

A steer cannot reuse the parent's run_manifest ``intent``: it carries the
parent's internal REPLAN context, which would make the author re-think the
original request. One ledger per session, ``intent_ledger.json`` in the
session folder, keeps only the user's turns (the base request plus each
modification); ``render()`` returns the cumulative intent. Ledger reads and
writes swallow their errors.
"""
from __future__ import annotations

from contextlib import suppress
import json
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import List, Optional

_LEDGER_NAME = "intent_ledger.json"

# Replan context the recovery loop appends to ``intent``; stripped so the
# ledger keeps only the user's words.
_REPLAN_BLOCK = re.compile(r"\n*<previous_plan_failure>.*?</previous_plan_failure>\n*", re.DOTALL)
# Match the whole guidance line; a partial match leaks its tail into task names.
_REPLAN_GUIDANCE = re.compile(
    r"\n*A previous decomposition of this request[^\n]*\n*",
    re.IGNORECASE,
)


def strip_replan_noise(text: str) -> str:
    """Remove the recovery loop's REPLAN context from an intent string, leaving
    only the user's request. Idempotent; clean text passes through."""
    if not text:
        return ""
    out = _REPLAN_BLOCK.sub("\n", text)
    out = _REPLAN_GUIDANCE.sub("\n", out)
    return out.strip()


def parse_intent_chain(intent: str) -> List["IntentTurn"]:
    """Split a manifest ``intent`` string into clean turns.

    Strips REPLAN context, then splits on ``MODIFICATION:`` markers. Seeds a
    ledger from a parent run that has no ledger file."""
    clean = strip_replan_noise(intent)
    if not clean:
        return []
    parts = re.split(r"\n*MODIFICATION:\s*", clean)
    turns: List[IntentTurn] = []
    base = parts[0].strip()
    if base:
        turns.append(IntentTurn(turn=0, role="base", nl=base))
    for i, mod in enumerate(parts[1:], start=1):
        mod = strip_replan_noise(mod).strip()
        if mod:
            turns.append(IntentTurn(turn=i, role="modification", nl=mod))
    return turns



@dataclass
class IntentTurn:
    turn: int
    role: str   # "base" | "modification"
    nl: str


@dataclass
class IntentLedger:
    """The user's turns for one session, saved as JSON in the session folder."""

    task_lineage: str = ""
    turns: List[IntentTurn] = field(default_factory=list)
    _path: Optional[Path] = None

    # ── persistence ─────────────────────────────────────────────────────
    @staticmethod
    def _ledger_path(session_dir: str | Path) -> Optional[Path]:
        try:
            if not str(session_dir):
                return None
            d = Path(session_dir).expanduser()
            # A bare session name ('<slug>_<ts>') lives under the sessions
            # root, not the current directory.
            if not d.is_absolute():
                from robocommons.core.session.artifact_bundle import _sessions_root
                d = _sessions_root() / d
            return d / _LEDGER_NAME
        except Exception:
            return None

    @classmethod
    def load(cls, session_dir: str | Path) -> "IntentLedger":
        """Load the ledger for a session, or an empty one if none exists."""
        p = cls._ledger_path(session_dir)
        led = cls(_path=p)
        if p is not None and p.is_file():
            try:
                raw = json.loads(p.read_text(encoding="utf-8")) or {}
                led.task_lineage = str(raw.get("task_lineage", ""))
                led.turns = [
                    IntentTurn(int(t.get("turn", i)), str(t.get("role", "modification")), str(t.get("nl", "")))
                    for i, t in enumerate(raw.get("turns", []))
                    if str(t.get("nl", "")).strip()
                ]
            except Exception:
                led.turns = []
        return led

    def save(self) -> None:
        if self._path is None:
            return
        with suppress(Exception):  # ledger IO never breaks steering
            self._path.parent.mkdir(parents=True, exist_ok=True)
            self._path.write_text(
                json.dumps({
                    "task_lineage": self.task_lineage,
                    "turn": len(self.turns),
                    "turns": [{"turn": t.turn, "role": t.role, "nl": t.nl} for t in self.turns],
                }, indent=2),
                encoding="utf-8",
            )

    # ── mutation ────────────────────────────────────────────────────────
    def seed_from_intent(self, intent: str, *, task_lineage: str = "") -> None:
        """Fill an empty ledger from a parent's manifest intent, which may hold
        REPLAN context or accumulated ``MODIFICATION:`` markers. Does nothing if
        the ledger already has turns."""
        if self.turns:
            return
        if task_lineage and not self.task_lineage:
            self.task_lineage = task_lineage
        self.turns = parse_intent_chain(intent)

    def add_modification(self, modification: str) -> None:
        """Append a modification turn with REPLAN context stripped; skip empty text."""
        mod = strip_replan_noise(modification).strip()
        if not mod:
            return
        self.turns.append(IntentTurn(turn=len(self.turns), role="modification", nl=mod))

    # ── rendering ───────────────────────────────────────────────────────
    def render(self) -> str:
        """The base request then each modification in order, prefixed ``MODIFICATION:``.

        The ledger does not decide whether a modification adds to or replaces
        the task; whoever reads the text does."""
        if not self.turns:
            return ""
        lines: List[str] = []
        for t in self.turns:
            if t.role == "base":
                lines.append(t.nl)
            else:
                lines.append(f"MODIFICATION: {t.nl}")
        return "\n\n".join(lines)


__all__ = [
    "IntentLedger", "IntentTurn",
    "strip_replan_noise", "parse_intent_chain",
]
