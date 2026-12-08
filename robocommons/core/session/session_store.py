"""Disk-backed sessions: an append-only event log with rotation, plus forking.

Layout under ``~/.<framework>/sessions/`` (``SESSIONS_ROOT`` overrides)::

    <session_id>/
    ├── manifest.json               session metadata (Session.to_manifest)
    ├── events.jsonl                current event log, one JSON object per line
    ├── events.jsonl.1              rotated chunk (rotation above 256 KB)
    ├── events.jsonl.2              older chunk; anything older is deleted
    ├── original_proposal.json      the base proposal, written at creation
    ├── turns/                      created empty, for per-turn agent dumps
    ├── prompts/                    created empty, for prompt dumps
    └── snapshots/                  created empty, for PNG renders

:class:`PersistentSession` adds disk persistence to the in-memory
:class:`robocommons.core.types.Session`. :meth:`PersistentSession.fork`
starts a child session that records ``parent_session_id`` and leaves the
parent unchanged.

Rotation moves the whole current file to ``events.jsonl.1``, so a tool call
and its result can land in different chunks; readers chain the chunks oldest
first, so they still read in order.
"""
from __future__ import annotations

import json
import shutil
import time
import uuid
from pathlib import Path
from typing import Iterator, Optional

from robocommons.core.types import (
    ConversationContext,
    Session,
)

ROTATION_BYTES = 256 * 1024
ROTATION_MAX_FILES = 3  # current + .1 + .2


def _get_root(root: Optional[Path] = None) -> Path:
    if root is not None:
        return Path(root)
    from robocommons.core.env import genv
    env = genv("SESSIONS_ROOT")
    if env:
        return Path(env).expanduser()
    # Resolved at call time so each framework gets its own dot-dir.
    from robocommons.core.framework import framework_name
    return Path.home() / f".{framework_name()}" / "sessions"


def new_session_id() -> str:
    """Compact unique id: ``sess_<8-hex>_<unix-int>``."""
    return f"sess_{uuid.uuid4().hex[:8]}_{int(time.time())}"


class PersistentSession(Session):
    """A session that writes each event to events.jsonl as it is appended.

    Construction:
      - ``PersistentSession.create(domain=..., original_user_prompt=..., ...)``
        creates a fresh session on disk
      - ``PersistentSession.load(session_id, root=...)`` reconstructs
        from disk (events replayed into ``self.events``)
      - ``parent.fork(branch_name=...)`` creates a child session linked to
        its parent
    """

    def __init__(
        self,
        session_id: str,
        domain: str = "",
        conversation: Optional[ConversationContext] = None,
        parent_session_id: Optional[str] = None,
        branch_name: Optional[str] = None,
        root: Optional[Path] = None,
    ) -> None:
        super().__init__(
            session_id=session_id,
            parent_session_id=parent_session_id,
            branch_name=branch_name,
            domain=domain,
            conversation=conversation,
        )
        self._root = _get_root(root)
        self._dir = self._root / session_id
        self._events_path = self._dir / "events.jsonl"

    # -- public surface --------------------------------------------------

    @property
    def session_dir(self) -> Path:
        """The session's directory on disk."""
        return self._dir

    # -- construction helpers --------------------------------------------

    @classmethod
    def create(
        cls,
        *,
        domain: str = "",
        original_proposal: Optional[dict] = None,
        original_user_prompt: str = "",
        session_id: Optional[str] = None,
        parent_session_id: Optional[str] = None,
        branch_name: Optional[str] = None,
        root: Optional[Path] = None,
    ) -> "PersistentSession":
        sid = session_id or new_session_id()
        conv = ConversationContext(
            original_proposal=dict(original_proposal or {}),
            original_user_prompt=original_user_prompt,
        )
        sess = cls(
            session_id=sid,
            domain=domain,
            conversation=conv,
            parent_session_id=parent_session_id,
            branch_name=branch_name,
            root=root,
        )
        sess._ensure_dir()
        sess._write_manifest()
        sess._write_original_proposal()
        sess.append_event({
            "event": "session_started",
            "domain": domain,
            "original_user_prompt": original_user_prompt,
        })
        return sess

    @classmethod
    def load(cls, session_id: str, root: Optional[Path] = None) -> "PersistentSession":
        root = _get_root(root)
        d = root / session_id
        if not d.exists():
            raise FileNotFoundError(f"session {session_id!r} not at {d}")
        manifest = json.loads((d / "manifest.json").read_text())
        original_proposal = {}
        op_path = d / "original_proposal.json"
        if op_path.exists():
            original_proposal = json.loads(op_path.read_text())
        # Re-read events for in-memory mirror
        events = list(_read_events_from_dir(d))
        # Find the session_started event to recover original_user_prompt
        prompt = ""
        for e in events:
            if e.get("event") == "session_started":
                prompt = e.get("original_user_prompt", "")
                break
        conv = ConversationContext(
            original_proposal=original_proposal,
            original_user_prompt=prompt,
        )
        # Replay modification_history from events for ctx.modification_history
        for e in events:
            if e.get("event") == "modification_applied":
                conv.modification_history.append({
                    "version": e.get("version"),
                    "request": e.get("request"),
                    "intent": e.get("intent"),
                    "schema_revisor_output": e.get("schema_revisor_output"),
                    "code_hash": e.get("code_hash", ""),
                    "ts": e.get("ts"),
                })
                conv.current_version = max(conv.current_version, e.get("version", 0))
        sess = cls(
            session_id=session_id,
            domain=manifest.get("domain", ""),
            conversation=conv,
            parent_session_id=manifest.get("parent_session_id"),
            branch_name=manifest.get("branch_name"),
            root=root,
        )
        sess.events = events
        return sess

    def fork(
        self,
        branch_name: str,
        new_session_id: Optional[str] = None,
    ) -> "PersistentSession":
        """Create a child session whose manifest records ``parent_session_id``.

        The child gets the parent's original proposal and prompt, and a
        fresh ``session_started`` event. The parent's events are not copied.
        """
        if self.conversation is None:
            raise RuntimeError("cannot fork session without ConversationContext")
        child = PersistentSession.create(
            domain=self.domain,
            original_proposal=self.conversation.original_proposal,
            original_user_prompt=self.conversation.original_user_prompt,
            session_id=new_session_id,
            parent_session_id=self.session_id,
            branch_name=branch_name,
            root=self._root,
        )
        return child

    # -- write path ------------------------------------------------------

    def _ensure_dir(self) -> None:
        self._dir.mkdir(parents=True, exist_ok=True)
        (self._dir / "turns").mkdir(exist_ok=True)
        (self._dir / "prompts").mkdir(exist_ok=True)
        (self._dir / "snapshots").mkdir(exist_ok=True)

    def _write_manifest(self) -> None:
        (self._dir / "manifest.json").write_text(
            json.dumps(self.to_manifest(), indent=2, sort_keys=True)
        )

    def _write_original_proposal(self) -> None:
        if self.conversation is None:
            return
        (self._dir / "original_proposal.json").write_text(
            json.dumps(self.conversation.original_proposal, indent=2, sort_keys=True)
        )

    def append_event(self, event: dict) -> None:
        """Append to memory and events.jsonl, then rotate if over ``ROTATION_BYTES``.

        Each event is written as one line and rotation moves whole files, so
        no event is split across chunks. Adds ``ts`` if the event lacks one.
        """
        e = dict(event)
        e.setdefault("ts", time.time())
        self.events.append(e)
        self._ensure_dir()
        line = json.dumps(e, default=str, sort_keys=True) + "\n"
        with open(self._events_path, "a") as f:
            f.write(line)
        self._maybe_rotate()


    # -- rotation --------------------------------------------------------

    def _maybe_rotate(self) -> None:
        if not self._events_path.exists():
            return
        if self._events_path.stat().st_size <= ROTATION_BYTES:
            return
        # Cascade: events.jsonl.1 → events.jsonl.2 → drop ; events.jsonl → events.jsonl.1
        for n in range(ROTATION_MAX_FILES - 1, 0, -1):
            src = self._dir / f"events.jsonl.{n}"
            dst = self._dir / f"events.jsonl.{n + 1}"
            if n + 1 > ROTATION_MAX_FILES - 1:
                if src.exists():
                    src.unlink()
                continue
            if src.exists():
                src.rename(dst)
        # Move current → .1, then create new empty current
        shutil.move(str(self._events_path), str(self._dir / "events.jsonl.1"))
        self._events_path.touch()


# -----------------------------------------------------------------------
# Module-level helpers (no class state needed)
# -----------------------------------------------------------------------


def _read_events_from_dir(d: Path) -> Iterator[dict]:
    """Yield events across all rotation files, oldest first."""
    # Older chunks first: .2, .1, current
    files: list[Path] = []
    for n in range(ROTATION_MAX_FILES - 1, 0, -1):
        p = d / f"events.jsonl.{n}"
        if p.exists():
            files.append(p)
    cur = d / "events.jsonl"
    if cur.exists():
        files.append(cur)
    for fp in files:
        for line in fp.read_text().splitlines():
            line = line.strip()
            if not line:
                continue
            try:
                yield json.loads(line)
            except json.JSONDecodeError:
                # Skip a line that is not valid JSON and keep reading.
                continue


def read_events(session_id: str, root: Optional[Path] = None) -> list[dict]:
    """Read all events for a session across rotated chunks, oldest first."""
    d = _get_root(root) / session_id
    return list(_read_events_from_dir(d))


def list_sessions(root: Optional[Path] = None) -> list[str]:
    """Return all session_ids known on disk under ``root``."""
    r = _get_root(root)
    if not r.exists():
        return []
    return sorted([p.name for p in r.iterdir() if p.is_dir()])


__all__ = [
    "PersistentSession",
    "ROTATION_BYTES",
    "ROTATION_MAX_FILES",
    "new_session_id",
    "read_events",
    "list_sessions",
]
