"""Per-task shared state looked up by id: a working directory, an event queue, a lock.

Code that does not share a call chain, such as separate pipeline stages or
sub-agents, reaches the same :class:`TaskLock` by calling
``get_task_lock(task_lock_id)`` with the same id. The note-taking tools keep
each task's notes in the lock's ``notes/`` directory, so notes from one
validation phase are readable in the next.

Storage is ``~/.<framework>/sessions/_taskruns/<safe_id>/``. The working
directory is created on first use. Releasing a lock removes the registry
entry and keeps the files unless the caller asks to delete them.
"""
from __future__ import annotations

from contextlib import suppress
import re
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path
from queue import Queue
from typing import Any, Dict, Optional


_REGISTRY_LOCK = threading.Lock()
_TASK_LOCKS: Dict[str, "TaskLock"] = {}


# Filesystem-safe characters; everything else is collapsed to underscore.
_PATH_SAFE_RE = re.compile(r"[^A-Za-z0-9._-]+")


def _safe_id(task_lock_id: str) -> str:
    """Return a filesystem-safe representation of an arbitrary id string.

    Collapses runs of unsafe characters to single underscores. Limits
    length to 200 chars to stay well under OS PATH_MAX even when nested
    under sessions root + notes/ subdir.

    Empty string after sanitization → ``"_anon"`` (never an empty path
    component, which would collide with the parent directory itself).
    """
    safe = _PATH_SAFE_RE.sub("_", task_lock_id).strip("_") or "_anon"
    return safe[:200]


def _default_root() -> Path:
    """Resolve the TaskLock storage root.

    Default: ``~/.<framework>/sessions/_taskruns/``. The ``TASKLOCK_ROOT``
    setting (``ROBOCOMMONS_TASKLOCK_ROOT``) overrides it.
    """
    from robocommons.core.env import genv
    env_root = genv("TASKLOCK_ROOT")
    if env_root:
        return Path(env_root)
    from robocommons.core.framework import framework_name
    return Path.home() / f".{framework_name()}" / "sessions" / "_taskruns"


@dataclass
class TaskLock:
    """One task's working directory, event queue and lock.

    Get one from :func:`get_task_lock`, which keeps a single instance per
    id; constructing one directly bypasses the registry.

    Nothing touches the filesystem until :meth:`ensure_working_dir` or
    :meth:`notes_dir` is called.

    ``events`` is a thread-safe, in-process :class:`Queue` that stages can
    ``put()`` to and ``get()`` from. It is not persisted; the
    ``PersistentSession`` event log is the on-disk record.
    """

    id: str
    safe_id: str
    root: Path
    lock: threading.Lock = field(default_factory=threading.Lock)
    events: "Queue[Dict[str, Any]]" = field(default_factory=Queue)
    created_at: float = field(default_factory=time.monotonic)
    _wd_created: bool = False

    @property
    def working_directory(self) -> Path:
        """Path to this task's working directory, without creating it."""
        return self.root / self.safe_id

    def ensure_working_dir(self) -> Path:
        """Create the working directory if missing and return it. Thread-safe.

        Mode 0o700, owner only, because notes can hold intermediate task state.
        """
        with self.lock:
            wd = self.working_directory
            if not self._wd_created:
                wd.mkdir(parents=True, exist_ok=True, mode=0o700)
                self._wd_created = True
            return wd

    def notes_dir(self) -> Path:
        """Path to the per-task notes subdir (created on demand)."""
        wd = self.ensure_working_dir()
        notes = wd / "notes"
        notes.mkdir(parents=True, exist_ok=True, mode=0o700)
        return notes


def get_task_lock(
    task_lock_id: str,
    *,
    root: Optional[Path] = None,
) -> TaskLock:
    """Return the TaskLock for ``task_lock_id``, creating it on first call.

    Every caller with the same id gets the same instance. The id may
    contain any characters; it is sanitized for the path
    ``<root>/<safe_id>/``. ``root`` defaults to
    ``~/.<framework>/sessions/_taskruns/`` (the ``TASKLOCK_ROOT`` setting
    overrides it) and is ignored once the lock exists. Raises ValueError on
    an empty id. Thread-safe.
    """
    if not task_lock_id:
        raise ValueError("task_lock_id must be a non-empty string")
    with _REGISTRY_LOCK:
        existing = _TASK_LOCKS.get(task_lock_id)
        if existing is not None:
            return existing
        safe = _safe_id(task_lock_id)
        actual_root = root if root is not None else _default_root()
        tl = TaskLock(
            id=task_lock_id,
            safe_id=safe,
            root=actual_root,
        )
        _TASK_LOCKS[task_lock_id] = tl
        return tl


def release_task_lock(
    task_lock_id: str,
    *,
    delete_working_dir: bool = False,
) -> bool:
    """Remove ``task_lock_id`` from the registry.

    Returns True if a lock was removed, False if no such lock existed.
    The working directory stays on disk, so notes remain for later review,
    unless ``delete_working_dir=True``.

    Thread-safe.
    """
    with _REGISTRY_LOCK:
        tl = _TASK_LOCKS.pop(task_lock_id, None)
    if tl is None:
        return False
    if delete_working_dir and tl._wd_created:
        import shutil
        with suppress(Exception):
            shutil.rmtree(tl.working_directory, ignore_errors=True)
    return True


def active_task_lock_ids() -> list:
    """Return a copy of the ids of the registered TaskLocks."""
    with _REGISTRY_LOCK:
        return list(_TASK_LOCKS.keys())


__all__ = [
    "TaskLock",
    "get_task_lock",
    "release_task_lock",
    "active_task_lock_ids",
]
