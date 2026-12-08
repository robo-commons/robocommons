"""Cross-platform process-tree cleanup and advisory file locking."""
from contextlib import contextmanager, suppress
import os
import signal
import subprocess


def try_lock_file_exclusive(fp) -> bool:
    """Acquire a non-blocking exclusive advisory lock on ``fp``, or return False."""
    if os.name == "nt":
        import msvcrt
        try:
            fp.seek(0)
            msvcrt.locking(fp.fileno(), msvcrt.LK_NBLCK, 1)
            return True
        except OSError:
            return False
    import fcntl
    try:
        fcntl.flock(fp, fcntl.LOCK_EX | fcntl.LOCK_NB)
        return True
    except BlockingIOError:
        return False


def unlock_file(fp) -> None:
    """Release an advisory lock held on ``fp``."""
    if os.name == "nt":
        import msvcrt
        with suppress(OSError):
            fp.seek(0)
            msvcrt.locking(fp.fileno(), msvcrt.LK_UNLCK, 1)
        return
    import fcntl
    with suppress(OSError):
        fcntl.flock(fp, fcntl.LOCK_UN)


@contextmanager
def exclusive_file_lock(fp):
    """Hold a blocking exclusive advisory lock on ``fp`` for the ``with`` block."""
    if os.name == "nt":
        import msvcrt
        import time
        while True:
            if try_lock_file_exclusive(fp):
                break
            time.sleep(0.01)
        try:
            yield
        finally:
            unlock_file(fp)
    else:
        import fcntl
        fcntl.flock(fp, fcntl.LOCK_EX)
        try:
            yield
        finally:
            with suppress(OSError):
                fcntl.flock(fp, fcntl.LOCK_UN)


def kill_process_tree(pid: int) -> None:
    """Terminate ``pid``, its descendants and its process group.

    On Windows uses ``taskkill /F /T``; on POSIX snapshots ``ps`` parent-child
    links before sending ``SIGKILL`` to descendants and the process group."""
    if os.name == "nt":
        with suppress(OSError, subprocess.SubprocessError):
            subprocess.run(
                ["taskkill", "/F", "/T", "/PID", str(pid)],
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                timeout=5,
                check=False,
            )
        with suppress(ProcessLookupError, PermissionError, OSError):
            os.kill(pid, signal.SIGTERM)
        return

    sig = getattr(signal, "SIGKILL", signal.SIGTERM)
    children = {}
    with suppress(OSError, ValueError, subprocess.SubprocessError):
        rows = subprocess.check_output(
            ["ps", "-e", "-o", "pid=,ppid="], text=True, timeout=5)
        for row in rows.splitlines():
            child, parent = map(int, row.split())
            children.setdefault(parent, []).append(child)
    owned = [pid]
    for parent in owned:
        owned.extend(children.get(parent, ()))
    for child in reversed(owned[1:]):
        with suppress(ProcessLookupError, PermissionError, OSError):
            os.kill(child, sig)
    if hasattr(os, "killpg"):
        with suppress(ProcessLookupError, PermissionError, OSError):
            os.killpg(pid, sig)
