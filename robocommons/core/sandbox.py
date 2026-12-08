"""Run generated Python in resource-limited subprocesses, one simulation at a time.

rlimits and, on macOS, a sandbox-exec (seatbelt) profile constrain the child.
This is not a portable filesystem or network isolation boundary.

``run_in_sandbox(code, config=...)`` runs a complete script and returns a
``SandboxResult``; the script hands back data with ``emit_result``.
``resolve_sandbox_config(tool_name)`` builds a tool's ``SandboxConfig`` from
``sandbox_manifest.yaml``, a profile and per-call overrides.

Sections, in order:

- admitting one simulation at a time: a semaphore with MUJOCO_CONCURRENCY
  slots (default 1) and, with one slot, a file lock under the state root
  (or MUJOCO_LOCK_ROOT);
- the manifest file's path and cache, and the profile setting;
- what a run takes and returns: ``SandboxConfig`` and ``SandboxResult``;
- running code: ``run_in_sandbox``, ``emit_result`` and its result markers,
  the rlimits and the seatbelt profile;
- the framework's interpreter and environment:
  ``framework_runtime_environment``, ``framework_source_roots``,
  ``preflight_sandbox_python`` and ``run_in_framework_runtime``;
- limits per tool from the manifest: ``resolve_sandbox_config`` and
  ``load_sandbox_manifest``.
"""
from __future__ import annotations

from robocommons.core.env import cache_dir, genv, set_runtime_env, state_dir

from contextlib import suppress
import dataclasses
import json
import logging
import os
try:
    import resource
except ImportError:  # Windows has no POSIX resource module
    resource = None  # type: ignore[assignment]
import subprocess
import sys
import tempfile
import threading
import time


# ── Admitting one simulation at a time ───────────────────────────────────────


# At most this many physics sandboxes at once (see run_in_sandbox); raise
# MUJOCO_CONCURRENCY on machines with memory to spare.
_MUJOCO_CONCURRENCY = max(
    1, int(genv("MUJOCO_CONCURRENCY", "1") or "1")
)


_MUJOCO_GATE = threading.Semaphore(_MUJOCO_CONCURRENCY)


import contextlib


import uuid


from pathlib import Path


from typing import Any, Dict, Optional


@contextlib.contextmanager
def _mujoco_gate(*, deadline_monotonic: Optional[float] = None):
    """Admit one simulation at a time per state root.

    Separate state roots run concurrently; MUJOCO_LOCK_ROOT names one shared
    lock dir instead. Raises TimeoutError if ``deadline_monotonic`` passes while
    queueing; without a deadline, waits indefinitely. MUJOCO_CONCURRENCY > 1
    skips the cross-process lock.
    """
    if deadline_monotonic is None:
        _MUJOCO_GATE.acquire()
    else:
        remaining = deadline_monotonic - time.monotonic()
        if remaining <= 0 or not _MUJOCO_GATE.acquire(timeout=remaining):
            raise TimeoutError("session deadline expired before sandbox spawn (MuJoCo semaphore wait)")
    try:
        with contextlib.ExitStack() as stack:
            if _MUJOCO_CONCURRENCY == 1:
                from robocommons.utils.process import try_lock_file_exclusive, unlock_file
                root = Path(genv("MUJOCO_LOCK_ROOT") or state_dir())
                root = root.expanduser()
                root.mkdir(parents=True, exist_ok=True)
                lock_path = root / "mujoco.lock"
                lock_fh = stack.enter_context(lock_path.open("a+"))
                waiting = False
                while True:
                    if deadline_monotonic is not None and time.monotonic() >= deadline_monotonic:
                        raise TimeoutError("session deadline expired before sandbox spawn (MuJoCo file lock wait)")
                    if try_lock_file_exclusive(lock_fh):
                        stack.callback(unlock_file, lock_fh)
                        break
                    if not waiting:
                        print(f"[sandbox] waiting on MuJoCo gate {lock_path}",
                              file=sys.stderr, flush=True)
                        waiting = True
                    remaining = (deadline_monotonic - time.monotonic()
                                 if deadline_monotonic is not None else 0.5)
                    time.sleep(max(0.0, min(0.5, remaining)))
                lock_fh.seek(0)
                lock_fh.truncate()
                lock_fh.write(f"{os.getpid()}\n")
                lock_fh.flush()
            if deadline_monotonic is not None and time.monotonic() >= deadline_monotonic:
                raise TimeoutError("session deadline expired before sandbox spawn")
            yield
    finally:
        _MUJOCO_GATE.release()


logger = logging.getLogger(__name__)


# ── The manifest file, its cache and the profile setting ─────────────────────

_DEFAULT_MANIFEST_PATH = Path(__file__).resolve().parent / "sandbox_manifest.yaml"


# Read once per process; reset with load_sandbox_manifest(path, force_reload=True).
_MANIFEST_CACHE: Dict[str, Any] = {}


_MANIFEST_CACHE_PATH: Optional[Path] = None


# ── What a run takes and returns ─────────────────────────────────────────────


@dataclasses.dataclass(frozen=True)
class SandboxConfig:
    """Resource limits and options for one sandbox run."""

    cpu_seconds: int = 30
    """CPU-time limit (RLIMIT_CPU, soft = hard). The child gets SIGXCPU past it."""

    memory_mb: int = 4096
    """Address-space cap (RLIMIT_AS) in MB. Allocations fail past it, and the
    child usually dies with MemoryError or a signal. Python plus MuJoCo
    reserves 1-2 GB of virtual memory on macOS before doing any work, hence
    the headroom. macOS often refuses RLIMIT_AS; the child then runs without
    it."""

    max_subprocesses: int = 0
    """RLIMIT_NPROC cap against fork bombs; ``0`` (default) leaves it unset.
    RLIMIT_NPROC counts all of the user's processes, not the child's, so a
    nonzero cap can stop the child from forking at all."""

    wall_timeout_seconds: float = 60.0
    """Wall-clock limit in seconds, enforced by the parent with SIGKILL.

    The wait for admission is bounded by the same amount."""

    cwd: Optional[Path] = None
    """Working directory for the child. None creates a temporary directory and
    deletes it afterwards. Set it when the code expects input files staged
    there."""

    env_overrides: Dict[str, str] = dataclasses.field(default_factory=dict)
    """Extra env vars merged into os.environ for the child."""

    python_executable: Optional[str] = None
    """Interpreter for the child. None uses framework_runtime_environment()'s
    choice: the SANDBOX_PYTHON setting, MCP_PYTHON, the framework's
    runtime_python(), then sys.executable."""

    network: str = "deny"
    """Declared network policy from the manifest, ``"deny"`` (default) or
    ``"allow"``. run_in_sandbox does not read it; on macOS the seatbelt
    profile denies network access either way."""

    allow_write_dirs: tuple = ()
    """Declared absolute path prefixes the tool may write outside its cwd,
    from the manifest. run_in_sandbox does not read it. A tuple, so the
    config stays hashable."""

    strict_permissions: Optional[bool] = None
    """Block the run on a permission-check hit.

    run_in_sandbox always runs prefilter_chain's shell, path and URL checks
    before spawning. When True, any hit returns
    ``SandboxResult(ok=False, error_kind="permission_denied")`` without
    spawning; when False, hits are only logged as ``[permissions]``
    telemetry. None (default) follows ``ROBOEVAL_PERMISSION_FAIL_LOUD``,
    which is off unless set."""


@dataclasses.dataclass(frozen=True)
class SandboxResult:
    """Outcome of one sandbox run."""

    ok: bool
    """True if the child emitted a parseable payload and exited 0. A timeout
    after the payload was emitted counts as exit 0."""

    error_kind: str
    """One of ok, timeout, oom, cpu_limit, exec_error, parse_error,
    permission_denied."""

    exit_code: Optional[int]
    """Child exit code, negative for a signal. None if it timed out or never ran."""

    elapsed_s: float

    stdout: str
    stderr: str

    payload: Optional[Dict[str, Any]] = None
    """Parsed JSON between the BEGIN/END markers, or None when absent/invalid."""

    sandbox_id: str = ""
    """Short hex id used in telemetry."""

    queue_s: float = 0.0
    """Time waiting for simulation admission, excluding subprocess execution."""

    execution_s: float = 0.0
    """Time from admission through child completion or termination."""


# ── Running code in a subprocess ─────────────────────────────────────────────


def _with_host_memory_override(cfg: SandboxConfig) -> SandboxConfig:
    """Apply the host's ROBOCOMMONS_SANDBOX_MEMORY_MB address-space cap, if set.

    RLIMIT_AS caps virtual address space, not resident memory. On Linux the
    NVIDIA EGL/CUDA user-space driver alone reserves several GB of address
    space, so a MuJoCo env with an offscreen renderer can peak near 16 GB of
    VmSize at ~1 GB RSS and fail its first allocation ("engine error: Could
    not allocate memory") under the manifest's 4-8 GB caps. Operators on such
    hosts raise the cap here; 0 disables it. Unset: the manifest value stands.
    """
    raw = genv("SANDBOX_MEMORY_MB")
    if raw is None or not str(raw).strip():
        return cfg
    try:
        mb = int(str(raw).strip())
    except ValueError:
        mb = -1
    if mb < 0:
        # A typo must not turn into "no limit"; only an explicit 0 disables the cap.
        logger.warning("ignoring ROBOCOMMONS_SANDBOX_MEMORY_MB=%r: expected 0 or a "
                       "positive number of MB", raw)
        return cfg
    return dataclasses.replace(cfg, memory_mb=mb)


def run_in_sandbox(
    code: str,
    *,
    config: Optional[SandboxConfig] = None,
    deadline_monotonic: Optional[float] = None,
) -> SandboxResult:
    """Execute Python source in a resource-limited subprocess.

    ``code`` is a complete script, imports included. It returns data by
    calling ``emit_result(payload)``, which arrives as SandboxResult.payload.
    By default runs are admitted one at a time (see _mujoco_gate). The wait
    for admission and the run itself are each capped by
    ``config.wall_timeout_seconds``, by ``deadline_monotonic`` (a
    time.monotonic() value) and by the session's WALL_DEADLINE_EPOCH setting.
    Child failures are reported in SandboxResult.error_kind, not raised.
    """
    cfg = _with_host_memory_override(config or SandboxConfig())
    sid = uuid.uuid4().hex[:8]

    # Shell/path/url prefilter: blocks the spawn in strict mode, else only warns.
    from robocommons.validation.permissions import prefilter_chain
    _perm_result = prefilter_chain(code, strict=cfg.strict_permissions)
    if not _perm_result.safe:
        _emit_telemetry(
            f"[sandbox] result id={sid} ok=False kind=permission_denied "
            f"reason={_perm_result.reason!r}"
        )
        return SandboxResult(
            ok=False,
            error_kind="permission_denied",
            exit_code=None,
            elapsed_s=0.0,
            stdout="",
            stderr=f"permission prefilter blocked spawn: {_perm_result.reason}",
            payload=None,
            sandbox_id=sid,
        )

    own_tempdir = cfg.cwd is None
    tempdir_ctx = tempfile.TemporaryDirectory(prefix=f"sandbox_{sid}_") if own_tempdir else None
    cwd = Path(tempdir_ctx.name) if tempdir_ctx else Path(cfg.cwd)  # type: ignore[arg-type]
    cwd.mkdir(parents=True, exist_ok=True)

    code_path = cwd / "_agent_proposal.py"
    code_path.write_text(code, encoding="utf-8")

    python, env = framework_runtime_environment(
        python_executable=cfg.python_executable, env_overrides=cfg.env_overrides)
    # numba caches next to the source file, which the seatbelt denies (numba then
    # raises instead of degrading); use the sandbox cwd. A caller's setting wins.
    env.setdefault("NUMBA_CACHE_DIR", str(cwd / ".numba_cache"))
    # The seatbelt denies ~/.matplotlib, and rebuilding the font cache costs
    # ~10 s CPU per sandbox; use the persistent harness cache instead.
    _mpl_root = genv("REPO_ROOT")  # never empty: repo_root() falls back to the package
    if _mpl_root and "MPLCONFIGDIR" not in env:
        _mpl_dir = str(cache_dir(_mpl_root) / "mpl")
        with suppress(Exception):  # unwritable: the child uses its default
            os.makedirs(_mpl_dir, exist_ok=True)
            env["MPLCONFIGDIR"] = _mpl_dir
    # mujoco_warp JIT-compiles ~9 s of kernels into ~/Library/Caches/warp, which
    # the seatbelt denies; a persistent cache compiles them once.
    if _mpl_root and "WARP_CACHE_PATH" not in env:
        _warp_dir = str(cache_dir(_mpl_root) / "warp")
        with suppress(Exception):  # unwritable: the child re-JITs from cold
            os.makedirs(_warp_dir, exist_ok=True)
            env["WARP_CACHE_PATH"] = _warp_dir
    # BLAS/OpenMP pools size themselves to the host's core count and reserve
    # per-thread buffers at import. On many-core Linux hosts
    # that reservation exceeds the RLIMIT_AS cap below and scipy's bundled
    # OpenBLAS hangs during import, so every phase reports exec_error with no
    # traceback. One thread is enough for single-scene probes; a caller's
    # setting wins.
    for _var in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
        env.setdefault(_var, "1")
    # MUJOCO_GL is left to the OS default; override via env_overrides.

    _emit_telemetry(
        f"[sandbox] start id={sid} code_chars={len(code)} "
        f"cpu_s={cfg.cpu_seconds} mem_mb={cfg.memory_mb} "
        f"timeout_s={cfg.wall_timeout_seconds}"
    )

    t0 = time.monotonic()
    exit_code: Optional[int] = None
    stdout = ""
    stderr = ""
    error_kind = "ok"

    argv = _seatbelt_argv([python, str(code_path)], cwd=str(cwd), sid=sid)

    # Physics sandboxes use up to 4 GB each and several at once can OOM the
    # machine, so admission is serialized here and callers may overlap freely.
    queue_started = time.monotonic()
    execution_started = None
    queue_s = 0.0
    admission_deadline = queue_started + cfg.wall_timeout_seconds
    if deadline_monotonic is not None:
        admission_deadline = min(admission_deadline, deadline_monotonic)
    with suppress(KeyError, ValueError, TypeError):
        import math
        inherited_remaining = float(genv('WALL_DEADLINE_EPOCH', environ=env)) - time.time()
        if math.isfinite(inherited_remaining):
            inherited_deadline = time.monotonic() + inherited_remaining
            admission_deadline = (inherited_deadline if admission_deadline is None
                                  else min(admission_deadline, inherited_deadline))
    try:
        with _mujoco_gate(deadline_monotonic=admission_deadline):
            execution_started = time.monotonic()
            queue_s = execution_started - queue_started
            # Computed after admission: queueing spends the same session budget.
            timeout = cfg.wall_timeout_seconds
            if deadline_monotonic is not None:
                timeout = min(timeout, max(0.0, deadline_monotonic - time.monotonic()))
            with suppress(KeyError, ValueError, TypeError):
                import math
                remaining = float(genv('WALL_DEADLINE_EPOCH', environ=env)) - time.time()
                if math.isfinite(remaining):
                    timeout = min(timeout, max(0.0, remaining))
            if timeout <= 0:
                raise TimeoutError("session deadline expired before sandbox spawn")
            _emit_telemetry(f"[sandbox] admitted id={sid} effective_timeout_s={timeout:g}")
            proc = subprocess.Popen(
                argv,
                cwd=str(cwd),
                env=env,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                preexec_fn=_preexec(cfg) if os.name == "posix" else None,
                text=True,
                start_new_session=True,
            )
            try:
                stdout, stderr = proc.communicate(timeout=timeout)
                exit_code = proc.returncode
            except subprocess.TimeoutExpired:
                # Kill the process group/tree: under seatbelt the child is sandbox-exec,
                # and an orphaned python grandchild would hold stdout open forever.
                from robocommons.utils.process import kill_process_tree
                kill_process_tree(proc.pid)
                with suppress(OSError):
                    proc.kill()
                stdout, stderr = proc.communicate()
                exit_code = None
                error_kind = "timeout"
    except TimeoutError as exc:
        stderr = str(exc)
        error_kind = "timeout"
    except Exception as exc:
        stderr = f"sandbox spawn failed: {exc!r}\n{stderr}"
        error_kind = "exec_error"

    finished = time.monotonic()
    elapsed = finished - t0
    if execution_started is None:
        queue_s = finished - queue_started
    execution_s = finished - execution_started if execution_started is not None else 0.0
    payload = _parse_payload(stdout) if stdout else None

    # Check the signal (returncode = -signum) first: a SIGXCPU kill leaves no
    # traceback, and labelled exec_error it would go to a code fix that cannot help.
    if error_kind == "ok" and exit_code is not None and exit_code != 0:
        lowered = stderr.lower()
        if exit_code < 0:
            import signal as _signal
            sig = -exit_code
            sigxcpu = getattr(_signal, "SIGXCPU", None)
            sigkill = getattr(_signal, "SIGKILL", None)
            if sigxcpu is not None and sig == int(sigxcpu):
                error_kind = "cpu_limit"        # a resource limit, not a code bug
            elif sigkill is not None and sig == int(sigkill) and (
                "memory" in lowered or "cannot allocate" in lowered
            ):
                error_kind = "oom"
            else:
                error_kind = "exec_error"
        elif "memoryerror" in lowered or "cannot allocate memory" in lowered:
            error_kind = "oom"
        elif "sigxcpu" in lowered or "cpu time limit" in lowered:
            error_kind = "cpu_limit"
        else:
            error_kind = "exec_error"

    # The payload is the probe's last statement, so a timeout after it is a
    # shutdown hang (e.g. MolmoSpaces Py_FinalizeEx), not lost work.
    if error_kind == "timeout" and payload is not None:
        error_kind = "ok"
        exit_code = 0
        stderr += "\n[sandbox] teardown hang after payload emit — killed group"
    ok = error_kind == "ok" and exit_code == 0 and payload is not None
    if not ok and error_kind == "ok":
        error_kind = "parse_error" if exit_code == 0 else error_kind

    _emit_telemetry(
        f"[sandbox] result id={sid} ok={ok} kind={error_kind} "
        f"exit={exit_code} elapsed_s={elapsed:.3f} queue_s={queue_s:.3f} execution_s={execution_s:.3f}"
    )
    if payload is not None:
        _emit_telemetry(
            f"[sandbox] payload id={sid} bytes={len(json.dumps(payload))} parsed=True"
        )

    if tempdir_ctx is not None:
        tempdir_ctx.cleanup()

    return SandboxResult(
        ok=ok,
        error_kind=error_kind,
        exit_code=exit_code,
        elapsed_s=elapsed,
        queue_s=queue_s,
        execution_s=execution_s,
        stdout=stdout,
        stderr=stderr,
        payload=payload,
        sandbox_id=sid,
    )


_BEGIN = "__SANDBOX_RESULT_BEGIN__"


_END = "__SANDBOX_RESULT_END__"


def emit_result(payload: Dict[str, Any]) -> None:
    """Helper for sandboxed code to emit a structured return payload.

    Usage inside the child code:

        from robocommons.core.sandbox import emit_result
        emit_result({"ok": True, "value": 42})

    The parent picks this up via SandboxResult.payload.
    """
    sys.stdout.flush()
    print(_BEGIN, flush=True)
    print(json.dumps(payload), flush=True)
    print(_END, flush=True)


def _parse_payload(stdout: str) -> Optional[Dict[str, Any]]:
    """Extract the JSON object between BEGIN/END markers, if present."""
    if _BEGIN not in stdout or _END not in stdout:
        return None
    try:
        chunk = stdout.split(_BEGIN, 1)[1].split(_END, 1)[0].strip()
        return json.loads(chunk)
    except (json.JSONDecodeError, IndexError) as exc:
        logger.debug("sandbox payload parse failed: %s", exc)
        return None


def _preexec(cfg: SandboxConfig):
    """A preexec_fn that applies ``cfg``'s rlimits in the child, after fork and before exec."""
    if resource is None:
        return None

    cpu = int(cfg.cpu_seconds)
    mem_bytes = int(cfg.memory_mb) * 1024 * 1024
    max_proc = int(cfg.max_subprocesses)

    def _apply() -> None:
        # soft = hard, so a SIGXCPU handler cannot outlive the cap.
        with suppress(ValueError, OSError, AttributeError):
            resource.setrlimit(resource.RLIMIT_CPU, (cpu, cpu))
        # macOS may refuse RLIMIT_AS; carry on without it. memory_mb=0 skips it.
        if mem_bytes > 0:
            with suppress(ValueError, OSError, AttributeError):
                resource.setrlimit(resource.RLIMIT_AS, (mem_bytes, mem_bytes))
        # Off by default: macOS counts RLIMIT_NPROC per user, so a cap can
        # block the child's own forks.
        if max_proc > 0:
            with suppress(ValueError, OSError, AttributeError):
                resource.setrlimit(resource.RLIMIT_NPROC, (max_proc, max_proc))

    return _apply


def _sbpl_escape(path_str: str) -> str:
    """Escape backslashes and double quotes for macOS Seatbelt SBPL string literals."""
    return str(path_str).replace("\\", "\\\\").replace('"', '\\"')


def _seatbelt_argv(base_argv: list, *, cwd: str, sid: str = "") -> list:
    """Wrap ``base_argv`` in macOS ``sandbox-exec``: no network, limited writes.

    Writes are allowed only to the temp directories, ``cwd``, the framework's
    sandbox_writable_subtrees() and the shared cache; reads stay allowed. On
    by default on darwin; any SEATBELT setting other than ``1`` disables it
    (the deny rules can upset GL backends on some macOS versions). The rlimits
    from preexec_fn survive the exec, so both layers apply. Returns
    ``base_argv`` unchanged on other platforms.
    """
    if sys.platform != "darwin":
        return base_argv
    if genv("SEATBELT", "1") != "1":
        return base_argv
    # Frameworks may generate assets into their own tree (e.g. RoboEval's
    # letter cubes); allow writes to the subtrees the descriptor declares.
    _subtrees = []
    try:
        from robocommons.core.framework import active_framework
        _subtrees = list(active_framework().sandbox_writable_subtrees() or [])
    except Exception:
        _subtrees = []
    if not _subtrees:
        # No fallback: an empty list means the framework allows no asset writes.
        import sys as _sys_sb
        print(
            "[sandbox] no writable asset subtrees declared by the active "
            "framework — on-demand asset generation will be read-only",
            file=_sys_sb.stderr, flush=True,
        )
    # Shared harness cache (stable poses, matplotlib, warp), reused across sandboxes.
    _cache_root = genv("REPO_ROOT") or ""
    if _cache_root:
        _subtrees.append(
            str(cache_dir(_cache_root)))
    _asset_rule = "".join(
        f'  (subpath "{_sbpl_escape(s)}")\n' for s in _subtrees if s
    )
    profile = (
        '(version 1)\n'
        '(allow default)\n'
        '(deny network*)\n'
        '(deny file-write*)\n'
        '(allow file-write*\n'
        '  (subpath "/tmp")\n'
        '  (subpath "/private/tmp")\n'
        '  (subpath "/private/var/folders")\n'
        f'  (subpath "{_sbpl_escape(cwd)}")\n'
        f'{_asset_rule}'
        '  (literal "/dev/null")\n'
        '  (literal "/dev/dtracehelper")\n'
        ')\n'
    )
    _emit_telemetry(f"[sandbox][seatbelt] id={sid} enabled=1 cwd={cwd}")
    return ["sandbox-exec", "-p", profile] + base_argv


def _emit_telemetry(line: str) -> None:
    """Write one ``[sandbox]`` telemetry line to stderr."""
    from robocommons.core.session.telemetry import emit_raw as _telemetry_emit_raw
    _telemetry_emit_raw(line)


# ── The framework's interpreter and environment ──────────────────────────────


def framework_runtime_environment(*, python_executable=None, env_overrides=None):
    """Return ``(python, env)`` for running code under the active framework.

    The framework is the FRAMEWORK setting in ``env_overrides`` if given
    (ValueError if it does not resolve), else active_framework(); a FRAMEWORK
    value inherited from os.environ does not replace it. The interpreter is
    ``python_executable``, else the SANDBOX_PYTHON or MCP_PYTHON setting, else
    the framework's runtime_python(), else sys.executable; FileNotFoundError
    if it does not exist. ``env`` is os.environ plus ``env_overrides``, with
    FRAMEWORK, MCP_PYTHON and SANDBOX_PYTHON set for children, the
    interpreter's directory first on PATH, and PYTHONPATH starting with the
    package's parent, the package and the framework's sandbox_pythonpath().
    """
    from robocommons.core.framework import active_framework, resolve_framework

    overrides = dict(env_overrides or {})
    fw = active_framework()
    if genv('FRAMEWORK', environ=overrides):
        fw = resolve_framework(genv('FRAMEWORK', environ=overrides))
        if fw is None:
            raise ValueError("Explicit execution framework did not resolve")
    declared = getattr(fw, "runtime_python", None)
    python = (python_executable or genv("SANDBOX_PYTHON")
              or genv("MCP_PYTHON") or (declared() if callable(declared) else None)
              or sys.executable)
    if not Path(python).is_file():
        raise FileNotFoundError(f"Framework interpreter does not exist: {python!r}")
    env = dict(os.environ)
    env.update(overrides)
    for key in overrides:
        prefix = next((p for p in ("ROBOCOMMONS_", "ROBOEVAL_") if key.startswith(p)), None)
        if prefix and key != "ROBOEVAL_REPO_ROOT":
            name = key[len(prefix):]
            set_runtime_env(name, genv(name, environ=overrides), env)
    set_runtime_env('FRAMEWORK', f"{type(fw).__module__}:{type(fw).__name__}", env)
    set_runtime_env('MCP_PYTHON', str(python), env)
    set_runtime_env('SANDBOX_PYTHON', str(python), env)
    if genv("FRAMEWORK", environ=overrides):
        if "ROBOCOMMONS_FW_CONTENT_TOKEN" not in overrides:
            env.pop("ROBOCOMMONS_FW_CONTENT_TOKEN", None)
    elif not env.get("ROBOCOMMONS_FW_CONTENT_TOKEN"):
        with suppress(Exception):
            from robocommons.core.scene_assembly import _framework_content_token
            _fw_tok = _framework_content_token()
            if _fw_tok:
                env["ROBOCOMMONS_FW_CONTENT_TOKEN"] = str(_fw_tok)
    # Put the interpreter's dir first on PATH; absolute(), not resolve(), keeps a venv's bin.
    env["PATH"] = os.pathsep.join(dict.fromkeys(
        p for p in [str(Path(python).absolute().parent), *env.get("PATH", "").split(os.pathsep)] if p))
    here = Path(__file__).resolve()
    root = getattr(fw, "sandbox_pythonpath", None)
    root = root() if callable(root) else None
    paths = [str(here.parents[2]), str(here.parents[1])]
    with suppress(Exception):
        mod = sys.modules.get(type(fw).__module__)
        mod_file = getattr(mod, "__file__", None)
        if mod_file:
            depth = type(fw).__module__.count(".")
            paths.append(str(Path(mod_file).resolve().parents[depth]))
    paths += [str(root)] if root else []
    paths += env.get("PYTHONPATH", "").split(os.pathsep)
    env["PYTHONPATH"] = os.pathsep.join(dict.fromkeys(p for p in paths if p))
    return str(python), env


def framework_source_roots(checkout=None):
    """Return the source trees: checkout, package parent and framework root.

    That is ``checkout`` (default repo_root()), the installed package's parent
    and the active framework's sandbox_pythonpath(), resolved and
    deduplicated. Authoring agents may read these but not write them, even
    when a framework lives under /tmp where writes are otherwise allowed.
    Raises ValueError if a path contains a glob character."""
    from robocommons.core.env import repo_root
    from robocommons.core.framework import active_framework

    native = getattr(active_framework(), "sandbox_pythonpath", None)
    roots = (checkout or repo_root(), Path(__file__).resolve().parents[2],
             native() if callable(native) else None)
    resolved = tuple(dict.fromkeys(Path(p).resolve() for p in roots if p))
    # Reject glob metacharacters because Claude permission rules interpret paths as globs.
    # Backslash is only rejected on POSIX since it is the path separator on Windows.
    bad_chars = "*?[]!#" + ("\\" if os.name == "posix" else "")
    for path in resolved:
        if any(char in str(path) for char in bad_chars):
            raise ValueError(f"Native sandbox source root contains glob metacharacters: {path}. "
                             "Use a checkout path without * ? [ ] \\ ! #.")
    return resolved


_PREFLIGHT_CACHE: dict = {}  # (runtime, namespaces) -> error string, "" on success


def preflight_sandbox_python(timeout_s: float = 30.0) -> None:
    """Check the sandbox interpreter can import mujoco and the framework's packages.

    Run it before any model calls: a broken interpreter cannot be repaired by
    editing task code, so it should fail before an authoring session starts.
    Uses the interpreter run_in_sandbox would (framework_runtime_environment).
    Raises RuntimeError on failure. The result is cached per interpreter,
    framework, PYTHONPATH and package list, so it costs one subprocess."""
    import subprocess
    python, env = framework_runtime_environment()
    ns = ["mujoco"]
    with suppress(Exception):
        from robocommons.core.framework import active_framework
        fn = getattr(active_framework(), "project_namespaces", None)
        ns += [n for n in (fn() if callable(fn) else ()) or () if n != "robocommons"]
    key = (python, genv('FRAMEWORK', environ=env), env["PYTHONPATH"], tuple(ns))
    if key in _PREFLIGHT_CACHE:
        if _PREFLIGHT_CACHE[key]:
            raise RuntimeError(_PREFLIGHT_CACHE[key])
        return
    stmt = "; ".join(f"import {n}" for n in ns)
    try:
        r = subprocess.run([python, "-c", stmt], capture_output=True,
                           text=True, timeout=timeout_s, env=env)
        err = "" if r.returncode == 0 else (
            f"sandbox interpreter {python!r} cannot run {stmt!r}: "
            f"{(r.stderr or '').strip().splitlines()[-1] if r.stderr else r.returncode} "
            f"— fix the env or export ROBOCOMMONS_SANDBOX_PYTHON to the framework "
            f"conda env's python; no fix agent can repair this.")
    except (OSError, subprocess.TimeoutExpired) as exc:
        err = (f"sandbox interpreter {python!r} failed preflight: {exc} — "
               f"check ROBOCOMMONS_SANDBOX_PYTHON.")
    _PREFLIGHT_CACHE[key] = err
    if err:
        raise RuntimeError(err)


def run_in_framework_runtime(script: str, payload: dict,
                             *, timeout_s: int = 300) -> dict:
    """Run a small JSON-in, JSON-out job in the framework's interpreter.

    Some framework code needs third-party packages (skimage, compress_json,
    ...) that this process's environment may lack. The job runs in one
    blocking subprocess with the interpreter and environment from
    framework_runtime_environment(): ``payload`` goes to stdin as JSON, and
    the last nonempty stdout line is parsed as the JSON result. Raises
    RuntimeError on a nonzero exit or no output, and a JSON error on
    unparseable output; callers decide whether to continue without it.
    """
    python, env = framework_runtime_environment()
    proc = subprocess.run(
        [python, "-c", script], input=json.dumps(payload),
        capture_output=True, text=True, timeout=timeout_s, env=env,
    )
    if proc.returncode != 0:
        raise RuntimeError(
            f"framework-runtime job failed rc={proc.returncode}: "
            f"{(proc.stderr or '')[-400:]}")
    lines = [ln for ln in (proc.stdout or "").splitlines() if ln.strip()]
    if not lines:
        raise RuntimeError("framework-runtime job produced no output: "
                           + (proc.stderr or "")[-400:])
    return json.loads(lines[-1])


# ── Limits per tool from the manifest ────────────────────────────────────────


# The manifest (robocommons/core/sandbox_manifest.yaml) declares per-tool resource
# policy. `resolve_sandbox_config(tool_name, profile=...)` composes:
#
#     defaults  <-  tools.<name>  <-  profiles.<p>._global  <-  profiles.<p>.tools.<name>  <-  overrides

_VALID_PROFILES = frozenset({"tight", "relaxed", "debug"})


_MANIFEST_KEYS = frozenset({
    "cpu_seconds",
    "memory_mb",
    "wall_timeout_seconds",
    "max_subprocesses",
    "network",
    "allow_write_dirs",
})


def resolve_sandbox_config(
    tool_name: str,
    *,
    profile: Optional[str] = None,
    overrides: Optional[SandboxConfig] = None,
    manifest_path: Optional[Path] = None,
) -> SandboxConfig:
    """Build a SandboxConfig from the manifest + profile + per-call overrides.

    Args:
        tool_name: Key into ``manifest["tools"]``. An unknown tool gets the
                   manifest ``defaults``.
        profile: ``tight``, ``relaxed`` or ``debug``. Defaults to the
                 SANDBOX_PROFILE setting; an invalid name is ignored.
        overrides: A SandboxConfig whose fields that differ from
                   ``SandboxConfig()`` replace the manifest values. A field
                   set to its default value cannot override the manifest.
        manifest_path: Manifest file; defaults to the one next to this module.

    Returns:
        A new SandboxConfig. Keys absent from the manifest keep the
        SandboxConfig defaults.
    """
    manifest = load_sandbox_manifest(manifest_path)

    composed: Dict[str, Any] = {}
    _merge_layer(composed, manifest.get("defaults"))
    _merge_layer(composed, (manifest.get("tools") or {}).get(tool_name))

    active_profile = _select_profile(profile)
    if active_profile:
        profile_node = (manifest.get("profiles") or {}).get(active_profile) or {}
        _merge_layer(composed, profile_node.get("_global"))
        _merge_layer(composed, (profile_node.get("tools") or {}).get(tool_name))

    # Coerce YAML values to the SandboxConfig field types.
    cfg_kwargs: Dict[str, Any] = {}
    if "cpu_seconds" in composed:
        cfg_kwargs["cpu_seconds"] = int(composed["cpu_seconds"])
    if "memory_mb" in composed:
        cfg_kwargs["memory_mb"] = int(composed["memory_mb"])
    if "wall_timeout_seconds" in composed:
        cfg_kwargs["wall_timeout_seconds"] = float(composed["wall_timeout_seconds"])
    if "max_subprocesses" in composed:
        cfg_kwargs["max_subprocesses"] = int(composed["max_subprocesses"])
    if "network" in composed:
        cfg_kwargs["network"] = str(composed["network"])
    if "allow_write_dirs" in composed:
        dirs = composed["allow_write_dirs"] or []
        cfg_kwargs["allow_write_dirs"] = tuple(str(d) for d in dirs)

    # Only override fields that differ from the SandboxConfig defaults.
    if overrides is not None:
        default = SandboxConfig()
        for field in dataclasses.fields(SandboxConfig):
            current = getattr(overrides, field.name)
            if current != getattr(default, field.name):
                cfg_kwargs[field.name] = current

    return SandboxConfig(**cfg_kwargs)


def load_sandbox_manifest(
    path: Optional[Path] = None,
    *,
    force_reload: bool = False,
) -> Dict[str, Any]:
    """Load + cache the sandbox manifest YAML.

    Args:
        path: Defaults to ``sandbox_manifest.yaml`` next to this module.
        force_reload: Reread the file instead of returning the cached copy.

    Returns:
        A dict with keys ``defaults``, ``tools`` and ``profiles``; a missing
        key is an empty dict.

    Raises:
        FileNotFoundError if an explicit ``path`` is missing. A missing default
        file gives an empty manifest, logged.
    """
    global _MANIFEST_CACHE, _MANIFEST_CACHE_PATH
    resolved_path = Path(path) if path is not None else _DEFAULT_MANIFEST_PATH

    if (
        not force_reload
        and _MANIFEST_CACHE
        and _MANIFEST_CACHE_PATH == resolved_path
    ):
        return _MANIFEST_CACHE

    if not resolved_path.exists():
        if path is not None:
            raise FileNotFoundError(f"sandbox manifest not found: {resolved_path}")
        logger.info(
            "sandbox manifest not found at default path %s; using empty manifest",
            resolved_path,
        )
        _MANIFEST_CACHE = {"defaults": {}, "tools": {}, "profiles": {}}
        _MANIFEST_CACHE_PATH = resolved_path
        return _MANIFEST_CACHE

    try:
        import yaml  # a RoboCommons runtime dependency
    except ImportError as exc:  # pragma: no cover — PyYAML always present
        raise ImportError(
            "PyYAML is required to load sandbox_manifest.yaml; "
            "install PyYAML or pass `overrides=` directly to SandboxConfig."
        ) from exc

    with resolved_path.open("r", encoding="utf-8") as handle:
        raw = yaml.safe_load(handle) or {}

    manifest = {
        "defaults": dict(raw.get("defaults") or {}),
        "tools": dict(raw.get("tools") or {}),
        "profiles": dict(raw.get("profiles") or {}),
    }
    _MANIFEST_CACHE = manifest
    _MANIFEST_CACHE_PATH = resolved_path
    return manifest


def _merge_layer(
    target: Dict[str, Any],
    layer: Optional[Dict[str, Any]],
) -> None:
    """Copy a manifest layer's known keys into ``target``; unknown keys are ignored."""
    if not layer:
        return
    for key, value in layer.items():
        if key in _MANIFEST_KEYS:
            target[key] = value


def _select_profile(profile: Optional[str]) -> Optional[str]:
    """The active profile from the kwarg, else the env var; None (with a warning) if invalid."""
    candidate = profile or genv("SANDBOX_PROFILE")
    if not candidate:
        return None
    if candidate not in _VALID_PROFILES:
        logger.warning(
            "unknown sandbox profile %r (valid: %s); ignoring",
            candidate,
            sorted(_VALID_PROFILES),
        )
        return None
    return candidate
