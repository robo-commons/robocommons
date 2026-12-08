"""Run the six validation phases on authored task code.

:func:`run_validation_pipeline` runs each phase once (one phase 2 or 3
resource-limit failure is retried with doubled limits) and stops at the first
failure; it does not repair code, the author does. Passing runs are cached
and replayed (see "Draft-verdict reuse" below).

Reads ``pipeline._PHASE_CHECKS`` at call time, so either module can be imported
first."""
from __future__ import annotations

from robocommons.core.env import cache_dir, genv

from contextlib import suppress
import time
from typing import Any, Dict, List, Optional, Tuple

from robocommons.core.session.telemetry import emit_raw as _emit
from robocommons.validation.types import (
    ErrorKind,
    PhaseId,
    PhaseResult,
    ValidationOutcome,
    _one_line,
    _short_id,
    _trace_tail,
)
from robocommons.validation.checks_static import (
    _declared_asset_classes,
    normalize_framework_imports,
    schema_shape_error,
)


# ---------------------------------------------------------------------------
# Draft-verdict reuse
#
# validate_task_draft and the final validator run the same phases on the same
# code. A green full run is stored, HMAC-signed, under a hash of code, schema,
# framework, validator source and runtime. If a fresh (2 h) signed record
# matches the key exactly, final validation replays phases 1-5 from it and
# always runs phase 6 live; anything else runs the full pipeline. Reuse needs
# all phases enabled and default settings. Replayed phases carry
# reused_from_draft. DRAFT_VERDICT_REUSE=0 (via genv) disables reuse.
# A caller that passes reuse_failed_since_epoch can also get back a signed
# failure recorded since then, for diagnosis; the outcome stays failed.
# Without it, failures are always re-run.
# ---------------------------------------------------------------------------

# Author/reviewer transport and workflow bookkeeping do not change physics.
# Every other prefixed setting goes into the key, including ones added later.
_INVOCATION_ENV = {
    "ROBOCOMMONS_TRACE_RUN_ID", "ROBOCOMMONS_CONTEXT_ARCHIVE_DIR", "ROBOCOMMONS_DOMAIN",
    "ROBOCOMMONS_AUTHOR_TASK_PLAN", "ROBOCOMMONS_AUTHOR_NATIVE_RESOURCES",
    "ROBOCOMMONS_REQUIRE_COORDINATOR_SKILL", "ROBOCOMMONS_MCP_HEADLESS_AUTHOR",
    "ROBOCOMMONS_WALL_DEADLINE_EPOCH", "ROBOCOMMONS_TASK_WALL_DEADLINE_EPOCH",
    "ROBOCOMMONS_EXPORT_REVIEW_ROOT", "ROBOCOMMONS_REVIEW_DEADLINE_EPOCH",
    "ROBOCOMMONS_REVIEW_SCRATCH",
}


def _draft_verdict_path(key: str):
    d = cache_dir() / "draft_verdicts"
    d.mkdir(parents=True, exist_ok=True)
    return d / f"{key}.json"


def _verdict_hmac_secret() -> bytes:
    """Per-user secret that signs draft-verdict records, created on first use.

    The key is computable from repo code and the store is session-writable, so
    an author session could otherwise forge a green record. The secret lives
    outside the working tree; unsigned or mis-signed records are ignored.
    """
    # An unsandboxed same-user Bash can still read this file — the
    # upgrade path is a sandboxed author session or an orchestrator-only store.
    import os
    from pathlib import Path
    p = Path.home() / ".robocommons" / "draft_verdict_hmac_key"
    with suppress(OSError):
        return p.read_bytes()
    p.parent.mkdir(parents=True, exist_ok=True)
    with suppress(FileExistsError):  # concurrent creator won the race
        fd = os.open(str(p), os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
        with os.fdopen(fd, "wb") as f:
            f.write(os.urandom(32))
    return p.read_bytes()


def _phase5_budget(cpu_seconds: int, wall_seconds: float,
                   p2_elapsed_s: float) -> tuple:
    """Phase 5 ``(cpu_seconds, wall_seconds)`` scaled from phase 2's measured time.

    CPU is 6x phase 2 (phase 5 can run the goal pass twice), at least the base
    and at most 6x the base; wall is at least 2x CPU. A ceiling only kills
    runaway code, so raising it never loosens a gate. ``p2_elapsed_s`` 0
    keeps the base CPU budget."""
    cpu = max(int(cpu_seconds),
              min(int(cpu_seconds) * 6, int(6.0 * float(p2_elapsed_s))))
    wall = max(float(wall_seconds), 2.0 * cpu)
    return cpu, wall


_NATIVE_TREE_DIGEST_CACHE: Dict[Tuple[str, Tuple[str, ...]], Tuple[float, Optional[str]]] = {}


def _native_tree_digest(native_root, namespaces: List[str], *, ttl_s: float = 30.0) -> Optional[str]:
    """Hash declared package source/config under ``native_root`` with a short TTL."""
    import hashlib
    from pathlib import Path
    import subprocess

    resolved_root = Path(native_root).resolve()
    cache_key = (str(resolved_root), tuple(namespaces))
    now = time.monotonic()
    cached = _NATIVE_TREE_DIGEST_CACHE.get(cache_key)
    if cached is not None and (now - cached[0]) <= ttl_s:
        return cached[1]
    native_paths = [f":(glob){name}/**/*{suffix}" for name in namespaces
                    for suffix in (".py", ".json", ".yaml", ".yml", ".toml")]
    native_paths += [f"{name}.py" for name in namespaces]
    native_paths += [f":(glob,exclude)**/{directory}/**"
                     for directory in ("assets", "xmls", "artifacts", "results", "datasets")]
    native_files = subprocess.run(
        ["git", "ls-files", "-z", "--cached", "--others", "--exclude-standard",
         "--", *native_paths], cwd=resolved_root, capture_output=True,
        text=True, timeout=5, check=True,
    ).stdout.split("\0")
    native_files = sorted(set(filter(None, native_files)))
    if not native_files:
        _NATIVE_TREE_DIGEST_CACHE[cache_key] = (now, None)
        return None
    native_source = hashlib.sha256()
    for rel in native_files:
        native_source.update(rel.encode() + b"\0")
        native_source.update(hashlib.sha256((resolved_root / rel).read_bytes()).digest())
    digest = native_source.hexdigest()
    _NATIVE_TREE_DIGEST_CACHE[cache_key] = (now, digest)
    return digest


def _draft_verdict_key(code: str, schema: Dict[str, Any]) -> Optional[str]:
    import hashlib
    import json
    try:
        from robocommons.core.framework import framework_name
        fw = framework_name()
    except Exception:
        fw = "?"
    # Same resolver as candidate_execution: an interpreter/import-root change
    # must not reuse evidence from another native runtime.
    from robocommons.core.sandbox import framework_runtime_environment
    try:
        python, env = framework_runtime_environment()
    except Exception:
        return None  # Unknown runtime: execute; a cache lookup must not mask its real error.
    runtime = {"python": python, "pythonpath": env.get("PYTHONPATH", ""),
               "framework": genv('FRAMEWORK', fw, environ=env)}
    import os
    validation_settings = {key: value for key, value in {**os.environ, **env}.items()
                           if key.startswith(("ROBOCOMMONS_", "ROBOEVAL_"))
                           and key not in _INVOCATION_ENV}
    # The author receives explicit gate values; the outer caller may use defaults.
    from robocommons.core.env import validation_gate_enabled
    for gate, default in (("mechanical", True), ("semantic", False)):
        validation_settings[f"ROBOCOMMONS_{gate.upper()}_GATE"] = validation_gate_enabled(gate, default)

    # Bind the key to the validator's git sha, so a verdict from an older
    # validator never replays past a newer gate.
    try:
        from robocommons.core.compiler.scene_compiler import harness_git_sha
        vsha = harness_git_sha()
    except Exception:
        vsha = "?"
    # Also hash the working tree, so an uncommitted validator change is exercised.
    try:
        import subprocess
        from pathlib import Path
        root = Path(__file__).resolve().parents[2]
        # Run reports/bundles are outputs, not validator source or configuration.
        source_paths = [".", ":(exclude)artifacts", ":(exclude)results"]
        diff = subprocess.run(
            ["git", "diff", "--binary", "--no-ext-diff", "HEAD", "--", *source_paths],
            cwd=root, capture_output=True, timeout=5, check=True,
        ).stdout
        others = subprocess.run(
            ["git", "ls-files", "--others", "--exclude-standard", "--", *source_paths],
            cwd=root, capture_output=True, text=True, timeout=5, check=True,
        ).stdout.splitlines()
        dirty = hashlib.sha256(diff)
        for rel in sorted(others):
            path = root / rel
            if path.suffix in {".py", ".json", ".yaml", ".yml", ".toml"}:
                dirty.update(rel.encode())
                dirty.update(path.read_bytes())
        worktree = dirty.hexdigest()[:16]
        # A stable import path does not identify a locally edited framework.
        # Hash its declared package source/config, not assets or run reports.
        from robocommons.core.framework import active_framework
        descriptor = active_framework()
        native_root = descriptor.sandbox_pythonpath()
        namespaces = [name.replace(".", "/") for name in descriptor.project_namespaces()
                      if name != "robocommons"]
        if native_root is None or not namespaces:
            return None
        native_digest = _native_tree_digest(native_root, namespaces)
        if not native_digest:
            return None
        runtime["native_source"] = native_digest
    except Exception:
        return None  # Unverified source identity cannot support cached evidence.
    blob = json.dumps(
        {"code": code, "schema": schema, "framework": fw,
         "validator": vsha, "worktree": worktree, "runtime": runtime,
         "validation_settings": validation_settings},
        sort_keys=True, default=str,
    )
    return hashlib.sha256(blob.encode("utf-8")).hexdigest()[:32]


def _store_draft_verdict(key: str, outcome: "ValidationOutcome") -> None:
    import hashlib
    import hmac
    import json
    if not key:
        return
    with suppress(Exception):  # a failed write only loses the cache entry
        rec = {
            "key": key,
            "ts": time.time(),
            "ok": bool(outcome.ok),
            "total_elapsed_s": outcome.total_elapsed_s,
            "phases": [
                {
                    "phase": r.phase.value,
                    "ok": bool(r.ok),
                    "error_kind": getattr(r.error_kind, "value", str(r.error_kind)),
                    "error": r.error,
                    "trace": r.trace,
                    "elapsed_s": float(r.elapsed_s),
                    "attempts": int(r.attempts),
                    "raw_probe": r.raw_probe,
                }
                for r in outcome.phases
            ],
        }
        blob = json.dumps(rec, sort_keys=True, default=str)
        rec["sig"] = hmac.new(
            _verdict_hmac_secret(), blob.encode("utf-8"), hashlib.sha256,
        ).hexdigest()
        _draft_verdict_path(key).write_text(json.dumps(rec, default=str))


def _completed_failure_evidence(phases) -> bool:
    """True if ``phases`` ends in a failure that measured something, so it can be replayed.

    Every earlier phase passed and the last one failed on a measurement, not a
    timeout, environment or sandbox error. A probe that itself failed counts
    only for a phase 5 goal-staging exception with a full traceback.
    """
    import math

    if not phases or phases[-1].ok is not False or not all(p.ok for p in phases[:-1]):
        return False
    last = phases[-1]
    probe = last.raw_probe
    if (last.error_kind in {
        ErrorKind.ENVIRONMENT_ERROR, ErrorKind.PHASE_TIMEOUT,
        ErrorKind.FIX_TIMEOUT, ErrorKind.FIX_TRANSPORT, ErrorKind.UNKNOWN,
    } or not isinstance(probe, dict) or not probe
            or ("ok" in probe and type(probe["ok"]) is not bool)):
        return False
    transport = " ".join(str(probe.get(key) or "").lower()
                         for key in ("error_kind", "skind", "sandbox_kind"))
    if any(kind in transport for kind in (
            "timeout", "cpu_limit", "oom", "environment", "exec_error", "parse_error")):
        return False
    if probe.get("ok") is not False:
        return True
    # The native goal wrapper turns an operation exception into this payload:
    # it proves staging failed, not that a goal was checked.
    error, trace = probe.get("error"), probe.get("trace")
    elapsed = probe.get("_elapsed_s")
    return bool(last.phase == PhaseId.P5_SUCCESS_CHECK
        and last.error_kind == ErrorKind.PLACEMENT_ERROR
        and probe.get("phase") == "set_goal"
        and isinstance(error, str) and error.strip()
        and error.split("(", 1)[0].rsplit(".", 1)[-1] not in {
            "ImportError", "ModuleNotFoundError", "PermissionError", "FileNotFoundError",
            "OSError", "EnvironmentError", "MemoryError", "TimeoutError", "ConnectionError"}
        and isinstance(trace, str) and trace.startswith("Traceback (most recent call last):")
        and isinstance(probe.get("_probe_id"), str) and probe["_probe_id"].strip()
        and type(elapsed) in (int, float) and math.isfinite(elapsed) and elapsed >= 0)


def _load_draft_verdict(key: str, *, max_age_s: float = 7200.0,
                       reuse_failed_since_epoch: Optional[float] = None):
    import hashlib
    import hmac
    import json
    import math
    from pydantic import TypeAdapter
    if not key:
        return None
    try:
        p = _draft_verdict_path(key)
        if not p.exists():
            return None
        rec = json.loads(p.read_text())
        sig = rec.pop("sig", None)
        blob = json.dumps(rec, sort_keys=True, default=str)
        want = hmac.new(
            _verdict_hmac_secret(), blob.encode("utf-8"), hashlib.sha256,
        ).hexdigest()
        if not (isinstance(sig, str) and hmac.compare_digest(want, sig)):
            return None  # unsigned/minted/edited record — the dir is session-writable
        if rec.get("key") != key:
            return None  # tampered/misplaced record — filename alone is not trusted
        stamp = float(rec["ts"])
        if not math.isfinite(stamp) or not 0 <= time.time() - stamp <= max_age_s:
            return None
        phases = TypeAdapter(List[PhaseResult]).validate_json(
            json.dumps(rec["phases"]), strict=True)
        if (not phases or [p.phase for p in phases] != list(PhaseId)[:len(phases)]
                or any(not math.isfinite(p.elapsed_s) or p.elapsed_s < 0
                       or p.attempts < 1 for p in phases)):
            return None
        if rec.get("ok") is True:
            if len(phases) != len(tuple(PhaseId)) or not all(p.ok for p in phases):
                return None
        elif (rec.get("ok") is not False or reuse_failed_since_epoch is None
                or not math.isfinite(reuse_failed_since_epoch)
                or stamp < reuse_failed_since_epoch
                or not _completed_failure_evidence(phases)):
            return None
        return rec
    except Exception:
        return None


# ---------------------------------------------------------------------------
# The pipeline orchestrator
# ---------------------------------------------------------------------------


async def run_validation_pipeline(
    code: str,
    schema: Dict[str, Any],
    *,
    task_name: str,
    enable_phases: Tuple[PhaseId, ...] = tuple(PhaseId),
    require_success_at_goal: bool = True,
    cpu_seconds: int = 30,
    wall_timeout_seconds: float = 60.0,
    episode_max_steps: int = 50,
    phase_timeout_seconds: Optional[float] = 600.0,
    deadline_monotonic: Optional[float] = None,
    reuse_failed_since_epoch: Optional[float] = None,
) -> ValidationOutcome:
    """Run each validation phase once and return a ValidationOutcome.

    A failed phase returns immediately with its measurements; the author
    repairs and resubmits.

    Args:
        code: Task class source.
        schema: TaskProposalOutput dict from authoring.
        task_name: Class name within ``code``.
        enable_phases: Phases to run (default: all six).
        require_success_at_goal: Phase 5 strictness.
        cpu_seconds, wall_timeout_seconds: Per-probe sandbox limits.
        episode_max_steps: Phase 6 episode budget.
        phase_timeout_seconds: Wall budget per phase (the probe plus at most
            one doubled-ceiling retry); None disables. Exhaustion yields
            PHASE_TIMEOUT.
        deadline_monotonic: The task's absolute time.monotonic() deadline;
            expiry stops with PHASE_TIMEOUT and the evidence so far.
        reuse_failed_since_epoch: Reuse a signed failure recorded since this
            epoch, for diagnosis (the outcome stays failed). None re-runs
            failures.
    """
    cid = _short_id()
    t0 = time.monotonic()
    if _bad_schema := schema_shape_error(schema):
        from robocommons.validation.verdict import classify_outcome
        phase = PhaseResult(
            phase=PhaseId.P1_COMPILE,
            ok=False,
            error_kind=ErrorKind.API_SIGNATURE,
            error=_bad_schema,
            elapsed_s=time.monotonic() - t0,
        )
        outcome = ValidationOutcome(
            ok=False,
            phases=[phase],
            final_code=code,
            final_schema=dict(schema) if isinstance(schema, dict) else {},
            total_elapsed_s=phase.elapsed_s,
            failed_at=PhaseId.P1_COMPILE,
            correlation_id=cid,
        )
        outcome.verdict = classify_outcome(outcome).value
        _emit(f"[validation_pipeline] schema_rejected error={_bad_schema}")
        return outcome
    cur_code = normalize_framework_imports(code)
    cur_schema = dict(schema)
    phase_history: List[PhaseResult] = []
    total_fix_attempts = 0

    # Scale per-probe budgets with the plan's declared asset count. A ceiling
    # only kills runaway code, so raising it never loosens a gate.
    _n_assets = len(_declared_asset_classes(cur_schema))
    # ceil(n/3), clamped to [1, 4]: binding cost is superlinear in props.
    _scale = min(4, max(1, -(-_n_assets // 3)))
    if _scale > 1:
        cpu_seconds = int(cpu_seconds * _scale)
        wall_timeout_seconds = float(wall_timeout_seconds) * _scale
        _emit(
            f"[validation_pipeline] budget_scaled id={cid} n_assets={_n_assets} "
            f"scale={_scale} cpu_s={cpu_seconds} wall_s={wall_timeout_seconds:g}"
        )

    _emit(
        f"[validation_pipeline] start id={cid} task={task_name} "
        f"phases={len(enable_phases)}"
    )

    # Phase 2's passing probe, reused by phase 3 only for the same code and
    # schema object.
    _p2_probe: Optional[Dict[str, Any]] = None
    _p2_code: Optional[str] = None
    _p2_schema: Optional[Dict[str, Any]] = None

    # Draft-verdict reuse; see the block near the top of this module.
    from robocommons.core.env import genv as _genv_dv
    _dv_key: Optional[str] = None
    if (tuple(enable_phases) == tuple(PhaseId) and require_success_at_goal is True
            and episode_max_steps == 50
            and _genv_dv("DRAFT_VERDICT_REUSE", "1") != "0"):
        _dv_key = _draft_verdict_key(cur_code, cur_schema)
        _rec = _load_draft_verdict(_dv_key, reuse_failed_since_epoch=reuse_failed_since_epoch)
        if _rec is not None:
            if _rec["ok"] is False:
                # Prior diagnostic evidence, not a current run or an acceptance:
                # keep its errors and original timing; current execution is zero.
                phase_history = [PhaseResult(
                    phase=PhaseId(row["phase"]), ok=row["ok"],
                    error_kind=ErrorKind(row["error_kind"]),
                    error=row.get("error"), trace=row.get("trace"), elapsed_s=0.,
                    attempts=row["attempts"], raw_probe={**(row.get("raw_probe") or {}),
                        "failure_evidence_reused": True,
                        "original_elapsed_s": row["elapsed_s"],
                        "measured_at_epoch": _rec["ts"], "current_execution_s": 0.},
                ) for row in _rec["phases"]]
                outcome = ValidationOutcome(
                    ok=False, phases=phase_history, final_code=cur_code,
                    final_schema=cur_schema, total_elapsed_s=time.monotonic() - t0,
                    failed_at=phase_history[-1].phase, correlation_id=cid)
                from robocommons.validation.verdict import classify_outcome
                outcome.verdict = classify_outcome(outcome).value
                _emit(f"[validation_pipeline] failure_evidence_reused id={cid} "
                      f"key={_dv_key} measured_at={_rec['ts']} current_execution_s=0 "
                      f"outcome_ok=False failed_at={outcome.failed_at.value}")
                return outcome
            _by_phase = {p["phase"]: p for p in _rec.get("phases", [])}
            _replayable = [p for p in enable_phases
                           if p != PhaseId.P6_RANDOMIZATION]
            if all(_by_phase.get(p.value, {}).get("ok") for p in _replayable):
                for p in _replayable:
                    _pr = _by_phase[p.value]
                    _probe = dict(_pr.get("raw_probe") or {})
                    _probe["reused_from_draft"] = True
                    phase_history.append(PhaseResult(
                        phase=p, ok=True, error_kind=ErrorKind.UNKNOWN,
                        elapsed_s=0.0,
                        attempts=int(_pr.get("attempts") or 1),
                        raw_probe=_probe,
                    ))
                _age = time.time() - float(_rec.get("ts", 0))
                _emit(
                    f"[validation_pipeline] draft_verdict_reused id={cid} "
                    f"key={_dv_key} age_s={_age:.0f} phases=1-5 replayed, "
                    f"re-running phase6 only"
                )
                enable_phases = (PhaseId.P6_RANDOMIZATION,)

    # One doubled-ceiling retry per run for a boot-phase cpu_limit (scene
    # weight the asset-count scaling cannot see).
    _resource_retry_done = False
    for phase in enable_phases:
        attempt = 0
        last_result: Optional[PhaseResult] = None
        # Per-phase wall-clock budget.
        phase_start_t = time.monotonic()
        while True:
            # The task deadline outranks per-phase budgets; stop with the
            # evidence so far.
            if (deadline_monotonic is not None
                    and time.monotonic() > deadline_monotonic):
                _emit(
                    f"[validation_pipeline] task_deadline_exceeded "
                    f"phase={phase.value} attempt={attempt}"
                )
                # Keep a failing result's evidence; synthesize a bare
                # PHASE_TIMEOUT only when no probe ran.
                if last_result is not None and not last_result.ok:
                    last_result.error = (
                        f"{last_result.error or ''} | task wall deadline "
                        f"exceeded during validation — stopping with this "
                        f"evidence")
                else:
                    last_result = PhaseResult(
                        phase=phase, ok=False,
                        error_kind=ErrorKind.PHASE_TIMEOUT,
                        error=(
                            f"task wall deadline exceeded during "
                            f"{phase.value} after {attempt} attempt(s) — "
                            f"no probe evidence was collected"
                        ),
                        elapsed_s=time.monotonic() - phase_start_t,
                        attempts=attempt,
                    )
                break
            # Check the phase budget before another attempt; it backstops the
            # doubled-ceiling retry.
            if (phase_timeout_seconds is not None
                    and (time.monotonic() - phase_start_t) > phase_timeout_seconds):
                _emit(
                    f"[validation_pipeline] phase_timeout phase={phase.value} "
                    f"budget_s={phase_timeout_seconds} attempt={attempt}"
                )
                last_result = PhaseResult(
                    phase=phase, ok=False,
                    error_kind=ErrorKind.PHASE_TIMEOUT,
                    error=(
                        f"phase exceeded {phase_timeout_seconds}s budget "
                        f"after {attempt} attempt(s)"
                    ),
                    elapsed_s=time.monotonic() - phase_start_t,
                    attempts=attempt,
                )
                break
            attempt += 1
            from robocommons.validation.pipeline import _PHASE_CHECKS
            check_fn = _PHASE_CHECKS[phase]
            # Pass the task deadline through phase 5's scaled budget and phase 6's probes.
            probe_deadline = ({"deadline_monotonic": deadline_monotonic}
                              if deadline_monotonic is not None else {})
            check_t0 = time.monotonic()
            # Per-phase argument routing.
            if phase == PhaseId.P1_COMPILE:
                # cur_schema lets the workspace pre-gate resolve bounds.
                result = check_fn(cur_code, task_name, cur_schema)
            elif phase == PhaseId.P2_INSTANTIATE:
                # Same clamped workspace as phase 3, so phase 3 can reuse the probe.
                result = check_fn(
                    cur_code, task_name, cpu_seconds, wall_timeout_seconds, cur_schema,
                    **probe_deadline,
                )
            elif phase == PhaseId.P3_RUNTIME_RESET:
                # cur_schema installs the workspace phase 4 audits against.
                # Reuse phase 2's probe only on the first attempt with the same
                # code and schema object.
                _reuse = (
                    _p2_probe
                    if (attempt == 1 and _p2_code == cur_code
                        and _p2_schema is cur_schema)
                    else None
                )
                result = check_fn(
                    cur_code, task_name, cpu_seconds, wall_timeout_seconds, cur_schema,
                    prior_probe=_reuse, **probe_deadline,
                )
            elif phase == PhaseId.P4_CONSTRAINTS:
                # Phase 3's probe gives phase 4 the settled positions to audit.
                p3_probe: Optional[Dict[str, Any]] = None
                for prior in reversed(phase_history):
                    if prior.phase == PhaseId.P3_RUNTIME_RESET and prior.ok:
                        p3_probe = prior.raw_probe
                        break
                import inspect as _insp_p4
                _p4_kw = {}
                with suppress(Exception):
                    if "require_success_at_goal" in _insp_p4.signature(check_fn).parameters:
                        _p4_kw["require_success_at_goal"] = bool(
                            require_success_at_goal
                            and (PhaseId.P5_SUCCESS_CHECK in enable_phases
                                 or PhaseId.P6_RANDOMIZATION in enable_phases)
                        )
                result = check_fn(cur_code, task_name, cur_schema, p3_probe, **_p4_kw)
            elif phase == PhaseId.P5_SUCCESS_CHECK:
                # cur_schema lets run_g3_phase5_gate fail hard when the plan
                # requires a goal state. Budget from phase 2's measured time:
                # phase 5 does a superset of its work.
                _p2_elapsed = next(
                    (p.elapsed_s for p in reversed(phase_history)
                     if p.phase == PhaseId.P2_INSTANTIATE and p.ok), 0.0)
                cpu, wall = _phase5_budget(
                    cpu_seconds, wall_timeout_seconds, _p2_elapsed)
                if cpu > cpu_seconds:
                    _emit(
                        f"[validation_pipeline] phase5_budget_scaled id={cid} "
                        f"p2_elapsed={_p2_elapsed:.1f}s cpu_s={cpu} "
                        f"wall_s={wall:g}")
                result = check_fn(
                    cur_code, task_name, cpu, wall,
                    require_success_at_goal, cur_schema, **probe_deadline,
                )
            elif phase == PhaseId.P6_RANDOMIZATION:
                result = check_fn(
                    cur_code, task_name, cpu_seconds, wall_timeout_seconds,
                    episode_max_steps, cur_schema, **probe_deadline,
                )
            else:
                raise RuntimeError(f"no check fn for {phase}")
            if not result.elapsed_s:  # some early returns leave it at 0
                result.elapsed_s = time.monotonic() - check_t0
            result.attempts = attempt
            last_result = result
            # Remember phase 2's passing probe with the code and schema it ran.
            if (phase == PhaseId.P2_INSTANTIATE and result.ok
                    and isinstance(result.raw_probe, dict)):
                _p2_probe = result.raw_probe
                _p2_code = cur_code
                _p2_schema = cur_schema
            _phase_line = (
                f"[validation_pipeline] phase={phase.value} attempt={attempt} "
                f"ok={result.ok} elapsed_s={result.elapsed_s:.3f}"
            )
            if not result.ok:
                _phase_line += f" error_kind={result.error_kind.value}"
                _err = _one_line(result.error)
                if _err:
                    _phase_line += f" error={_err}"
                _tail = _one_line(_trace_tail(result.trace))
                if _tail:
                    _phase_line += f" trace_tail={_tail}"
            _emit(_phase_line)
            # Per-phase VerdictEvent, before the outcome classifier runs.
            with suppress(Exception):
                from robocommons.core.session.event_loop import VerdictEvent, emit_event_sync
                emit_event_sync(VerdictEvent(
                    phase=phase.value,
                    verdict=("pass" if result.ok else
                             "infra_blocked"
                             if getattr(getattr(result, "error_kind", None),
                                        "value", "") == "environment_error"
                             else "fail_recoverable"),
                    elapsed_s=float(result.elapsed_s),
                ))
            if result.ok:
                break
            # An environment error (missing sandbox dependency) is not a code defect.
            if result.error_kind == ErrorKind.ENVIRONMENT_ERROR:
                _emit(
                    f"[validation_pipeline] phase={phase.value} "
                    f"environment_error — fix loop skipped (not a code defect)"
                )
                break
            # Nor is a cpu/wall/oom kill; the budget belongs to the caller.
            if result.error_kind == ErrorKind.PHASE_TIMEOUT:
                # One doubled-ceiling retry for phase 2/3: the failed boot
                # warmed the scene cache, and a runaway scene still dies at 2x.
                if (phase in (PhaseId.P2_INSTANTIATE,
                              PhaseId.P3_RUNTIME_RESET)
                        and not _resource_retry_done):
                    _resource_retry_done = True
                    cpu_seconds = int(cpu_seconds) * 2
                    wall_timeout_seconds = float(wall_timeout_seconds) * 2
                    _emit(
                        f"[validation_pipeline] phase={phase.value} "
                        f"resource_limit — ONE doubled-ceiling retry "
                        f"(cpu_s={cpu_seconds}, warm scene cache)"
                    )
                    continue
                _emit(
                    f"[validation_pipeline] phase={phase.value} "
                    f"resource_limit — returning incomplete validation"
                )
                break
            # Only an explicit declared-domain restriction is terminal.
            # Missing measurements and finite failed placements are recoverable.
            if "MeasuredInfeasibilityError" in (
                    f"{result.error or ''}\n{result.trace or ''}"):
                _emit(
                    f"[validation_pipeline] phase={phase.value} "
                    f"measured_infeasible — declared restriction (the measured "
                    f"layer declined the intent: "
                    f"{(result.error or '')[:300]})"
                )
                result.error = f"measured_infeasible: {result.error or ''}"
                break
            # A failed placement says this candidate failed, not that no
            # layout can work; the author repairs it.
            break

        assert last_result is not None
        phase_history.append(last_result)
        if not last_result.ok:
            elapsed = time.monotonic() - t0
            from robocommons.validation.verdict import classify_outcome
            outcome = ValidationOutcome(
                ok=False, phases=phase_history,
                final_code=cur_code, final_schema=cur_schema,
                total_elapsed_s=elapsed,
                fix_attempts_used=total_fix_attempts,
                failed_at=phase,
                correlation_id=cid,
            )
            outcome.verdict = classify_outcome(outcome).value
            _emit(
                f"[validation_pipeline] outcome ok=False verdict={outcome.verdict} "
                f"phases_completed={len(phase_history)} "
                f"elapsed_s={elapsed:.3f}"
            )
            if (_dv_key is not None and _completed_failure_evidence(phase_history)
                    and not any((p.raw_probe or {}).get("reused_from_draft") for p in phase_history)
                    and _dv_key == _draft_verdict_key(cur_code, cur_schema)):
                _store_draft_verdict(_dv_key, outcome)
            return outcome

    elapsed = time.monotonic() - t0
    from robocommons.validation.verdict import classify_outcome
    outcome = ValidationOutcome(
        ok=True, phases=phase_history,
        final_code=cur_code, final_schema=cur_schema,
        total_elapsed_s=elapsed,
        fix_attempts_used=total_fix_attempts,
        correlation_id=cid,
    )
    outcome.verdict = classify_outcome(outcome).value
    _emit(
        f"[validation_pipeline] outcome ok=True verdict={outcome.verdict} "
        f"phases_completed={len(phase_history)}/{len(phase_history)} "
        f"elapsed_s={elapsed:.3f} fix_attempts={total_fix_attempts}"
    )
    # Store a green full run for later identical runs. Recompute the key so a
    # source or runtime change mid-validation is not stamped with the new
    # identity. Never re-store a replayed run: that would extend the TTL
    # forever without re-earning phases 1-5.
    _replayed = any(
        (getattr(p, "raw_probe", None) or {}).get("reused_from_draft")
        for p in phase_history
    )
    if (_dv_key is not None and not _replayed
            and len(phase_history) == len(tuple(PhaseId))
            and _dv_key == _draft_verdict_key(cur_code, cur_schema)):
        _store_draft_verdict(_dv_key, outcome)
    return outcome
