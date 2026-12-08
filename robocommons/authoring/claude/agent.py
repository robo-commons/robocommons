"""Task authoring through a native ``claude -p`` session.

:class:`ClaudeCLIAuthoringAgent` turns an AuthoringRequest into an
AuthoringResult. It mounts the packaged skills and role agents, starts the
``claude`` CLI with scoped tools, one hook (``skill_stage_hook``), an OS
sandbox and the framework's MCP server, then reads the stream-json output for
the exact code/schema checkpoint the model hands back. A repair round resumes
the same CLI session; a stale session id falls back once to a cold start.
Deterministic MCP validation owns acceptance; nothing here accepts a task.

Authentication comes from the CLI login or ``CLAUDE_CODE_OAUTH_TOKEN``.
API-key variables are removed from the child environment to prevent
accidental auth/billing switches; the parent environment is unchanged. The
cost the CLI reports is telemetry, not a claim about the user's subscription
bill. ``[authoring][claude_cli]`` stderr markers record start, subprocess,
completion and auth sanitization. docs/task_generation.md covers the workflow
and its limits.

Sections, in order:

- Settings and logging: environment variable names, the default model,
  effort and wall timeout, and the telemetry helper.
- The authoring agent: :class:`ClaudeCLIAuthoringAgent`, which checks auth,
  builds the command, runs one session, salvages a timed-out one, and
  compacts a session between tasks.
- Reading the CLI output and classifying failures: the final result, tool
  calls paired with their results, the session id and cost, stale resume
  ids, and usage limits.
- Recovering the returned candidate: resolving the submitted ``packet_path``
  or code and schema, checking it against the last ``validate_task_draft``,
  recording the handoff, and salvaging a draft after a timeout.
- What the session is given: the repo root, skill and agent mounts, the hook
  and sandbox settings, allowed tools, and the research agents with their
  own MCP server.
- Prompts and the result schema: the system and user prompts, the required
  asset lines, and the ``--json-schema`` the final answer must match.
- Subprocess environment and the MCP server: the child environment, the task
  plan passed to it, the MCP config, the server preflight, and the local
  credential check.
"""
from __future__ import annotations

from robocommons.core.env import clear_runtime_env, set_runtime_env

from robocommons.core.env import genv

import asyncio
import ast
from contextlib import suppress
import json
import logging
import os
import re
import shutil
import sys
import tempfile
import time
from pathlib import Path
from typing import Optional

from robocommons.core.intake.authoring import AuthoringRequest, AuthoringResult
from robocommons.utils.process import kill_process_tree
from robocommons.frameworks.onboarding import native_resources


# ── Settings and logging ─────────────────────────────────────────────────────


logger = logging.getLogger(__name__)


REPO_ROOT_ENV = "ROBOCOMMONS_REPO_ROOT"
MCP_SCRIPT_REL = Path("scripts/start_mcp.sh")
OAUTH_TOKEN_ENV = "CLAUDE_CODE_OAUTH_TOKEN"
API_KEY_ENV = "ANTHROPIC_API_KEY"

from robocommons.core.env import (  # noqa: E402 — module-const helper
    TASK_PLAN_ENV, genv as _genv,
)

# Pin the requested live model; both settings remain operator-configurable.
DEFAULT_MODEL = _genv("AUTHORING_MODEL", "claude-opus-5-5")
DEFAULT_EFFORT = _genv("AUTHORING_EFFORT", "high")

# Author wall timeout in seconds; heavier tasks can legitimately exceed 5 min.
_CODEGEN_TIMEOUT_S = float(_genv("CODEGEN_TIMEOUT_S", "500"))


def _emit(payload: dict) -> None:
    from robocommons.core.session.telemetry import emit as _telemetry_emit
    _telemetry_emit("authoring][claude_cli", payload)


# ── The authoring agent ──────────────────────────────────────────────────────


class ClaudeCLIAuthoringAgent:
    """AuthoringAgent that runs ``claude -p`` on the user's Claude subscription.

    Constructor kwargs:
        repo_root: repo root (auto-detected when omitted).
        model: Claude model id (default ``claude-opus-5-5``; env AUTHORING_MODEL).
        effort: reasoning effort (default ``high``; env AUTHORING_EFFORT).
        mcp_command: MCP launcher (default ``<repo_root>/scripts/start_mcp.sh``).
        claude_binary: path to the ``claude`` CLI (default: shutil.which).
        oauth_token: OAuth token (default: env ``CLAUDE_CODE_OAUTH_TOKEN``).
        allowed_tools: comma-separated pre-approval list. None resolves it at
            dispatch from the active framework.
        subprocess_timeout_s: wall timeout in seconds for one author call,
            including its tools and subagents (default 500; env CODEGEN_TIMEOUT_S).

    Setup (one-time):
        $ claude setup-token        # browser OAuth, prints token
        $ export CLAUDE_CODE_OAUTH_TOKEN=eyJ...
        $ unset ANTHROPIC_API_KEY   # otherwise the CLI bills the API key
        $ python -m robocommons.cli.author --provider claude_cli ...
    """

    provider_name = "claude_cli"

    def __init__(
        self,
        *,
        repo_root: Optional[Path] = None,
        model: str = DEFAULT_MODEL,
        effort: str = DEFAULT_EFFORT,
        mcp_command: Optional[str] = None,
        claude_binary: Optional[str] = None,
        oauth_token: Optional[str] = None,
        allowed_tools: Optional[str] = None,
        subprocess_timeout_s: float = _CODEGEN_TIMEOUT_S,
    ) -> None:
        self.repo_root = (repo_root or _resolve_repo_root()).resolve()
        _ensure_skill_mounts(self.repo_root)
        self.model = model
        self.effort = effort
        self.mcp_command = mcp_command or str(self.repo_root / MCP_SCRIPT_REL)
        self.claude_binary = claude_binary or shutil.which("claude") or "claude"
        self.oauth_token = oauth_token or os.environ.get(OAUTH_TOKEN_ENV)
        # None → lazy: resolved per dispatch so late framework activation
        # (manifest-driven set_framework_by_name) is honored.
        self.allowed_tools = allowed_tools
        self.subprocess_timeout_s = subprocess_timeout_s

    def _check_preconditions(self) -> Optional[str]:
        """An error message if the agent cannot run, else None.

        Auth is satisfied by ``oauth_token`` (kwarg or env) or local
        subscription credentials.
        """
        if not self.oauth_token and not _detect_keychain_credentials():
            return (
                f"No Claude Code subscription auth detected. Either:\n"
                f"  (a) Run `claude` and `/login` to establish subscription "
                f"OAuth credentials (stored in macOS Keychain or "
                f"~/.claude/.credentials.json), OR\n"
                f"  (b) Run `claude setup-token` and `export "
                f"{OAUTH_TOKEN_ENV}=<token>` for headless CI.\n"
                f"Also: `unset ANTHROPIC_API_KEY` to avoid the auth-"
                f"precedence trap (Issue #37686)."
            )
        if not Path(self.claude_binary).exists() and shutil.which(self.claude_binary) is None:
            return (
                f"claude CLI binary not found at {self.claude_binary!r}. "
                "Install Claude Code: https://code.claude.com/docs/en/setup"
            )
        if not Path(self.mcp_command).exists():
            return (
                f"MCP launcher script not found at {self.mcp_command!r}. "
                f"Check {REPO_ROOT_ENV} env or pass mcp_command= explicitly."
            )
        return None

    def _build_command(
        self,
        user_prompt: str,
        sysprompt_file: str,
        mcp_config_json: str,
        request: AuthoringRequest,
    ) -> list[str]:
        """Assemble the ``claude -p`` argv."""
        allowed = self.allowed_tools or _default_allowed_tools()
        builtins = ",".join(
            name for name in allowed.split(",")
            if name and not name.startswith("mcp__")
        )
        output_schema = _TASK_JSON_SCHEMA
        if ((request.extra or {}).get("task_plan", {}).get("metadata") or {}).get("authoring_mode") == "session":
            schema = json.loads(output_schema)
            schema["properties"] = {key: value for key, value in schema["properties"].items()
                                    if key in {"task_name", "code_path", "packet_path", "decline"}}
            schema["additionalProperties"] = False
            output_schema = json.dumps(schema)
        # The prompt goes via stdin: macOS ARG_MAX (1 MB, shared with environ)
        # is too small for prompts that carry the parent task's code.
        argv = [
            self.claude_binary,
            "-p",
            # stream-json survives a kill line by line, unlike buffered json.
            # The CLI requires --verbose for stream-json in print mode.
            "--output-format", "stream-json",
            "--verbose",
            "--json-schema", output_schema,
            "--append-system-prompt-file", sysprompt_file,
            "--mcp-config", mcp_config_json,
            "--strict-mcp-config",
            "--allowedTools", allowed,
            # --allowedTools grants permission; --tools limits which built-ins exist.
            "--tools", builtins,
            # Framework onboarding writes a descriptor, which this sandbox forbids.
            "--disallowedTools", "Agent(adversarial-task-verifier),"
            "Skill(framework-onboarding),Skill(framework-onboarding *)",
            *_author_hook_args(self.repo_root),  # project-only hooks + sandbox
            "--model", self.model,
        ]
        if self.effort:
            argv.extend(["--effort", self.effort])
        from robocommons.core.env import role_agents_enabled
        if role_agents_enabled() and "Agent" in builtins.split(","):
            agents = _scoped_research_agents(self.repo_root, mcp_config_json)
            if agents:
                argv.extend(["--agents", json.dumps(agents)])
        if request.max_turns:
            argv.extend(["--max-turns", str(request.max_turns)])

        resume_id = _resolve_resume_id(request)
        if resume_id:
            argv.extend(["--resume", resume_id])
        return argv

    async def compact_session(self, session_id: str) -> dict:
        """Run /compact on the session at a task boundary; return a receipt dict.

        Runs with no tools or MCP, outside any task's wall. Raises RuntimeError
        unless the CLI confirms the compaction; the session is kept unchanged.
        """
        import uuid
        from robocommons.authoring.claude.session_context import begin_next_task, session_root

        uuid.UUID(session_id)
        hooks = list(_author_hook_args(self.repo_root))
        settings = json.loads(hooks[3])
        settings["hooks"] = {name: value for name, value in settings["hooks"].items()
                             if name in {"PreCompact", "PostCompact"}}
        hooks[3] = json.dumps(settings)
        root = session_root({"session_id": session_id})
        argv = [self.claude_binary, "-p", "--resume", session_id,
                "--output-format", "stream-json", "--verbose",
                "--tools", "", "--strict-mcp-config", "--mcp-config", '{"mcpServers":{}}',
                *hooks, "--model", self.model]
        if self.effort:
            argv.extend(["--effort", self.effort])
        prompt = ("/compact A task boundary follows. Preserve concise reusable framework discoveries "
                  "with source paths, task outcome and unresolved caveats. Previous task requirements "
                  "and acceptance do NOT apply to the next task. Preserve this archive pointer: "
                  f"{root}. Its checkpoint.path locates the full pre-compaction state and transcript.")
        started = time.monotonic()
        proc = await asyncio.create_subprocess_exec(
            *argv, cwd=str(self.repo_root), env=_build_subprocess_env(self.oauth_token),
            stdin=asyncio.subprocess.PIPE, stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE, start_new_session=True)
        pending = asyncio.create_task(proc.communicate(prompt.encode()))
        try:
            stdout, stderr = await asyncio.wait_for(asyncio.shield(pending), timeout=180)
        except (asyncio.TimeoutError, asyncio.CancelledError):
            with suppress(ProcessLookupError):
                kill_process_tree(proc.pid)
            await pending
            raise
        text = stdout.decode(errors="replace")
        root.mkdir(parents=True, exist_ok=True)
        (root / "boundary-compact.jsonl").write_text(text)
        (root / "boundary-compact.stderr").write_bytes(stderr)
        events = []
        for line in text.splitlines():
            try:
                row = json.loads(line)
            except ValueError:
                continue
            if isinstance(row, dict):
                events.append(row)
        final = next((r for r in reversed(events) if r.get("type") == "result"), {})
        compacted = any(r.get("subtype") == "compact_boundary" for r in events)
        too_short = final.get("result") == "Not enough messages to compact."
        if (proc.returncode or final.get("is_error") or final.get("subtype") != "success"
                or final.get("session_id") != session_id
                or not (compacted or too_short)):
            raise RuntimeError(f"Native boundary compaction not confirmed; session retained. See {root}")
        receipt = {"session_id": session_id, "compacted": compacted,
                   "reason": "compacted" if compacted else "native_history_too_short",
                   "elapsed_s": round(time.monotonic() - started, 3),
                   "previous_task": str(root)}
        (begin_next_task(session_id) / "boundary.json").write_text(json.dumps(receipt, indent=2))
        return receipt

    async def author(self, request: AuthoringRequest) -> AuthoringResult:
        result = AuthoringResult(ok=False, provider=self.provider_name)
        precondition_err = self._check_preconditions()
        if precondition_err:
            result.error = precondition_err
            return result
        # A partial skill install must fail, not run an unguided session.
        try:
            _ensure_skill_mounts(self.repo_root)
        except RuntimeError as exc:
            result.error = str(exc)
            return result

        system_prompt = _build_system_prompt(request)
        user_prompt = _build_user_prompt(request, system_prompt=system_prompt)
        mcp_config_json = _build_mcp_config_json(self.mcp_command)

        sysprompt_fd, sysprompt_path = tempfile.mkstemp(
            prefix="robocommons_sysprompt_", suffix=".txt",
        )
        with os.fdopen(sysprompt_fd, "w") as f:
            f.write(system_prompt)

        # Stdin is a file, not a pipe written after spawn: the CLI waits only 3s
        # for stdin, and a blocked event loop can miss that window.
        prompt_fd, prompt_path = tempfile.mkstemp(
            prefix="robocommons_userprompt_", suffix=".txt",
        )
        with os.fdopen(prompt_fd, "w") as f:
            f.write(user_prompt)

        argv = self._build_command(
            user_prompt=user_prompt,
            sysprompt_file=sysprompt_path,
            mcp_config_json=mcp_config_json,
            request=request,
        )
        resume_id = _resolve_resume_id(request)
        env = _build_subprocess_env(self.oauth_token)
        import uuid
        set_runtime_env('TRACE_RUN_ID', uuid.uuid4().hex, env)
        set_runtime_env('OUTER_COMPLETION_RESERVED', "1" if (request.extra or {}).get("outer_completion_reserved") is True else "0", env)
        clear_runtime_env('EXPORT_REVIEW_ROOT', env)
        clear_runtime_env('CONTEXT_ARCHIVE_DIR', env)
        session_dir = (request.extra or {}).get("session_dir")
        if session_dir:
            if not isinstance(session_dir, str) or not re.fullmatch(r"[A-Za-z0-9_-]+", session_dir):
                raise ValueError("session_dir must be a single artifact directory name")
            from robocommons.core.session.artifact_bundle import _sessions_root
            set_runtime_env('CONTEXT_ARCHIVE_DIR', str(_sessions_root() / session_dir / "context"), env)
        _thread_task_plan(env, request)
        if resume_id:
            _begin_task_if_contract_changed(resume_id, (request.extra or {}).get("task_plan"))
        set_runtime_env('AUTHOR_NATIVE_RESOURCES', json.dumps(native_resources(request.domain)), env)
        # In a thread so the blocking call does not stall concurrent candidates.
        await asyncio.to_thread(
            _preflight_mcp_server, env, repo_root=self.repo_root)

        # Absolute deadline (epoch seconds) for the MCP server to report
        # wall_remaining_s on each tool result; set after preflight so the
        # countdown starts at spawn.
        _wall = float(request.subprocess_timeout_s
                      or self.subprocess_timeout_s)
        set_runtime_env('WALL_DEADLINE_EPOCH', str(time.time() + _wall), env)
        # The MCP server tags its tool-cost rows with this domain.
        if request.domain:
            set_runtime_env('DOMAIN', str(request.domain), env)

        _emit({
            "start": "yes",
            "domain": request.domain,
            "model": self.model,
            "modification": bool(request.modification),
            "max_turns": request.max_turns,
            "session_id": request.session_id or "",
            "cwd": str(self.repo_root),
        })
        # No-op when event_sink is None.
        from robocommons.core.session.event_loop import StageBegin, StageEnd, emit_to_sink
        await emit_to_sink(request, StageBegin(
            stage="claude_cli_author", model=self.model,
        ))

        t0 = time.perf_counter()
        try:
            # A new session lets a timeout kill the whole tree; otherwise the
            # CLI's children (MCP server etc.) outlive it.
            with open(prompt_path, "rb") as prompt_file:
                proc = await asyncio.create_subprocess_exec(
                    *argv,
                    cwd=str(self.repo_root),
                    env=env,
                    stdin=prompt_file,
                    stdout=asyncio.subprocess.PIPE,
                    stderr=asyncio.subprocess.PIPE,
                    start_new_session=True,
                )
            _emit({"subprocess_started": "yes", "pid": proc.pid,
                   "model": self.model, "resume_session": resume_id,
                   "context_archive": genv('CONTEXT_ARCHIVE_DIR', environ=env)})
            # Shield communicate() so a timeout does not cancel its readers;
            # the stream-json buffered so far survives the kill.
            _comm = asyncio.ensure_future(proc.communicate())
            try:
                stdout_bytes, stderr_bytes = await asyncio.wait_for(
                    asyncio.shield(_comm),
                    timeout=_wall,
                )
            except asyncio.TimeoutError:
                # Bash may start new process groups, so kill descendants
                # while the session leader still exists.
                try:
                    kill_process_tree(proc.pid)
                except (ProcessLookupError, PermissionError):
                    proc.kill()
                with suppress(asyncio.TimeoutError):
                    await asyncio.wait_for(proc.wait(), timeout=5.0)
                # The kill closes the pipes, so communicate() returns promptly.
                try:
                    stdout_bytes, _ = await asyncio.wait_for(
                        _comm, timeout=5.0)
                except Exception:
                    _comm.cancel()
                    stdout_bytes = b""
                stdout = (stdout_bytes.decode("utf-8", errors="replace")
                          if stdout_bytes else "")
                result.elapsed_s = time.perf_counter() - t0
                result.error = (
                    f"claude -p timed out after {_wall}s "
                    f"(SIGKILL sent to pgid)"
                )
                # A result that arrived just before the kill is a finished answer.
                try:
                    _to_payload, _to_tools = _parse_stream_json(stdout)
                except Exception:
                    _to_payload, _to_tools = None, []
                result.raw_output = {
                    "timed_out_s": _wall,
                    "stream_events": stdout.count("\n"),
                    "stream_tools": _to_tools[-8:],
                }
                result.tool_calls = _parse_stream_tool_calls(stdout)
                result.session_id = _stream_session_id(stdout) or resume_id
                _record_provider_metrics(result, _to_payload)
                if not result.ok:
                    with suppress(Exception):
                        from robocommons.core.session.artifact_bundle import (
                            persist_dispatch_failure,
                        )
                        plan = request.extra.get("task_plan", {})
                        persist_dispatch_failure(
                            "author_timeout",
                            str(plan.get("task_name") or "author"),
                            argv, stdout, "", result.error,
                        )
                _to_so = (_to_payload or {}).get("structured_output")
                _to_parsed = (
                    _to_so if isinstance(_to_so, dict)
                    else _extract_final_json(
                        str((_to_payload or {}).get("result", "") or ""))
                )
                _to_parsed, _to_code = (_recover_final_candidate(_to_parsed, result.tool_calls)
                    if isinstance(_to_parsed, dict) else ({}, ""))
                # A selection recorded before a denied StructuredOutput is
                # only in the pending handoff file.
                if result.session_id:
                    from robocommons.authoring.claude.session_context import (
                        read_pending_handoff,
                        session_root,
                    )
                    _pending_root = session_root({"session_id": result.session_id})
                    _pending_path = _pending_root / "pending-handoff.json"
                    if _pending_path.exists():
                        try:
                            _selection, _ = read_pending_handoff(_pending_root)
                            _to_parsed, _to_code = _recover_final_candidate(_selection, result.tool_calls)
                        except (OSError, TypeError, ValueError, KeyError) as exc:
                            _to_parsed, _to_code = {"packet_path": str(_pending_path),
                                "_candidate_error": f"Invalid selected checkpoint: {exc}"}, ""
                if _to_code and _to_parsed.get("task_name"):
                    result.task_schema = {
                        k: v for k, v in _to_parsed.items()
                        if k not in _HANDOFF_FIELDS
                    }
                    result.code = _to_code
                    result.goal_state_code = _to_parsed.get(
                        "goal_state_code", "")
                _record_candidate_handoff(result, _to_parsed, request, result.tool_calls)
                if (result.code and _to_parsed.get("task_name")
                        and result.candidate_handoff.get("status") not in {"pending_validation", "invalid"}
                        and not _to_parsed.get("decline")
                        and _validated_final_code(request, _to_code, result.tool_calls, result.task_schema)):
                    result.ok = True
                    result.error = None
                    result.raw_output["salvaged_after_timeout"] = True
                if not result.ok and not result.candidate_handoff and not _to_parsed.get("decline"):
                    _draft_schema, _draft_code = _salvage_timeout_draft(
                        request, result.tool_calls)
                    if _draft_code:
                        result.task_schema = {k: v for k, v in _draft_schema.items()
                            if k not in _HANDOFF_FIELDS}
                        result.code = _draft_code
                        result.ok = True
                        result.error = None
                        result.raw_output["salvaged_draft_after_timeout"] = True
                _emit({"timeout_salvage": result.ok,
                       "session_id": result.session_id,
                       "stream_events": stdout.count("\n"),
                       "elapsed_s": f"{result.elapsed_s:.2f}"})
                await emit_to_sink(request, StageEnd(
                    stage="claude_cli_author", ok=result.ok,
                    elapsed_s=result.elapsed_s, error=result.error,
                ))
                return result
        except Exception as exc:
            result.elapsed_s = time.perf_counter() - t0
            result.error = f"subprocess launch failed: {type(exc).__name__}: {exc}"
            await emit_to_sink(request, StageEnd(
                stage="claude_cli_author", ok=False,
                elapsed_s=result.elapsed_s, error=result.error,
            ))
            return result
        finally:
            for _p in (sysprompt_path, prompt_path):
                with suppress(OSError):
                    os.unlink(_p)

        elapsed = time.perf_counter() - t0
        result.elapsed_s = elapsed

        stdout = stdout_bytes.decode("utf-8", errors="replace") if stdout_bytes else ""
        stderr = stderr_bytes.decode("utf-8", errors="replace") if stderr_bytes else ""
        # An error/max-turns exit may have only its init event, not a final result.
        result.session_id = _stream_session_id(stdout) or resume_id

        if proc.returncode != 0:
            # A stale --resume id must not fail the round: cold-start once.
            if resume_id and _is_resume_error(stdout, stderr):
                _emit({
                    "resume_failed": "yes",
                    "session_id": resume_id[:8],
                    "fallback": "cold_start",
                })
                from dataclasses import replace
                remaining = _wall - elapsed
                if remaining <= 0:
                    result.error = "validation_incomplete: author budget exhausted while restoring native session"
                    return result
                retry = await self.author(replace(
                    _strip_resume(request), subprocess_timeout_s=remaining))
                retry.elapsed_s += elapsed
                retry.raw_output["resume_fallback_elapsed_s"] = elapsed
                return retry
            # An empty stderr is itself diagnostic, so say so.
            stderr_diag = (
                stderr[:5000] if stderr
                else "(empty stderr — CLI exited without diagnostic output)"
            )
            result.error = _tag_infra(
                f"claude -p exited rc={proc.returncode}. "
                f"stderr_head={stderr_diag[:500]!r}",
                stderr, stdout,
            )
            # Record how far the session got from the partial stream.
            try:
                _sv_payload, _sv_tools = _parse_stream_json(stdout)
            except Exception:
                _sv_payload, _sv_tools = None, []
            result.raw_output = {
                "returncode": proc.returncode,
                "stdout_full": stdout[:10000],
                "stderr_full": stderr_diag,
                "argv_head": " ".join(argv[:8]),
                "stream_events": stdout.count("\n"),
                "stream_tools": _sv_tools[-8:],
            }
            result.tool_calls = _parse_stream_tool_calls(stdout)
            _record_provider_metrics(result, _sv_payload)
            # The in-memory copies above are truncated; keep the full output on disk.
            with suppress(Exception):
                from robocommons.core.session.artifact_bundle import (
                    persist_dispatch_failure,
                )
                persist_dispatch_failure(
                    f"author_rc{proc.returncode}",
                    getattr(request, "task_name", "") or "author",
                    argv, stdout, stderr,
                )
            await emit_to_sink(request, StageEnd(
                stage="claude_cli_author", ok=False,
                elapsed_s=result.elapsed_s, error=result.error,
            ))
            return result

        payload, _stream_tools = _parse_stream_json(stdout)
        result.tool_calls = _parse_stream_tool_calls(stdout)
        if not result.tool_calls:
            result.tool_calls = [{"name": name} for name in _stream_tools]
        if payload is None:
            result.error = "failed to parse CLI stream-json payload"
            result.raw_output = {"stdout_head": stdout[:1000]}
            _record_provider_metrics(result, None)
            await emit_to_sink(request, StageEnd(
                stage="claude_cli_author", ok=False,
                elapsed_s=result.elapsed_s, error=result.error,
            ))
            return result
        _record_provider_metrics(result, payload)

        # rc=0 can still carry an error payload (e.g. error_max_turns).
        if payload.get("is_error"):
            result.error = _tag_infra(
                f"CLI error payload: subtype={payload.get('subtype', '?')} "
                f"result={str(payload.get('result', ''))[:300]}",
                str(payload.get("result", "")), str(payload.get("subtype", "")),
            )
            await emit_to_sink(request, StageEnd(
                stage="claude_cli_author", ok=False,
                elapsed_s=result.elapsed_s, error=result.error,
            ))
            return result

        result_text = payload.get("result", "") or ""
        so = payload.get("structured_output")
        parsed = so if isinstance(so, dict) else _extract_final_json(result_text)
        # Raw provider durations; API time can overlap and exceed wall time.
        _dur_ms = payload.get("duration_ms")
        _api_ms = payload.get("duration_api_ms")
        _emit({
            "done": "yes",
            "ok": parsed is not None,
            "cost_usd": round(result.cost_usd, 4),
            "session_id": result.session_id,
            "elapsed_s": f"{elapsed:.2f}",
            "result_chars": len(result_text),
            "num_turns": payload.get("num_turns"),
            "duration_ms": _dur_ms,
            "duration_api_ms": _api_ms,
        })

        if parsed is None:
            result.error = (
                f"failed to extract task JSON from CLI result text "
                f"({len(result_text)} chars). The LLM may not have produced "
                "a ```json fenced block."
            )
            result.raw_output["result_text_head"] = result_text[:1500]
            await emit_to_sink(request, StageEnd(
                stage="claude_cli_author", ok=False,
                elapsed_s=result.elapsed_s, error=result.error,
            ))
            return result

        goal_state_code = parsed.get("goal_state_code", "")

        parsed, final_code = _recover_final_candidate(parsed, result.tool_calls)
        result.task_schema = {
            k: v for k, v in parsed.items() if k not in _HANDOFF_FIELDS
        }
        result.code = final_code
        result.goal_state_code = goal_state_code
        _record_candidate_handoff(result, parsed, request, result.tool_calls)
        # A decline is the model's claim, not a validator verdict; keep its explanation.
        _dec = parsed.get("decline")
        if isinstance(_dec, dict) and _dec.get("reason"):
            result.raw_output["decline"] = dict(_dec)
            result.ok = False
            result.error = (
                "author_declined: unresolved — "
                f"{str(_dec.get('reason'))[:400]} | evidence: "
                f"{str(_dec.get('evidence') or '')[:600]} | alternatives: "
                f"{str(_dec.get('alternatives') or '')[:400]}"
            )
            await emit_to_sink(request, StageEnd(
                stage="claude_cli_author", ok=False,
                elapsed_s=result.elapsed_s, error=result.error,
            ))
            return result
        result.ok = bool(result.code) and bool(result.task_schema.get("task_name"))
        if result.candidate_handoff.get("status") in {"pending_validation", "invalid"}:
            result.ok = False
            result.error = ("validation_incomplete: selected code/schema checkpoint awaits outer validation"
                            if result.candidate_handoff["status"] == "pending_validation"
                            else "candidate_handoff_invalid: " + result.candidate_handoff.get("error", ""))
        if (result.ok and _mechanical_gate(request)
                and not _validated_final_code(request, result.code, result.tool_calls, result.task_schema)):
            result.ok = False
            result.error = "validation_incomplete: final draft lacks exact code/schema mechanical validation"
        if not result.ok and not result.error:
            result.error = "parsed JSON missing required fields (need code + task_name)"
        await emit_to_sink(request, StageEnd(
            stage="claude_cli_author", ok=result.ok,
            elapsed_s=result.elapsed_s, error=result.error,
        ))
        return result


__all__ = ["ClaudeCLIAuthoringAgent"]


# ── Reading the CLI output and classifying failures ──────────────────────────


def _parse_stream_json(stdout: str) -> tuple[Optional[dict], list[str]]:
    """Return the final stream-json result and ordered tool names."""
    tools: list[str] = []
    if not stdout:
        return None, tools
    with suppress(json.JSONDecodeError):
        obj = json.loads(stdout)
        if isinstance(obj, dict):
            return obj, tools
    payload = None
    for line in stdout.splitlines():
        try:
            event = json.loads(line)
        except json.JSONDecodeError:
            continue
        if not isinstance(event, dict):
            continue
        if event.get("type") == "assistant":
            message = event.get("message")
            for block in ((message.get("content") or [])
                          if isinstance(message, dict) else []):
                if isinstance(block, dict) and block.get("type") == "tool_use":
                    name = str(block.get("name") or "")
                    if name:
                        tools.append(name)
        elif event.get("type") == "result":
            payload = event
    return payload, tools


def _parse_stream_tool_calls(stdout: str) -> list[dict]:
    """Pair Claude stream-json tool calls with their later result payloads."""
    calls: list[dict] = []
    by_id: dict[str, dict] = {}
    for line in (stdout or "").splitlines():
        try:
            event = json.loads(line)
        except (TypeError, json.JSONDecodeError):
            continue
        if not isinstance(event, dict):
            continue
        message = event.get("message")
        blocks = (message.get("content") or []) if isinstance(message, dict) else []
        if event.get("type") == "assistant":
            for block in blocks:
                if not (isinstance(block, dict)
                        and block.get("type") == "tool_use"
                        and block.get("name")):
                    continue
                row = {"name": str(block["name"])}
                if (row["name"] in {"Skill", "Agent", "SendMessage"}
                        or row["name"].endswith(("compile_task_ir", "validate_task_draft"))):
                    row["input"] = block.get("input") or {}
                elif row["name"] in {"Write", "Edit"}:
                    tool_input = block.get("input") or {}
                    if isinstance(tool_input, dict) and tool_input.get("file_path"):
                        row["input"] = {"file_path": tool_input["file_path"]}
                calls.append(row)
                if block.get("id"):
                    by_id[str(block["id"])] = row
        elif event.get("type") == "user":
            for block in blocks:
                if not (isinstance(block, dict)
                        and block.get("type") == "tool_result"):
                    continue
                row = by_id.get(str(block.get("tool_use_id") or ""))
                if row is None:
                    continue
                if not (row["name"] in {"Skill", "Agent", "SendMessage"}
                        or row["name"].endswith(("compile_task_ir", "validate_task_draft"))):
                    continue
                content = block.get("content")
                if isinstance(content, list):
                    raw = "".join(
                        str(item.get("text") or "")
                        for item in content
                        if isinstance(item, dict)
                        and item.get("type") == "text")
                else:
                    raw = str(content or "")
                try:
                    parsed = json.loads(raw)
                except (TypeError, json.JSONDecodeError):
                    parsed = raw
                row["is_error"] = bool(block.get("is_error"))
                if row["name"] in {"Skill", "Agent", "SendMessage"}:
                    row["result"] = parsed
                elif isinstance(parsed, dict):
                    row["result"] = {
                        key: parsed[key] for key in (
                            "ok", "infeasible", "reason", "ir_expressibility",
                            "validated_draft", "candidate_packet", "failed_at", "error_kind",
                            "error", "evidence_path")
                        if key in parsed
                    }
                    if isinstance(parsed.get("experiment"), dict):
                        row["result"]["experiment"] = {key: parsed["experiment"][key] for key in (
                            "failure_focus", "packet_path", "capture_states", "code_sha256", "schema_sha256")
                            if key in parsed["experiment"]}
                else:
                    row["result"] = parsed
    return calls


def _stream_session_id(stdout: str) -> str:
    """The last session id in the stream; works without a final result event."""
    session_id = ""
    for line in stdout.splitlines():
        try:
            event = json.loads(line)
        except ValueError:
            continue
        if (isinstance(event, dict) and event.get("type") in {"system", "result"}
                and isinstance(event.get("session_id"), str)):
            session_id = event["session_id"] or session_id
    return session_id


def _record_provider_metrics(result: AuthoringResult, payload: Optional[dict]) -> None:
    """Copy cost, session id, usage and workflow status from the CLI payload onto ``result``."""
    if payload:
        result.cost_usd = float(payload.get("total_cost_usd", 0.0) or 0.0)
        result.session_id = payload.get("session_id") or result.session_id
        result.raw_output["provider_metrics"] = {
            key: payload[key] for key in (
                "usage", "modelUsage", "num_turns", "duration_ms", "duration_api_ms")
            if key in payload
        }
    if result.session_id:
        from robocommons.authoring.claude.session_context import native_workflow_status, session_root
        root = session_root({"session_id": result.session_id})
        if root.is_dir():
            try:
                status = native_workflow_status(root)
            except (OSError, ValueError) as exc:
                status = {"status": "unknown", "error": str(exc)}
            result.raw_output.setdefault("provider_metrics", {})["native_workflow"] = status


_RESUME_ERROR_MARKERS = (
    "no conversation found",  # CLI: "No conversation found with session ID: …"
    "session not found",
    "invalid session",
    "not a valid session",
)


def _is_resume_error(stdout: str, stderr: str) -> bool:
    """True when a failed CLI call smells like a stale/expired --resume id."""
    blob = f"{stdout}\n{stderr}".lower()
    return any(m in blob for m in _RESUME_ERROR_MARKERS)


def _resolve_resume_id(request: "AuthoringRequest") -> str:
    return request.session_id or ""


def _strip_resume(request: "AuthoringRequest") -> "AuthoringRequest":
    """The request without resume ids, pointing at the previous session's evidence for a cold start."""
    import dataclasses
    extra = dict(request.extra or {})
    old_session = _resolve_resume_id(request)
    if old_session:
        from robocommons.authoring.claude.session_context import session_root
        extra["recovery_context_root"] = str(session_root({"session_id": old_session}))
    return dataclasses.replace(request, session_id=None, extra=extra)


_INFRA_RE = re.compile(
    r"usage limit|rate limit|limit reached|limit will reset|resets? at"
    r"|insufficient credit|out of credits|quota exceeded|billing"
    r"|overloaded_error", re.I)


def _tag_infra(error: str, *evidence: str) -> str:
    """Prefix ``INFRA_LIMIT:`` when the failure is a usage/billing limit, not the model.

    Callers must not spend retries on it or record it as a task failure.
    """
    if any(_INFRA_RE.search(t or "") for t in (error,) + evidence):
        return "INFRA_LIMIT: " + error
    return error


# ── Recovering the returned candidate ────────────────────────────────────────


def _recover_final_candidate(submission: dict, calls: list[dict]) -> tuple[dict, str]:
    """Return (schema, code) for the submitted candidate.

    An explicit packet or schema wins over earlier validate_task_draft calls.
    Resolving is not acceptance: the pair still needs outer validation. On error
    returns the submission with ``_candidate_error`` and empty code.
    """
    parsed = dict(submission)
    if parsed.get("packet_path"):
        try:
            packet = _explicit_candidate_packet(parsed)
            return {**packet["schema"], "packet_path": parsed["packet_path"],
                    **({"decline": parsed["decline"]} if "decline" in parsed else {})}, packet["code"]
        except (OSError, TypeError, ValueError, KeyError) as exc:
            return {**parsed, "_candidate_error": str(exc)}, ""
    try:
        code = _final_task_code(parsed)
        if "schema" in parsed or parsed.get("schema_path"):
            from robocommons.tools.task_tools import _resolve_schema_input
            schema = _resolve_schema_input(parsed.get("schema"), parsed.get("schema_path", ""))
            if not isinstance(schema, dict) or schema.get("task_name") != parsed.get("task_name"):
                raise ValueError("Explicit schema must name the submitted task")
            return {**schema, **{k: parsed[k] for k in ("code_path", "decline") if k in parsed}}, code
        # A complete inline TaskPlan counts as an explicit schema too.
        if "schema_version" in parsed and "predicates" in parsed and "assets" in parsed:
            return parsed, code
    except (OSError, TypeError, ValueError, KeyError) as exc:
        return {**parsed, "_candidate_error": str(exc)}, ""
    edited_after_submission = False
    for call in reversed(calls):
        if call.get("name") in {"Write", "Edit"}:
            edited_after_submission = True
            continue
        if not str(call.get("name") or "").endswith("validate_task_draft"):
            continue
        result = call.get("result")
        if isinstance(result, dict) and result.get("validated_draft"):
            try:
                packet = _read_draft_packet(result["validated_draft"])
                name = packet.get("task_name") or (packet.get("execution") or {}).get("task_name")
                if (code and name == parsed.get("task_name")
                        and (packet["code"] == code or (
                            packet.get("ok") is True and result.get("ok") is True
                            and not parsed.get("code_path") and not edited_after_submission))):
                    return {**dict(packet.get("schema") or {}),
                            **({"decline": parsed["decline"]} if "decline" in parsed else {})}, packet["code"]
            except (OSError, TypeError, ValueError, KeyError):
                continue
        args = call.get("input")
        if not (isinstance(args, dict) and code and not edited_after_submission
                and args.get("task_name") == parsed.get("task_name")):
            continue
        try:
            schema = args.get("schema")
            if schema is None and args.get("schema_path"):
                from robocommons.tools.task_tools import _resolve_schema_input
                schema = _resolve_schema_input(None, args["schema_path"])
            if schema is None and args.get("packet_path"):
                from robocommons.core.task_runtime import read_candidate_packet
                schema = read_candidate_packet(args["packet_path"], task_name=args["task_name"])["schema"]
            if isinstance(schema, dict) and _final_task_code(args) == code:
                return {**parsed, **schema, "task_name": parsed["task_name"]}, code
        except (OSError, TypeError, ValueError, KeyError):
            continue
    return parsed, code


def _explicit_candidate_packet(submission: dict) -> dict:
    """Load the checkpoint at ``packet_path``; raise ValueError if other submitted fields disagree."""
    from robocommons.core.env import draft_stash_dir
    from robocommons.core.task_runtime import digest, read_candidate_packet
    path = Path(submission["packet_path"]).resolve()
    if not path.is_relative_to(draft_stash_dir().resolve()):
        raise ValueError("packet_path must select a checkpoint in the current draft stash")
    packet = read_candidate_packet(path, task_name=submission.get("task_name", ""))
    name = packet["execution"]["task_name"]
    if not name or packet["schema"].get("task_name") != name:
        raise ValueError("Checkpoint schema task_name differs from its execution record")
    if "code" in submission and submission["code"] != packet["code"]:
        raise ValueError("code differs from the selected checkpoint")
    if "code_path" in submission and Path(submission["code_path"]).read_bytes() != packet["code"].encode("utf-8"):
        raise ValueError("code_path differs from the selected checkpoint")
    for key in ("schema", "schema_path"):
        if key not in submission:
            continue
        from robocommons.tools.task_tools import _resolve_schema_input
        schema = _resolve_schema_input(submission[key] if key == "schema" else None,
                                       submission[key] if key == "schema_path" else "")
        if digest(schema) != digest(packet["schema"]):
            raise ValueError(f"{key} differs from the selected checkpoint")
    return packet


def _final_task_code(submission: dict) -> str:
    """Resolve and complete source exactly as validate_task_draft does."""
    from robocommons.tools.probing_tools import _resolve_task_code
    from robocommons.core.compiler.scene_compiler import splice_companions
    if submission.get("packet_path") and not (submission.get("code") or submission.get("code_path")):
        from robocommons.core.task_runtime import read_candidate_packet
        code = read_candidate_packet(submission["packet_path"],
                                     task_name=submission.get("task_name", ""))["code"]
    else:
        code = _resolve_task_code(submission.get("code", ""), submission.get("code_path", ""))
    return splice_companions(code, submission.get("task_name", "")) if code else ""


def _read_draft_packet(path) -> dict:
    """Read a draft packet.

    A packet with ``execution`` metadata is fully checked by
    :func:`read_candidate_packet`; one without (an older stash format) only
    needs source code and an object schema.
    """
    from robocommons.core.task_runtime import read_candidate_packet
    packet = json.loads(Path(path).read_text())
    if not isinstance(packet, dict):
        raise ValueError("Draft packet must be an object")
    if "execution" in packet:
        return read_candidate_packet(path)  # Never downgrade a corrupt current record.
    if not isinstance(packet.get("code"), str) or not isinstance(packet.get("schema", {}), dict):
        raise ValueError("Legacy draft needs source and an object schema")
    return packet


def _validated_final_code(request: "AuthoringRequest", code: str, calls: list[dict],
                          schema: Optional[dict] = None, *, require_receipt: bool = False) -> bool:
    """True when the latest validate_task_draft passed on exactly this code and schema.

    Without ``require_receipt`` the check passes unless role agents and a task
    plan are both active.
    """
    from robocommons.core.task_runtime import digest
    from robocommons.core.env import role_agents_enabled
    if not require_receipt and (not role_agents_enabled() or not (request.extra or {}).get("task_plan")):
        return True
    if not isinstance(schema, dict):
        return False
    task_name = ((request.extra or {}).get("task_plan") or {}).get("task_name") or schema.get("task_name")
    if not task_name or schema.get("task_name") != task_name:
        return False
    for call in reversed(calls):
        if not str(call.get("name") or "").endswith("validate_task_draft"):
            continue
        try:
            entry = _read_draft_packet(call["result"]["validated_draft"])
        except (OSError, KeyError, TypeError, ValueError):
            return False
        return (not call.get("is_error") and call["result"].get("ok") is True
                and entry.get("ok") is True and entry.get("code") == code
                and digest(entry.get("schema")) == digest(schema)
                and (entry.get("task_name") or (entry.get("execution") or {}).get("task_name")) == task_name)
    return False


def _record_candidate_handoff(result: "AuthoringResult", parsed: dict,
                              request: "AuthoringRequest", calls: list[dict]) -> None:
    """Record the selected checkpoint in ``result.candidate_handoff``.

    Status is validated, pending_validation or invalid; invalid clears the
    result's code and schema. Salvage must not replace a recorded selection.
    """
    if not parsed.get("packet_path"):
        return
    from robocommons.core.task_runtime import contract_digest, digest
    handoff = {"explicit": True, "packet_path": str(parsed["packet_path"]),
               "task_name": parsed.get("task_name"), "status": "invalid"}
    if isinstance(parsed.get("decline"), dict):
        handoff["decline"] = dict(parsed["decline"])
    try:
        if parsed.get("_candidate_error"):
            raise ValueError(parsed["_candidate_error"])
        packet = _explicit_candidate_packet({"task_name": parsed.get("task_name"),
                                             "packet_path": parsed["packet_path"]})
        plan = (request.extra or {}).get("task_plan") or {}
        if plan and plan.get("task_name") != packet["schema"]["task_name"]:
            raise ValueError("Selected checkpoint belongs to a different requested task")
        if packet.get("task_plan") is not None and contract_digest(packet["task_plan"]) != contract_digest(plan):
            raise ValueError("Selected checkpoint belongs to a different task contract")
        if (plan.get("metadata") or {}).get("authoring_mode") == "session" and not packet.get("task_plan"):
            raise ValueError("Session checkpoint lacks its task contract provenance")
        if packet["code"] != result.code or digest(packet["schema"]) != digest(result.task_schema):
            raise ValueError("Selected checkpoint pair changed during handoff")
        validated = _validated_final_code(request, result.code, calls, result.task_schema,
                                           require_receipt=True)
        # A successful stash records a pair; only validation certifies it.
        handoff.update(status="validated" if validated and not handoff.get("decline") else "pending_validation",
                       code_sha256=digest(result.code), schema_sha256=digest(result.task_schema))
        if result.session_id and handoff.get("decline"):
            from robocommons.authoring.claude.session_context import reconsidered_decline, session_root
            if reconsidered_decline(session_root({"session_id": result.session_id}), parsed):
                handoff["decline_reconsidered"] = True
    except (OSError, TypeError, ValueError, KeyError) as exc:
        handoff["error"] = str(exc)
        result.code = ""
        result.task_schema = {}
    result.candidate_handoff = handoff
    result.raw_output["candidate_handoff"] = dict(handoff)


_HANDOFF_FIELDS = {"code", "code_path", "packet_path", "schema", "schema_path",
                   "decline", "_candidate_error"}


def _salvage_timeout_draft(
    request: "AuthoringRequest", calls: list[dict],
) -> tuple[dict, str]:
    """(schema, code) of the last /tmp .py draft defining the task class, else ({}, "").

    Downstream gates still validate the recovered draft.
    """
    from robocommons.core.env import role_agents_enabled
    plan = (request.extra or {}).get("task_plan") or {}
    task_name = str(plan.get("task_name") or "")
    if not task_name:
        return {}, ""
    roots = {Path("/tmp").resolve(), Path(tempfile.gettempdir()).resolve()}
    for call in reversed(calls):
        if call.get("name") not in {"Write", "Edit"}:
            continue
        try:
            path = Path(call["input"]["file_path"]).resolve()
            if path.suffix != ".py" or not any(path.is_relative_to(root) for root in roots):
                continue
            schema, code = _recover_final_candidate(
                {"code_path": str(path), "task_name": task_name}, calls)
            if role_agents_enabled() and not _validated_final_code(request, code, calls, {k: v for k, v in schema.items() if k not in _HANDOFF_FIELDS}):
                continue  # an edit after validation is not the validated draft
            if len(code) > 1_000_000:
                continue
            tree = ast.parse(code)
        except (KeyError, OSError, SyntaxError, TypeError, ValueError):
            continue
        if any(isinstance(node, ast.ClassDef) and node.name == task_name
               for node in tree.body):
            return {**plan, **schema,
                    "task_name": task_name, "code": code,
                    "code_path": str(path)}, code
    return {}, ""


# ── What the session is given: mounts, hooks, sandbox and tools ──────────────


def _resolve_repo_root() -> Path:
    # Env var, else the dir containing the MCP script, else cwd.
    from robocommons.core.env import repo_root
    return repo_root(MCP_SCRIPT_REL) or Path.cwd()


def _ensure_skill_mounts(root: Path) -> None:
    """Symlink the packaged skills and role agents into <root>/.claude/.

    Mounts are named by the frontmatter ``name:``. Idempotent; never overwrites
    an existing mount. Raises RuntimeError for a missing required skill, broken
    relative markdown link, or stale/conflicting mount.
    """
    src_root = Path(__file__).resolve().parents[2] / "skills"
    primary = src_root / "robocommons-task-authoring" / "SKILL.md"
    if not primary.is_file():
        raise RuntimeError(f"Required primary skill is missing: {primary}")
    for reference in re.findall(r"\]\(([^)]+)\)", primary.read_text()):
        relative = reference.split("#", 1)[0]
        if relative.endswith(".md") and "://" not in relative:
            owner = primary.parent / relative
            if not owner.is_file():
                raise RuntimeError(f"Required authoring owner is missing: {owner}")
    # A skill mounts its whole directory; an agent mounts its single .md.
    # Files without a frontmatter `name:` are skipped.
    skills_dst_root = root / ".claude" / "skills"
    ours = {"agents"}  # the mounts checked below; other skills there are the user's
    for src, dst_root, whole_dir in (
        (sorted(src_root.glob("*/SKILL.md")), skills_dst_root, True),
        (sorted((src_root / "agents").glob("*.md")),
         root / ".claude" / "agents", False),
    ):
        for md in src:
            m = re.search(r"^name:\s*['\"]?([A-Za-z0-9_-]+)", md.read_text(), re.M)
            if not m:
                continue
            dst = dst_root / m.group(1) if whole_dir else dst_root / md.name
            target = md.parent if whole_dir else md
            if whole_dir:
                ours.add(dst.name)
            if dst.is_symlink() or dst.exists():
                mounted = dst / "SKILL.md" if whole_dir else dst
                if not mounted.is_file() or mounted.read_bytes() != md.read_bytes():
                    raise RuntimeError(
                        f"Stale/conflicting authoring mount: {dst}; expected {target}. "
                        "Reconcile the mount explicitly; existing files were preserved.")
                continue
            try:
                dst_root.mkdir(parents=True, exist_ok=True)
                # Relative inside root; absolute otherwise, since a cross-tree
                # relpath breaks on macOS /var.
                dst.symlink_to(
                    os.path.relpath(target, dst_root)
                    if target.is_relative_to(root) else target)
            except FileExistsError:
                # Another session mounted it first; accept it only if it matches.
                mounted = dst / "SKILL.md" if whole_dir else dst
                if not mounted.is_file() or mounted.read_bytes() != md.read_bytes():
                    raise RuntimeError(f"Stale/conflicting authoring mount: {dst}; expected {target}.")
            except OSError as exc:
                raise RuntimeError(f"Cannot install required authoring mount {dst}: {exc}") from exc

    # Also mount .claude/skills/agents -> <src_root>/agents so cross-links such as
    # ../agents/*.md and ../repairing-validation-failures/SKILL.md resolve cleanly.
    agents_src = src_root / "agents"
    if agents_src.is_dir():
        agents_dst = skills_dst_root / "agents"
        def _agents_mount_stale() -> bool:
            return not agents_dst.is_dir() or any(
                not (agents_dst / md.name).is_file()
                or (agents_dst / md.name).read_bytes() != md.read_bytes()
                for md in sorted(agents_src.glob("*.md")))
        if agents_dst.is_symlink() or agents_dst.exists():
            if _agents_mount_stale():
                raise RuntimeError(
                    f"Stale/conflicting authoring mount: {agents_dst}; expected {agents_src}. "
                    "Reconcile the mount explicitly; existing files were preserved.")
        else:
            try:
                skills_dst_root.mkdir(parents=True, exist_ok=True)
                agents_dst.symlink_to(
                    os.path.relpath(agents_src, skills_dst_root)
                    if agents_src.is_relative_to(root) else agents_src)
            except FileExistsError:
                if _agents_mount_stale():  # another session mounted it first
                    raise RuntimeError(f"Stale/conflicting authoring mount: {agents_dst}.")
            except OSError as exc:
                raise RuntimeError(
                    f"Cannot install required authoring mount {agents_dst}: {exc}") from exc

    # Verify relative markdown links in the RoboCommons mounts under .claude/skills.
    if skills_dst_root.is_dir():
        for entry in sorted(skills_dst_root.iterdir()):
            if not entry.is_dir() or entry.name not in ours:
                continue
            for mounted_md in sorted(entry.rglob("*.md")):
                for reference in re.findall(r"\]\(([^)]+)\)", mounted_md.read_text()):
                    relative = reference.split("#", 1)[0].strip()
                    if relative.endswith(".md") and "://" not in relative:
                        posix_target = mounted_md.parent / relative
                        lexical_target = Path(os.path.normpath(mounted_md.parent / relative))
                        if not posix_target.is_file() or not lexical_target.is_file():
                            raise RuntimeError(
                                f"Broken relative markdown link in mounted skill {mounted_md}: {reference}")


# Non-author claude -p calls pass this so they cannot inherit host plugin hooks.
NO_HOOKS_ARGS = ("--settings", '{"disableAllHooks":true}')


# The author gets exactly one hook (skill_stage_hook) and no user/local hooks.
_STAGE_HOOK = {
    "type": "command",
    "command": sys.executable,
    "args": [str(Path(__file__).with_name("skill_stage_hook.py"))],
    "timeout": 5,
}


AUTHOR_HOOK_ARGS = (
    "--setting-sources", "project",
    "--settings", json.dumps({"disableAllHooks": False, "sandbox": {
        "enabled": True,
        "failIfUnavailable": True,
        "allowUnsandboxedCommands": False,
        "filesystem": {"denyWrite": ["./*"], "allowWrite": ["/tmp"]},
    }, "hooks": {
        "SessionStart": [{"matcher": "startup|compact|resume", "hooks": [_STAGE_HOOK]}],
        "UserPromptExpansion": [{"hooks": [_STAGE_HOOK]}],
        "PreCompact": [{"matcher": "manual|auto", "hooks": [{**_STAGE_HOOK, "timeout": 30}]}],
        "PostCompact": [{"matcher": "manual|auto", "hooks": [_STAGE_HOOK]}],
        "SubagentStart": [{"hooks": [_STAGE_HOOK]}],
        "PreToolUse": [{"matcher": "*", "hooks": [_STAGE_HOOK]}],
        "PostToolUse": [{"matcher": "*", "hooks": [_STAGE_HOOK]}],
        "PostToolUseFailure": [{"matcher": "*", "hooks": [_STAGE_HOOK]}],
        "SubagentStop": [{"hooks": [_STAGE_HOOK]}],
        "Stop": [{"hooks": [_STAGE_HOOK]}],
        "SessionEnd": [{"hooks": [_STAGE_HOOK]}],
    }}, separators=(",", ":")),
    "--include-hook-events",
)


def _author_hook_args(repo_root: Path) -> tuple[str, ...]:
    """Bind the write deny to the real checkout, not Claude's temp cwd link."""
    from robocommons.core.sandbox import framework_source_roots
    args = list(AUTHOR_HOOK_ARGS)
    settings = json.loads(args[3])
    protected = [str(p) for p in framework_source_roots(repo_root)]
    settings["sandbox"]["filesystem"]["denyWrite"] = protected
    # Native Edit rules cover Write too; Bash needs the OS boundary above.
    settings["permissions"] = {"deny": [
        "Edit(/" + path.lstrip("/") + "/**)" for path in protected]}
    settings["sandbox"]["filesystem"]["allowWrite"] = list(dict.fromkeys((
        "/tmp",
        str(Path("/tmp").resolve()),
        str(Path(tempfile.gettempdir()).resolve()),
    )))
    # Lets evaluation callers hide prior answers from Read and Bash.
    denied = json.loads(genv('AUTHOR_READ_DENY', "[]", environ=os.environ))
    if not isinstance(denied, list) or any(
            not isinstance(path, str) or not Path(path).is_absolute() for path in denied):
        raise ValueError("ROBOCOMMONS_AUTHOR_READ_DENY must be a JSON list of absolute paths")
    if key_file := genv('GEMINI_API_KEY_FILE', environ=os.environ):
        # The opt-in MCP API wrapper reads this, never native Read/Bash agents.
        denied.append(str(Path(key_file).expanduser().resolve()))
    if denied:
        denied = list(dict.fromkeys(str(Path(path).resolve()) for path in denied))
        settings["sandbox"]["filesystem"]["denyRead"] = denied
        settings["permissions"]["deny"] += [
            rule for path in denied
            for rel in (path.lstrip("/"),)
            for rule in (f"Read(/{rel})", f"Read(/{rel}/**)")]
    args[3] = json.dumps(settings, separators=(",", ":"))
    return tuple(args)


_SIMULATION_RESEARCHERS = ("scene-asset-semantics-researcher", "spatial-feasibility-researcher")


def _default_allowed_tools() -> str:
    # MCP access is bound to the active framework; the sandbox limits Bash writes
    # and hooks limit Write/Edit.
    from robocommons.core.framework import mcp_tool_prefix
    base = ("Read,Grep,Glob,Bash,Write,Edit,Skill,TaskStop,WebFetch,WebSearch,"
            f"{mcp_tool_prefix().rstrip('_')}")
    # Each role agent narrows these tools further; ROBOCOMMONS_ROLE_AGENTS=0 disables them.
    from robocommons.core.env import role_agents_enabled
    if role_agents_enabled():
        base += ",Agent,SendMessage"
        prefix = mcp_tool_prefix().rstrip("_")
        base += "".join(f",{prefix}_{name.replace('-', '_')}" for name in _SIMULATION_RESEARCHERS)
    return base


def _scoped_research_agents(root: Path, mcp_config_json: str) -> dict:
    """Supply all native researchers; isolate MCP only for simulation roles."""
    from yaml import safe_load
    from robocommons.core.framework import mcp_tool_prefix

    prefix = mcp_tool_prefix().rstrip("_")
    servers = json.loads(mcp_config_json).get("mcpServers", {})
    agents = {}
    for name in ("framework-contract-researcher", *_SIMULATION_RESEARCHERS):
        path = root / ".claude" / "agents" / f"{name}.md"
        if not path.is_file():
            raise RuntimeError(f"Required native researcher is not mounted: {path}")
        _, header, body = path.read_text().split("---", 2)
        config = safe_load(header)
        config.pop("name")
        config["prompt"] = body.strip()
        config["tools"] = [tool.strip() for tool in config["tools"].split(",")]
        denied = config.get("disallowedTools") or []
        if isinstance(denied, str):
            denied = [v.strip() for v in denied.split(",")]
        config["disallowedTools"] = list(dict.fromkeys([*denied, "Agent", prefix]))
        if name not in _SIMULATION_RESEARCHERS:
            config["mcpServers"] = []  # This role investigates through native source/Bash.
            agents[name] = config
            continue
        # A child server needs its own name, or the CLI reuses the parent's connection.
        child_prefix = f"{prefix}_{name.replace('-', '_')}"
        child_server = child_prefix.removeprefix("mcp__")
        source = servers.get(prefix.removeprefix("mcp__"))
        config["mcpServers"] = [{child_server: {
            **source, "env": {**source.get("env", {}),
                              "ROBOCOMMONS_MCP_SERVER_NAME": child_server},
        }}] if source else []
        config["tools"].append(child_prefix)
        config["prompt"] = (f"Your isolated MCP tools use {child_prefix}__. "
                            "Scene IDs are local to that process; return measurements "
                            "and provenance, not a scene ID for the primary to reuse.\n\n"
                            + config["prompt"])
        config["disallowedTools"].extend(f"{child_prefix}__{tool}" for tool in (
            "compile_task_ir", "validate_task_draft", "stash_draft"))
        agents[name] = config
    return agents


# ── Prompts and the result schema ────────────────────────────────────────────


def _build_system_prompt(request: AuthoringRequest) -> str:
    """The author's system prompt; the CLI reads skills and CLAUDE.md from cwd."""
    from robocommons.core.framework import framework_prompt_facts
    from robocommons.validation.success_traceability import success_entrypoint
    fw_name, base_class, mcp_ref, _ = framework_prompt_facts()
    ext = f" extending {base_class}" if base_class else ""
    # Use the descriptor's entrypoint name (default ``_success``); naming the
    # wrong one makes the model invent hybrid methods.
    succ = success_entrypoint()
    base = (
        f"You are the {fw_name} task author. Explicitly invoke Skill(robocommons-task-authoring) "
        "unless already activated in this main session through native slash expansion or Skill. "
        "Interpret the original request using native source and simulation evidence; "
        "no per-task asset selection or predicate implementation is pre-established. "
        "Own the TaskPlan schema, task code and investigation. Preserve the literal "
        "request and explicit domain constraints. Use the advertised MCP names. "
        f"The native success entrypoint is {succ}; the task class{ext} must "
        "follow the actual framework lifecycle and policy consumer. "
        "Put metadata and any novel_relations in the schema submitted to "
        "validate_task_draft. Mechanical green does not discharge omitted "
        "clauses or untested feasibility claims. Reconcile these against "
        "the original request, then return {task_name, packet_path} selecting the exact "
        "code/schema checkpoint. Before stopping with an unresolved claim, use stash_draft "
        "with the latest code_path and full schema_path, then return its packet_path "
        "with decline:{reason,evidence,alternatives}. That pair remains pending outer "
        "validation; neither stash success nor a prior different pair's green certifies it. "
        "Never leave the latest schema only in scratch or return prose as code. "
        "A timeout or failed candidate does not establish physical impossibility."
    )
    # The descriptor's API block can state what the framework lacks, which tool
    # discovery cannot show. Fail-open: no block adds nothing.
    try:
        from robocommons.core.framework import active_framework, lifecycle_entrypoints
        _api = (active_framework().framework_api_block() or "").strip()
        _lifecycle = lifecycle_entrypoints()
        for old, new in (("_success", _lifecycle.get("success_entrypoint")),
                         ("_on_reset", _lifecycle.get("reset_entrypoint"))):
            if new and new != old:
                _api = re.sub(
                    rf"(?<![A-Za-z0-9_]){re.escape(old)}(?![A-Za-z0-9_])",
                    new, _api)
    except Exception:
        _api = ""
    # The 8k default fits RoboEval's 7.2k-char API block.
    _api_cap = int(_genv("AUTHOR_API_BLOCK_CHAR_CAP", "8000") or "8000")
    if _api and _api_cap and len(_api) > _api_cap:
        print(f"[authoring] framework_api_block SKIPPED: {len(_api)} chars > "
              f"AUTHOR_API_BLOCK_CHAR_CAP={_api_cap}", file=sys.stderr, flush=True)
        _api = ""
    if _api:
        base += "\n\n" + _api
    # Only paths here; signatures come from inspect_framework_module on demand.
    resources = native_resources(request.domain)
    base += ("\n\nNative source pointers (not capability or acceptance proof): "
             + json.dumps({k: v for k, v in resources.items() if k != "utility_modules"})
             + ". Vendor sources may be gitignored: Glob the exact root, then Read "
             "the relevant file and real caller; empty broad Grep is not absence.")
    _utility_modules_ = resources["utility_modules"]
    if _utility_modules_:
        _catalog = ("<native_utility_modules>\n"
                    + "\n".join(_utility_modules_)
                    + "\n</native_utility_modules>")
        base += "\n\n" + _catalog
    if request.modification and request.parent_proposal:
        base += (
            "\n\n=== MODIFICATION MODE ===\n"
            "You are revising an existing TaskProposal. The base task is "
            "in <parent_proposal>. The user's modification request is in "
            "<modification>. Intent: " + (request.intent or "TWEAK") + ".\n"
            "Honor the modification while preserving everything not "
            "explicitly changed.\n"
            "For a new asset class, use its source-backed import from asset_facts "
            "when supplied; otherwise inspect the native class and caller. Reuse "
            "the parent's module only if it actually exports that class."
        )
    return base


# No <budget:token_budget> tag: a turn-derived token budget would be wrong;
# the wall-time tag is the pacing signal.
def _build_user_prompt(request: AuthoringRequest, *, system_prompt: Optional[str] = None) -> str:
    # Task context goes in a normal message; as slash-command arguments Claude
    # would expand it into the skill a second time.
    parts: list[str] = []
    # --resume may keep the first system prompt, so current direction goes here.
    from robocommons.core.env import role_agents_enabled
    if role_agents_enabled():
        parts.append(
            "\nRequired native workflow: when writing free-form task construction or resolving "
            "an unknown native contract (deterministic compile_task_ir may run directly first), "
            "start Agent(subagent_type=framework-contract-researcher) early, before committing "
            "to hand-written construction choices. Give it the original task, "
            "current candidate/evidence paths, remaining budget, and one bounded question "
            "about the native construction, lifecycle and adjustable configuration pertinent "
            "to this task. Request actionable source paths/entrypoints, executable evidence "
            "where needed and an integration contract, not a general overview. Its "
            "resolving-native-contracts skill is natively preloaded. Reuse established evidence "
            "from a completed researcher for THIS task, or continue it when a premise changes; "
            "do not spawn another merely because the main session resumed. Read the completed "
            "report and integrate or reject its evidence before handoff; a background launch "
            "is not completion. The main session owns exact-candidate validation.")
    recovery = (request.extra or {}).get("recovery_context_root")
    if recovery:
        parts.append(
            f"Native resume was unavailable. Restore prior task evidence from {recovery}, "
            "including worknote.md and CHECKPOINT.md when present. Preserve established "
            "facts and rejected experiments, and rebuild process-local simulation scenes.")
    metadata = ((request.extra or {}).get("task_plan") or {}).get("metadata") or {}
    rules = {key: metadata[key] for key in ("constraints_nl", "domain_rules", "domain_rules_nl")
             if metadata.get(key)}
    if rules:
        parts.append("Declared domain constraints (preserve throughout authoring):\n"
                     + json.dumps(rules, ensure_ascii=False))
    owner_block = _phase_owner_block(request.prompt)
    if owner_block:
        parts.append(owner_block)
    # An author killed at the wall loses its draft, so state the wall up front.
    _wall_s = float(getattr(request, "subprocess_timeout_s", 0) or 0)
    if _wall_s > 0:
        _wall_text = (
            f"<budget:wall_seconds>{int(_wall_s)}</budget:wall_seconds>\n"
            f"HARD WALL: ~{int(_wall_s)}s for this author session. Read wall_remaining_s in tool "
            "results. Follow robocommons-task-authoring for the workflow and "
            "conditional delegation. Prepare the first draft with time for "
            "full validation and evidence-driven repair. Return the exact code/schema "
            "packet_path instead of re-emitting code. Independent review runs AFTER export with its "
            "own budget; do not launch it here. An unvalidated draft is "
            "incomplete, never accepted by timeout salvage. Preserve "
            "its complete code/schema pair using stash_draft before returning packet_path "
            "and measured uncertainty when time runs out; a budget "
            "limit is not physical infeasibility.")
        if (request.extra or {}).get("outer_completion_reserved") is True:
            _wall_text += (" The caller has already reserved final outer validation and export "
                           "outside this author wall; do not subtract that same reserve again. "
                           "In-session experiments still consume this clock; retain time to stash and return.")
        # Measured tool costs, so the session can budget its last validation.
        with suppress(Exception):
            from robocommons.core.tool_costs import tool_cost_stats
            # Prefer the domain's costs; heavy scenes can cost several times
            # the global median, so global fallbacks are labelled.
            _glob = tool_cost_stats()
            _buck = (tool_cost_stats(bucket=request.domain)
                     if request.domain else {})
            _tc = {_t: (_buck.get(_t) or _glob[_t],
                        "" if _t in _buck else " (global)")
                   for _t in set(_glob) | set(_buck)}
            _tc_parts = [
                f"{_t} {m:.0f}/{p:.0f}{_lbl}"
                for _t, ((m, p), _lbl) in sorted(
                    _tc.items(), key=lambda x: -x[1][0][1])
                if p >= 5.0][:4]
            if _tc_parts:
                _wall_text += (
                    "\nMeasured tool costs (median/p90 seconds): "
                    + ", ".join(_tc_parts)
                    + " — estimates, not cutoffs; use observed progress and "
                      "remaining wall time to reserve validation and return time.")
                _pm = (_buck.get("probe_predicate_scenarios")
                       or _glob.get("probe_predicate_scenarios"))
                _vm = (_buck.get("validate_task_draft")
                       or _glob.get("validate_task_draft"))
                if _pm and _vm and _vm[0] > 0:
                    _wall_text += (
                        f"\nprobe_predicate_scenarios (med {_pm[0]:.0f}s) "
                        f"costs ~{_pm[0] / _vm[0]:.1f}x a validate_task_draft "
                        f"(med {_vm[0]:.0f}s). Choose the narrower experiment "
                        "when useful; changed task bytes still require validation.")
        parts.append(_wall_text)
    parts.append(f"<task_prompt>\n{request.prompt}\n</task_prompt>")
    parts.append(f"<domain>{request.domain}</domain>")
    from robocommons.core.env import role_agents_enabled
    parts.append(f"<specialists_enabled>{str(role_agents_enabled()).lower()}"
                 "</specialists_enabled>")
    req_lines = _required_asset_lines(
        request.domain,
        (request.extra.get("task_plan") or {}).get("assets", ()),
    )
    if req_lines:
        parts.append("<asset_facts>\n" + "\n".join(req_lines) + "\n</asset_facts>")
    # Probe-verified relations learned from earlier tasks in this domain, if any.
    with suppress(Exception):
        from robocommons.bank.predicate_patterns import render_learned_predicates_block
        learned = render_learned_predicates_block(domain=request.domain)
        if learned:
            parts.append(learned)
    if request.parent_proposal:
        parts.append(
            f"<parent_proposal>\n{json.dumps(request.parent_proposal, indent=2)}\n"
            f"</parent_proposal>"
        )
    if request.modification:
        parts.append(f"<modification>\n{request.modification}\n</modification>")
    if request.intent:
        parts.append(f"<intent>{request.intent}</intent>")
    composed = "\n\n".join(parts)
    # Log the prompt size and warn when user + system + SKILL.md exceeds _prompt_cap.
    # Warn only, never truncate (a dropped line is a silent quality loss);
    # trim the injected blocks by hand instead.
    n_chars = len(composed)
    try:
        _sys_n = len(_build_system_prompt(request) if system_prompt is None else system_prompt)
    except Exception:
        _sys_n = 0
    try:
        _skill_n = len((Path(__file__).resolve().parents[2] / "skills"
                        / "robocommons-task-authoring" / "SKILL.md").read_text())
    except Exception:
        _skill_n = 0
    print(f"[authoring][claude_cli] user_prompt_chars={n_chars} "
          f"system_prompt_chars={_sys_n} skill_body_chars={_skill_n} "
          f"injected_total={n_chars + _sys_n + _skill_n}",
          file=sys.stderr, flush=True)
    _cap = _prompt_cap(_skill_n)
    if _cap > 0 and n_chars + _sys_n + _skill_n > _cap:
        _emit({
            "prompt_bloat_chars": n_chars + _sys_n + _skill_n,
            "cap": _cap,
            "warn": "assembled prompt (user + system + skill body) exceeds "
                    "AUTHOR_PROMPT_CHAR_CAP — review injected blocks "
                    "(reference recipe / learned predicates / asset facts) "
                    "and SKILL.md for bloat",
        })
    return composed


def _phase_owner_block(prompt: str) -> str:
    """Route observed failure to native repair guidance; the author chooses the probe."""
    m = re.search(r"<(previous_attempt_failure|diagnostic)>(.*?)</\1>",
                  prompt or "", re.S)
    if not m:
        return ""
    fail = m.group(2)
    from robocommons.authoring.claude.skill_stage_hook import validation_owner
    owner = validation_owner(fail)
    return (f'<phase_owner_skill name="{owner}">\n'
            "Activate Skill(repairing-validation-failures) unless already active. "
            f"Suggested: Skill({owner}). First localize the unsupported "
            "assumption; the reported phase alone does not establish its cause."
            "\n</phase_owner_skill>")


def _prompt_cap(skill_n: int) -> int:
    """Prompt-size warning threshold in chars: AUTHOR_PROMPT_CHAR_CAP plus the SKILL.md size.

    The 14000 default is the measured 8-13k user+system prompt plus headroom.
    Returns 0 (disabled) when the base cap is 0.
    """
    base = int(_genv("AUTHOR_PROMPT_CHAR_CAP", "14000") or "14000")
    return base + int(skill_n) if base > 0 else 0


import functools


def _required_asset_lines(domain: str, task_assets=()) -> list[str]:
    signature = tuple(sorted(
        json.dumps(asset, sort_keys=True, separators=(",", ":"), default=str)
        for asset in task_assets if isinstance(asset, dict)
    ))
    from robocommons.core.env import genv
    try:
        return list(_required_asset_lines_cached(domain, signature, genv("MANIFEST_PATH") or ""))
    except Exception:
        return []


@functools.lru_cache(maxsize=8)
def _required_asset_lines_cached(domain: str, task_assets: tuple[str, ...],
                                 manifest_path: str = "") -> tuple:
    """Cached ``_required_asset_lines_uncached``, keyed by the loaded manifest
    file too, so a second file with the same domain name is read afresh."""
    return tuple(_required_asset_lines_uncached(domain, task_assets, raise_on_error=True))


def _required_asset_lines_uncached(
    domain: str, task_assets: tuple[str, ...] = (), *, raise_on_error: bool = False,
) -> list[str]:
    """The ``REQUIRED`` import/construction lines from the domain's asset facts.

    One line per asset, scoped to ``task_assets`` when given. Returns [] when
    there is no manifest or on any error (unless ``raise_on_error=True``).
    """
    try:
        from robocommons.domains.hydration.context import render_asset_facts
        from robocommons.domains.manifest.loader import (
            load_manifest, resolve_manifest_path,
        )
        manifest_path = resolve_manifest_path(domain)
        if manifest_path is None:
            return []
        manifest = load_manifest(manifest_path)
        if task_assets:
            from robocommons.domains.manifest.schema import AssetSpec
            requested = [json.loads(row) for row in task_assets]
            by_cls = {asset.cls: asset for asset in manifest.assets}
            scoped = []
            for row in requested:
                cls = str(row.get("cls") or "")
                if not cls or cls in {asset.cls for asset in scoped}:
                    continue
                if cls in by_cls:
                    scoped.append(by_cls[cls])
                    continue
                props = row.get("properties") or {}
                role = str(row.get("role") or "prop")
                if role not in {"surface", "prop", "target_zone", "tool", "container"}:
                    role = "surface" if props.get("scene_fixture") else "prop"
                scoped.append(AssetSpec.model_validate({
                    "class": cls,
                    "role": role,
                    "count": int(row.get("count") or 1),
                    "variants": list(props.get("variants") or []),
                    "xml_path": props.get("xml_path"),
                    "body": props.get("body"),
                }))
            manifest = manifest.model_copy(update={"assets": scoped})
        facts = render_asset_facts(manifest)
        return [ln.strip() for ln in facts.splitlines() if "REQUIRED" in ln]
    except Exception:
        if raise_on_error:
            raise
        return []


# --json-schema makes the CLI return payload["structured_output"]. Deliberately
# permissive: author() only requires task_name and code.
_TASK_JSON_SCHEMA = json.dumps({
    "type": "object",
    "properties": {
        "task_name": {"type": "string"},
        "code": {"type": "string"},
        "code_path": {"type": "string"},
        "packet_path": {"type": "string", "description": "Exact immutable checkpoint returned by stash_draft or validate_task_draft; pending pairs receive outer validation."},
        "goal_state_code": {"type": "string"},
        # A decline keeps an unresolved claim out of code; it is not proof of infeasibility.
        "decline": {
            "type": "object",
            "properties": {
                "reason": {"type": "string"},
                "evidence": {"type": "string"},
                "alternatives": {"type": "string"},
            },
            "required": ["reason", "evidence", "alternatives"],
        },
    },
    "required": ["task_name"],
    "additionalProperties": True,
})


# ── Subprocess environment and the MCP server ────────────────────────────────


def _build_subprocess_env(token: Optional[str]) -> dict[str, str]:
    """The environment for the ``claude`` subprocess.

    Removes ANTHROPIC_API_KEY and ANTHROPIC_AUTH_TOKEN: the CLI ranks both
    above CLAUDE_CODE_OAUTH_TOKEN and would silently bill the API key instead
    of the subscription.
    """
    from robocommons.core.sandbox import framework_runtime_environment
    _, env = framework_runtime_environment()
    # These keys are for the host-side assessor, not the author's Bash tools.
    for key in ("GEMINI_API_KEY", "GOOGLE_API_KEY"):
        env.pop(key, None)
    purged = False
    if API_KEY_ENV in env:
        del env[API_KEY_ENV]
        purged = True
    if "ANTHROPIC_AUTH_TOKEN" in env:
        del env["ANTHROPIC_AUTH_TOKEN"]
        purged = True
    if token:
        env[OAUTH_TOKEN_ENV] = token
    if purged:
        _emit({"auth_precedence_purged": "yes", "var": "ANTHROPIC_API_KEY"})
    # Tool search would hide MCP tool descriptions the author relies on; the
    # ~25 mounted tools are below the range where tool selection degrades.
    env.setdefault("ENABLE_TOOL_SEARCH", "false")
    # Auto-memory could inject stale, unreviewed claims from other tasks.
    env["CLAUDE_CODE_DISABLE_AUTO_MEMORY"] = "1"
    # Default Bash timeout; the agent can request longer per command.
    env.setdefault("BASH_DEFAULT_TIMEOUT_MS", "15000")
    # Author Bash runs physics only; rendering belongs to the MCP worker.
    env["MUJOCO_GL"] = "disable"
    # Writable library caches outside the write-protected source tree.
    for key, leaf in (("NUMBA_CACHE_DIR", "numba"), ("MPLCONFIGDIR", "mpl"),
                      ("WARP_CACHE_PATH", "warp")):
        if key not in env:
            cache = Path(tempfile.gettempdir()) / "robocommons-native-cache" / leaf
            cache.mkdir(parents=True, exist_ok=True)
            env[key] = str(cache)
    set_runtime_env('REQUIRE_COORDINATOR_SKILL', "1", env)
    # Lean MCP tool set (no recursive author tools) and a 1h prompt cache so a
    # --resume repair round stays cached.
    set_runtime_env('MCP_HEADLESS_AUTHOR', genv('MCP_HEADLESS_AUTHOR', "1", environ=env), env)
    env.setdefault("ENABLE_PROMPT_CACHING_1H", "1")
    return env


def _thread_task_plan(
    env: dict[str, str], request_or_plan: AuthoringRequest | dict,
) -> None:
    """Give every Claude/MCP subprocess the same immutable task contract."""
    plan = (request_or_plan if isinstance(request_or_plan, dict)
            else (request_or_plan.extra or {}).get("task_plan"))
    if isinstance(plan, dict):
        set_runtime_env('AUTHOR_TASK_PLAN', json.dumps(
            plan, separators=(",", ":"), default=str), env)
    if not isinstance(request_or_plan, dict):
        set_runtime_env('MECHANICAL_GATE', "1" if _mechanical_gate(request_or_plan) else "0", env)


def _begin_task_if_contract_changed(session_id: str, plan) -> None:
    """Give a resumed session its own task evidence folder when the contract changes.

    A steer resumes its parent's session with a new plan (and task name). Without
    a boundary it would inherit the parent's task-plan.json, selected checkpoint and
    milestones, so the handoff could never match. Same-contract resumes, such as
    repair rounds, keep their folder. The parent's folder stays readable through
    previous-task.path, as for a new interactive task.
    """
    from robocommons.authoring.claude.session_context import begin_next_task, session_root
    from robocommons.core.task_runtime import contract_digest
    if not isinstance(plan, dict):
        return
    try:
        recorded = json.loads((session_root({"session_id": session_id}) / "task-plan.json").read_text())
    except (OSError, ValueError):
        return  # no contract recorded yet: this folder is the task's own
    # Compare as written to task-plan.json (_thread_task_plan's JSON form).
    current = json.loads(json.dumps(plan, separators=(",", ":"), default=str))
    if contract_digest(recorded) != contract_digest(current):
        begin_next_task(session_id)


def _mechanical_gate(request) -> bool:
    from robocommons.core.env import validation_gate_enabled
    return (request.extra or {}).get(
        "mechanical_gate", validation_gate_enabled("mechanical", True))


def _detect_keychain_credentials() -> bool:
    """True when Claude Code subscription credentials exist locally.

    Checks the macOS Keychain entry "Claude Code-credentials", else
    ``~/.claude/.credentials.json``. Presence only; never reads the credential.
    """
    import subprocess as _subprocess
    if sys.platform == "darwin":
        try:
            rc = _subprocess.run(
                ["security", "find-generic-password",
                 "-s", "Claude Code-credentials",
                 "-a", os.environ.get("USER", "")],
                capture_output=True, timeout=2.0,
            ).returncode
            return rc == 0
        except (FileNotFoundError, _subprocess.TimeoutExpired):
            return False
    creds_path = Path.home() / ".claude" / ".credentials.json"
    return creds_path.exists()


def _build_mcp_config_json(mcp_command: str) -> str:
    """The --mcp-config JSON for the active framework's stdio server.

    The server key must match the --allowedTools prefix (both use
    framework_name()), or every MCP tool is silently denied.
    """
    from robocommons.core.framework import framework_name
    server = framework_name()
    use_env_u = os.name == "posix" and "MUJOCO_GL" not in os.environ
    return json.dumps({
        "mcpServers": {
            server: {
                "type": "stdio",
                # Keep an explicit MUJOCO_GL, else unset it so the server
                # auto-selects instead of inheriting the author's "disable".
                "command": "env" if use_env_u else mcp_command,
                "args": ["-u", "MUJOCO_GL", mcp_command] if use_env_u else [],
                "env": {"MUJOCO_GL": os.environ["MUJOCO_GL"]} if "MUJOCO_GL" in os.environ else {},
            }
        }
    })


# _extract_final_json lives in robocommons.utils.extract.
from robocommons.utils.extract import extract_json_object as _extract_final_json


_PREFLIGHT_OK: set = set()


def _preflight_mcp_server(env: dict, *, repo_root) -> None:
    """Raise RuntimeError if the MCP server cannot start or serves another framework.

    Either failure would otherwise waste a whole session silently. Runs once
    per (interpreter, framework) pair per process.
    """
    import shutil as _shutil
    import subprocess as _sp
    key = (genv('MCP_PYTHON', "", environ=env), genv('FRAMEWORK', "", environ=env))
    if key in _PREFLIGHT_OK:
        return
    script = str(repo_root / MCP_SCRIPT_REL)
    if os.name == "posix" and _shutil.which("bash"):
        cmd = ["bash", script, "--health-check"]
    else:
        py = genv('MCP_PYTHON', "", environ=env) or sys.executable
        cmd = [py, "-m", "robocommons.tools.server", "--health-check"]
    try:
        out = _sp.run(cmd, env=env,
                      capture_output=True, text=True, timeout=60.0)
    except Exception as exc:
        raise RuntimeError(
            f"MCP preflight could not run {script}: {exc}") from exc
    if out.returncode != 0:
        raise RuntimeError(
            "MCP server preflight FAILED — the author session would mount no "
            f"tools (rc={out.returncode}). stderr tail: {out.stderr[-500:]}")
    diag = _extract_final_json(out.stdout) or {}
    _server_fw = str(diag.get("framework", ""))
    _want_fw = str(genv('FRAMEWORK', "", environ=env))
    if ":" in _want_fw:  # module:Class spec; compare by name
        try:
            from robocommons.core.framework import active_framework
            _want_fw = str(getattr(active_framework(), "name", "") or "")
        except Exception:
            _want_fw = ""
    if _want_fw and _server_fw and _server_fw != _want_fw:
        raise RuntimeError(
            f"MCP server preflight framework mismatch: server resolves "
            f"{_server_fw!r}, orchestrator expects {_want_fw!r} — "
            f"validate_task_draft would judge under the wrong framework.")
    _emit({"mcp_preflight": "ok", "tool_count": diag.get("tool_count"),
           "framework": _server_fw})
    _PREFLIGHT_OK.add(key)
