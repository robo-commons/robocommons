"""Run the /framework-onboarding skill in one ``claude -p`` session.

``cli.author`` launches it while ``auto_register.onboarding_gaps`` reports
gaps: the gate decides when, the skill decides how. Writes are limited by
permissions, not by the prompt: the working directory is the domain directory
(the sandbox's default Bash write scope), and file edits are pre-approved only
there and in temp directories. No MCP servers and no hooks: there is no task
yet, only a framework.
"""
from __future__ import annotations

from robocommons.core.env import state_dir

from robocommons.core.env import clear_runtime_env, set_runtime_env

import json
import os
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Optional

from robocommons.core.env import genv, repo_root, state_root  # noqa: F401  (agent-visible re-export)
from robocommons.utils.process import kill_process_tree

ONBOARDING_TIMEOUT_S = float(genv("ONBOARDING_TIMEOUT_S", "3600"))
_TOOLS = "Read,Grep,Glob,Bash,Write,Edit,Skill,Agent,TaskStop"
_SCHEMA = json.dumps({
    "type": "object",
    "properties": {
        "status": {"enum": ["onboarded", "declined"]},
        "summary": {"type": "string"},
        "declined_members": {"type": "array", "items": {"type": "string"}},
    },
    "required": ["status", "summary"],
})


def _both(*paths) -> list[str]:
    """Literal and resolved forms: an allow rule must match both (macOS /tmp)."""
    return list(dict.fromkeys(
        str(q) for p in paths for q in (Path(p).absolute(), Path(p).resolve())))


def _git_common_dir(root: Path) -> Path:
    """A linked worktree's shared .git, which the sandbox otherwise lets Bash write."""
    dot = root / ".git"
    if dot.is_file():  # "gitdir: <common>/worktrees/<name>"
        return (root / dot.read_text().split("gitdir:", 1)[1].strip()).resolve().parents[1]
    return dot


def build_onboarding_command(manifest: Path, gaps: list[str], *, claude: str,
                             model: str, effort: str,
                             resume: Optional[str] = None) -> tuple[list[str], str]:
    """(argv, prompt) for one onboarding round. Pure, so the scope is testable."""
    domain_dir, root = manifest.parent.resolve(), repo_root().resolve()
    tmps = _both("/tmp", tempfile.gettempdir())
    edits = _both(manifest.parent) + tmps
    # cwd (= domain_dir) is the sandbox's default Bash write scope; the crawl's
    # construction ledger lives under the state root.
    settings = {
        "disableAllHooks": True,
        "sandbox": {"enabled": True, "failIfUnavailable": True,
                    "allowUnsandboxedCommands": False,
                    "filesystem": {
                        "allowWrite": tmps + [str(state_dir().resolve())],
                        "denyWrite": [str(_git_common_dir(root))]}},
    }
    argv = [claude, "-p", "--output-format", "stream-json", "--verbose",
            "--json-schema", _SCHEMA,
            "--strict-mcp-config", "--mcp-config", '{"mcpServers":{}}',
            "--tools", _TOOLS,
            "--allowedTools", ",".join(
                [t for t in _TOOLS.split(",") if t not in ("Write", "Edit")]
                + [f"Edit(/{p}/**)" for p in edits]),
            # Anything not pre-approved above is denied, never prompted.
            "--permission-mode", "dontAsk",
            "--setting-sources", "project"]
    if not domain_dir.is_relative_to(root):
        # Skills load from cwd's parents up to the repo root; an out-of-tree
        # domain needs the checkout added, which would also make it writable.
        argv += ["--add-dir", str(root)]
        settings["sandbox"]["filesystem"]["denyWrite"].append(str(root))
    argv += ["--settings", json.dumps(settings, separators=(",", ":")),
             "--model", model]
    if effort:
        argv += ["--effort", effort]
    gate = "\n".join(f"- {g}" for g in gaps)
    if resume:
        argv += ["--resume", resume]
        prompt = ("The onboarding gate is still red:\n" + gate + "\n\nContinue the "
                  "framework-onboarding checklist at Step 3 and re-run the Step 4 gate.")
    else:
        prompt = (f"/framework-onboarding {manifest}\n\nGate report "
                  f"(python -m robocommons.frameworks.onboarding.auto_register {manifest}):\n{gate}")
    return argv, prompt


def run_onboarding_session(manifest: Path, gaps: list[str], *,
                           resume: Optional[str] = None) -> dict:
    """Run one round; return {status, summary, declined_members, session_id, cost_usd, transcript}.

    ``status`` is the agent's ``onboarded`` or ``declined``, or ``timeout`` or
    ``error`` when it returned no structured report."""
    from robocommons.authoring.claude.agent import DEFAULT_EFFORT, DEFAULT_MODEL, _build_subprocess_env
    import shutil

    manifest = Path(manifest).absolute()
    claude = shutil.which("claude")
    if not claude:
        raise RuntimeError("framework onboarding needs the claude CLI on PATH")
    argv, prompt = build_onboarding_command(
        manifest, gaps, claude=claude, model=DEFAULT_MODEL, effort=DEFAULT_EFFORT,
        resume=resume)
    env = _build_subprocess_env(os.environ.get("CLAUDE_CODE_OAUTH_TOKEN"))
    clear_runtime_env('REQUIRE_COORDINATOR_SKILL', env)  # authoring-stage contract
    clear_runtime_env('MCP_HEADLESS_AUTHOR', env)
    set_runtime_env('MCP_PYTHON', sys.executable, env)  # the framework's interpreter
    env["PYTHONPATH"] = os.pathsep.join(
        [str(repo_root())] + [p for p in env.get("PYTHONPATH", "").split(os.pathsep) if p])
    log_dir = state_dir() / "onboarding" / manifest.parent.name
    log_dir.mkdir(parents=True, exist_ok=True)
    transcript = log_dir / f"{time.strftime('%Y%m%d_%H%M%S')}.jsonl"
    print(f"[onboarding] launching /framework-onboarding for {manifest.parent.name} "
          f"(transcript {transcript})", file=sys.stderr, flush=True)
    proc = subprocess.Popen(argv, cwd=manifest.parent, env=env, text=True,
                            stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                            stderr=subprocess.PIPE, start_new_session=True)
    timed_out = False
    try:
        out, err = proc.communicate(prompt, timeout=ONBOARDING_TIMEOUT_S)
    except subprocess.TimeoutExpired:
        timed_out = True
        kill_process_tree(proc.pid)
        out, err = proc.communicate()
    transcript.write_text(out)
    transcript.with_suffix(".stderr").write_text(err)
    final = {}
    for line in out.splitlines():
        try:
            row = json.loads(line)
        except ValueError:
            continue
        if isinstance(row, dict) and row.get("type") == "result":
            final = row
    report = final.get("structured_output") or {}
    return {"status": report.get("status") or ("timeout" if timed_out else "error"),
            "summary": report.get("summary") or str(final.get("result") or err)[-2000:],
            "declined_members": report.get("declined_members") or [],
            "session_id": final.get("session_id"),
            "cost_usd": final.get("total_cost_usd"),
            "transcript": str(transcript)}
