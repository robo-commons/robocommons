"""MCP slash-command prompts.

Each prompt is a message template that the MCP client (e.g. Claude Code) fills
in when the user types ``/<name>``; the message tells the assistant which tools
to call or resources to read. Nine commands:

  /new-task <prompt>          → propose_schema for review, then author_task
  /modify-task <prompt>       → modify_task (recall_original_intent first if needed)
  /show-failure               → latest validation_passed=False event in the session
  /show-snapshot [task]       → most recent FINAL_*.png in the session's snapshots
  /recall-original            → recall_original_intent()
  /fork-session <branch>      → fork the session into a named branch
  /resume-session <id>        → reload a session from <scheme>://session/<id>
  /list-domains               → <scheme>://domains/
  /show-assets [domain]       → <scheme>://assets/<domain>

``<scheme>`` is the active framework's ``uri_scheme``, as in resources.py.
"""
from __future__ import annotations

from contextlib import suppress
import json
from typing import Optional

import mcp.types as mt


def _scheme() -> str:
    """The active framework's resource URI scheme (as in resources.py); default "robocommons"."""
    try:
        from robocommons.core.framework import active_framework
        return str(getattr(active_framework(), "uri_scheme", "robocommons"))
    except Exception:
        return "robocommons"


from mcp.server import Server


def _emit(marker: str, payload: dict) -> None:
    # JSON-encode dict/list values so telemetry stays grep-able.
    from robocommons.core.session.telemetry import emit as _telemetry_emit
    coerced = {
        k: json.dumps(v, default=str, sort_keys=True) if isinstance(v, (dict, list)) else v
        for k, v in payload.items()
    }
    _telemetry_emit(marker, coerced)


# ---------------------------------------------------------------------------
# Prompt definitions
# ---------------------------------------------------------------------------


def _domain_hint() -> str:
    """Domain choices for the prompt argument, read from the manifests on disk."""
    with suppress(Exception):
        from pathlib import Path
        root = Path(__file__).resolve().parents[1] / "domains"
        names = sorted(p.parent.name for p in root.glob("*/manifest.yaml"))
        if names:
            return f"Domain ({' | '.join(names)}). Default: blocks"
    return "Domain name. Default: blocks"


def _prompt_specs() -> list[mt.Prompt]:
    from robocommons.core.framework import framework_name
    return [
        mt.Prompt(
            name="new-task",
            description=(
                "Author a new task from a natural-language description, human in "
                "the loop: propose_schema for review, iterate on edits, then "
                "author_task to generate + validate via the orchestrator."
            ),
            arguments=[
                mt.PromptArgument(
                    name="prompt",
                    description="Natural-language task description, e.g., 'sort blocks by color'",
                    required=True,
                ),
                mt.PromptArgument(
                    name="domain",
                    description=_domain_hint(),
                    required=False,
                ),
            ],
        ),
        mt.Prompt(
            name="modify-task",
            description=(
                "Apply a natural-language modification to the current task via "
                "modify_task (carries lineage + re-validates). Implicit "
                "references like 'first task' resolve to Session.original_proposal."
            ),
            arguments=[
                mt.PromptArgument(
                    name="prompt",
                    description="Modification, e.g., 'add a block' or 'change color to red'",
                    required=True,
                ),
                mt.PromptArgument(
                    name="domain",
                    description=_domain_hint(),
                    required=False,
                ),
            ],
        ),
        mt.Prompt(
            name="show-failure",
            description="Show the latest validation failure with diagnostics + snapshot.",
            arguments=[],
        ),
        mt.Prompt(
            name="show-snapshot",
            description="Render the latest scene snapshot for the current task.",
            arguments=[
                mt.PromptArgument(
                    name="task_name",
                    description="Optional — defaults to current task.",
                    required=False,
                ),
            ],
        ),
        mt.Prompt(
            name="recall-original",
            description=(
                "Recall the immutable original task proposal. Useful for "
                "resolving 'first task' references."
            ),
            arguments=[],
        ),
        mt.Prompt(
            name="fork-session",
            description=(
                "Branch the current session for parallel exploration. The fork "
                "inherits original_proposal but has its own event stream."
            ),
            arguments=[
                mt.PromptArgument(
                    name="branch_name",
                    description="Human-readable branch name, e.g., 'color-experiment'",
                    required=True,
                ),
            ],
        ),
        mt.Prompt(
            name="resume-session",
            description=(
                f"Reconstruct a prior session from ~/.{framework_name()}/sessions/<id>/ — "
                "events.jsonl is replayed, original_proposal + modification_history "
                "are reloaded."
            ),
            arguments=[
                mt.PromptArgument(
                    name="session_id",
                    description="Session id (sess_<8-hex>_<unix>)",
                    required=True,
                ),
            ],
        ),
        mt.Prompt(
            name="list-domains",
            description="List all registered domains.",
            arguments=[],
        ),
        mt.Prompt(
            name="show-assets",
            description="Show assets registered in a domain.",
            arguments=[
                mt.PromptArgument(
                    name="domain",
                    description=_domain_hint(),
                    required=False,
                ),
            ],
        ),
    ]


# ---------------------------------------------------------------------------
# Prompt → message bundle materialization
# ---------------------------------------------------------------------------


def _msg(role: str, text: str) -> mt.PromptMessage:
    return mt.PromptMessage(
        role=role,
        content=mt.TextContent(type="text", text=text),
    )


def _materialize(name: str, args: dict) -> list[mt.PromptMessage]:
    """Render one prompt's template into messages telling the assistant which tools to call."""
    if name == "new-task":
        prompt = args.get("prompt", "")
        domain = args.get("domain", "blocks")
        return [_msg("user", (
            f"Author a new task WITH the human in the loop: {prompt}\n\n"
            f"Domain: {domain}\n\n"
            f"This is a multi-turn review loop — the human approves each step in "
            f"chat. Drive the orchestrator via the authoring tools; do NOT "
            f"hand-write task code.\n"
            f"1. Call propose_schema(domain={domain!r}, prompt={prompt!r}) and "
            f"show the returned schema (intent, language_instruction, assets, "
            f"predicates, goal_state) to the human. This does NOT generate code.\n"
            f"2. If the human asks to change something (e.g. 'change the language "
            f"instruction to ...', 'start partially solved'), re-call "
            f"propose_schema with the edit appended to the prompt as "
            f"'\\n\\nRevision: <edit>' and show the revised schema. Loop until "
            f"they approve.\n"
            f"3. On approval, call author_task(domain={domain!r}, prompt=<the "
            f"approved description>) to generate + validate. Report ok, "
            f"alignment_score, the validation verdict, and bundle_dir.\n"
            f"4. Ask the human: modify this task (modify_task) or start a new one "
            f"(propose_schema)?"
        ))]
    if name == "modify-task":
        prompt = args.get("prompt", "")
        domain = args.get("domain", "blocks")
        return [_msg("user", (
            f"Modify the current task WITH the human in the loop: {prompt}\n\n"
            f"Domain: {domain}\n\n"
            f"1. If the prompt references the 'first task' or 'original', call "
            f"recall_original_intent() first.\n"
            f"2. Call modify_task(domain={domain!r}, modification={prompt!r}, "
            f"parent_run_id=<the run_id author_task returned, or '' for the most "
            f"recent>). This carries lineage and re-validates — do NOT hand-edit "
            f"the code.\n"
            f"3. Report ok, alignment_score, the validation verdict, and any "
            f"failure diagnostics.\n"
            f"4. Ask the human: modify again (modify_task) or start a new task "
            f"(propose_schema)?"
        ))]
    if name == "show-failure":
        return [_msg("user",
            f"Show the latest validation failure. Read the most recent session "
            f"via {_scheme()}://session/<latest_id> and find the latest event "
            f"with validation_passed=False. Render its diagnostics + snapshot."
        )]
    if name == "show-snapshot":
        task_name = args.get("task_name", "")
        body = "Render the snapshot for"
        if task_name:
            body += f" task {task_name}"
        else:
            body += " the current task"
        body += (
            f". Read the session's snapshots/ directory via {_scheme()}://session/<id>, "
            f"find the most recent FINAL_*.png, and surface it as ImageContent."
        )
        return [_msg("user", body)]
    if name == "recall-original":
        return [_msg("user", (
            "Recall the original task proposal. Call recall_original_intent() "
            "and surface the result. The original_proposal is IMMUTABLE — it "
            "survives every modification."
        ))]
    if name == "fork-session":
        branch = args.get("branch_name", "")
        return [_msg("user", (
            f"Fork the current session into a new branch named {branch!r}. "
            f"The fork inherits original_proposal but starts a fresh event "
            f"stream. Use /resume-session to switch between branches."
        ))]
    if name == "resume-session":
        sid = args.get("session_id", "")
        return [_msg("user", (
            f"Resume session {sid!r}. Read {_scheme()}://session/{sid} to "
            f"reconstruct: original_proposal, modification_history, latest "
            f"task code. Report current_version + latest validation status."
        ))]
    if name == "list-domains":
        return [_msg("user", (
            f"List all registered domains. Read {_scheme()}://domains/ and report "
            f"the domain names + how many assets each has registered."
        ))]
    if name == "show-assets":
        domain = args.get("domain", "blocks")
        return [_msg("user", (
            f"Show registered assets for domain {domain!r}. Read "
            f"{_scheme()}://assets/{domain} and report each asset's name, "
            f"capabilities, affordance_sites, and dimensions."
        ))]
    # Unknown prompt name
    return [_msg("user", f"Unknown slash command {name!r}. See /list-domains for help.")]


# ---------------------------------------------------------------------------
# Registration on an MCP Server
# ---------------------------------------------------------------------------


def register_prompts(server: Server) -> Server:
    """Attach @server.list_prompts + @server.get_prompt handlers."""

    @server.list_prompts()
    async def _list_prompts() -> list[mt.Prompt]:
        prompts = _prompt_specs()
        _emit("mcp", {"prompts_list": "yes", "count": len(prompts)})
        return prompts

    @server.get_prompt()
    async def _get_prompt(name: str, arguments: Optional[dict] = None) -> mt.GetPromptResult:
        args = arguments or {}
        _emit("mcp", {"prompt_invoked": name, "arg_keys": sorted(args.keys())})
        messages = _materialize(name, args)
        return mt.GetPromptResult(
            description=f"Invocation of /{name}",
            messages=messages,
        )

    return server


__all__ = ["register_prompts"]
