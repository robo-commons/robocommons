"""Code-author stage: sends a TaskPlan to the authoring provider, then runs the codegen gate.

The plan is serialized as JSON into an ``AuthoringRequest``; the provider's
own skill holds the authoring instructions. The returned code must pass
``run_g2_codegen_gate`` before it goes to validation.
"""
from __future__ import annotations

from contextlib import suppress
import json
from dataclasses import dataclass, field
from typing import Any, Dict, Optional

from robocommons.core.gates import run_g2_codegen_gate
from robocommons.core.compiler.task_plan import TaskPlan
from robocommons.authoring.stages.base import register_stage


@dataclass(frozen=True)
class CodeAuthorInputs:
    """Inputs for the code-author stage."""

    plan: TaskPlan
    provider: str = "claude_cli"
    """Authoring provider, resolved by ``build_authoring_agent``; ``claude_cli``
    is the built-in one."""
    max_turns: int = 25
    failure_context: str = ""
    """Exact validation evidence for the primary author to investigate and repair."""
    modification: str = ""
    """The user's steering request, e.g. "now swap one block per pile". Goes
    into the prompt as ``<modification>`` with the parent code."""
    parent_code: str = ""
    """Code of the version being modified, or of the failed candidate on a
    repair round. Goes into the prompt as ``<parent_code>`` so the new code
    keeps the working structure and changes only what is asked."""
    parent_code_path: str = ""
    """A file holding ``parent_code``. If the file still matches, the prompt
    cites its path and hash instead of inlining the code."""
    session_id: str = ""
    """Provider session id of the previous author round for this plan. When
    set, the adapter resumes that session (``claude --resume``) so a repair
    round keeps the earlier investigation."""
    session_dir: str = ""
    """Caller-owned artifact folder for durable compaction checkpoints."""
    subprocess_timeout_s: float = 0.0
    """Wall-clock limit for this author call, in seconds. ``0.0`` (default)
    uses the adapter's default. The orchestrator sets it from the remaining
    task budget so authoring and final acceptance share one deadline."""
    mechanical_gate: bool = True
    outer_completion_reserved: bool = False
    """The caller already reserved final validation outside the author wall."""


@dataclass(frozen=True)
class CodeAuthorOutput:
    """Result of the code-author stage."""

    ok: bool
    code: str = ""
    task_schema: Dict[str, Any] = field(default_factory=dict)
    g2_verdict: Dict[str, Any] = field(default_factory=dict)
    error: Optional[str] = None
    provider: str = ""
    cost_usd: float = 0.0
    candidate_handoff: Dict[str, Any] = field(default_factory=dict)
    """The checkpoint the author selected, as verified by the adapter. Not a
    validation verdict."""
    provider_metrics: Dict[str, Any] = field(default_factory=dict)
    """Native per-call usage and durations; observed API time may overlap tools."""
    session_id: str = ""
    ir_expressibility: Dict[str, Any] = field(default_factory=dict)
    """Deterministic verdict returned by the in-session ``compile_task_ir``
    call. Empty when the session did not call the compiler."""
    tool_calls: list = field(default_factory=list)
    asset_bindings: Dict[str, Any] = field(default_factory=dict)
    """Asset bindings from the session's last ``compile_task_ir`` call."""
    review: Dict[str, Any] = field(default_factory=dict)
    """The reviewer verdict from the provider's ``raw_output["review"]``,
    without ``tool_calls``. The author loop passes it to the bundle's review
    data. Empty when the provider returns none."""


@dataclass
class CodeAuthorStage:
    """Builds the prompt, calls the provider and runs ``run_g2_codegen_gate`` on the code."""

    provider_name: str = "subagent.code_author.adapter"
    inputs_type: type = CodeAuthorInputs
    outputs_type: type = CodeAuthorOutput
    tools_scoped: tuple = ()
    deterministic: bool = False

    async def run(self, inputs: CodeAuthorInputs) -> CodeAuthorOutput:
        from robocommons.authoring.factory import build_authoring_agent
        from robocommons.core.intake.authoring import AuthoringRequest

        agent = build_authoring_agent(provider=inputs.provider)
        prompt = self._build_prompt(
            inputs.plan, failure_context=inputs.failure_context,
            modification=inputs.modification, parent_code=inputs.parent_code,
            parent_code_path=inputs.parent_code_path,
        )
        request = AuthoringRequest(
            prompt=prompt,
            domain=inputs.plan.domain,
            max_turns=inputs.max_turns,
            session_id=inputs.session_id or None,
            subprocess_timeout_s=inputs.subprocess_timeout_s or None,
            extra={"task_plan": inputs.plan.to_dict(), "session_dir": inputs.session_dir,
                   "mechanical_gate": inputs.mechanical_gate,
                   "outer_completion_reserved": inputs.outer_completion_reserved},
        )
        result = await agent.author(request)
        compile_result = next(
            (row.get("result") for row in reversed(result.tool_calls or [])
             if isinstance(row, dict)
             and str(row.get("name") or "").endswith("compile_task_ir")
             and isinstance(row.get("result"), dict)),
            {},
        )
        ir_expressibility = dict(
            compile_result.get("ir_expressibility", {}) or {})
        compile_call = next(
            (row for row in reversed(result.tool_calls or [])
             if isinstance(row, dict)
             and str(row.get("name") or "").endswith("compile_task_ir")
             and isinstance(row.get("input"), dict)),
            {},
        )
        asset_bindings = dict(
            (compile_call.get("input") or {}).get("asset_bindings") or {})
        candidate = dict(
            code=result.code or "", task_schema=dict(result.task_schema or {}),
            provider=inputs.provider, cost_usd=result.cost_usd,
            candidate_handoff=dict(getattr(result, "candidate_handoff", {}) or {}),
            provider_metrics=dict((result.raw_output or {}).get("provider_metrics") or {}),
            session_id=result.session_id, ir_expressibility=ir_expressibility,
            asset_bindings=asset_bindings, tool_calls=list(result.tool_calls or []),
        )

        if not result.ok:
            return CodeAuthorOutput(
                ok=False, error=result.error or "provider returned ok=False",
                **candidate,
            )

        # Codegen gate: reject incomplete code, wrong lifecycle signatures or
        # dropped plan assets.
        from robocommons.core.compiler.task_plan import bind_authored_schema_to_plan
        try:
            gate_plan = TaskPlan.from_dict(bind_authored_schema_to_plan(
                dict(result.task_schema or {}), inputs.plan.to_dict()))
        except (TypeError, ValueError) as exc:
            return CodeAuthorOutput(ok=False, error=str(exc), **candidate)
        g2 = run_g2_codegen_gate(result.code or "", plan=gate_plan)
        if not g2.ok:
            return CodeAuthorOutput(
                ok=False,
                g2_verdict={
                    "ok": False, "reason": g2.reason, "remedy": g2.remedy,
                    "metadata": g2.metadata,
                },
                error=f"codegen gate: {g2.reason}",
                **candidate,
            )

        # Reviewer verdict for the bundle; tool_calls are dropped (already in the event stream).
        review_raw = dict(
            (result.raw_output or {}).get("review", {}) or {}
        )
        review_raw.pop("tool_calls", None)

        return CodeAuthorOutput(
            ok=True,
            g2_verdict={"ok": True, "metadata": g2.metadata},
            review=review_raw,
            **candidate,
        )

    def _build_prompt(
        self, plan: TaskPlan, *, failure_context: str = "",
        modification: str = "", parent_code: str = "",
        parent_code_path: str = "",
    ) -> str:
        """The author prompt: plan JSON plus optional modification, parent code and diagnostic.

        ``failure_context`` carries the previous attempt's failure on a replan.
        """
        plan_payload = plan.to_dict()
        if isinstance(plan_payload.get("metadata"), dict):
            plan_payload["metadata"] = {
                k: v for k, v in plan_payload["metadata"].items()
                if k not in {"domain_assets", "reference_corpus"}
            }
        parent_anchor = f"<parent_code>{parent_code}</parent_code>\n" if parent_code else ""
        if parent_code_path and parent_code:
            import hashlib
            from pathlib import Path
            path = Path(parent_code_path)
            with suppress(OSError):  # on a missing or stale file, keep the inline parent code
                if path.is_absolute() and path.read_text() == parent_code:
                    digest = hashlib.sha256(parent_code.encode()).hexdigest()
                    parent_anchor = (
                        f"<parent_candidate code_path={json.dumps(str(path))} sha256=\"{digest}\">\n"
                        "Exact prior candidate bytes; validation status is in the supplied evidence. Read as needed; edit a scratch copy. "
                        "This anchor remains available even if native session resume fails.\n"
                        "</parent_candidate>\n")
        return (
            "<authoring_request>\n" + json.dumps(plan_payload, default=str)
            + "\n</authoring_request>\n"
            "The literal intent is authoritative. Assets and goal bindings have "
            "not been selected for you. Own their interpretation using native "
            "source and measured evidence; the domain manifest is a resource "
            "catalog, not a per-task bill. Preserve its explicit constraints. "
            "Use robocommons-task-authoring to choose the unresolved question and "
            "its smallest discriminating experiment. Compiler/bootstrap and "
            "native free-form authoring are both available; choose by evidence. "
            "Submit your complete TaskPlan schema to validate_task_draft. "
            "Return task_name and packet_path selecting that exact code/schema checkpoint. "
            "If unresolved, include decline with a pending checkpoint for outer validation; "
            "a checkpoint is not acceptance. Mechanical green is not permission to omit "
            "a requested clause. "
            "If enabled, independent review follows export on a separate deadline; "
            "do not launch it here or put JSON metadata inside code.\n"
            + (f"<modification>{modification}</modification>\n" if modification else "")
            + parent_anchor
            + (f"<diagnostic>{failure_context}</diagnostic>\n" if failure_context else "")
        )


def _make(**_kw: Any) -> CodeAuthorStage:
    return CodeAuthorStage()


register_stage("code_author", "adapter", _make)


__all__ = ["CodeAuthorInputs", "CodeAuthorOutput", "CodeAuthorStage"]


# Old name, kept for existing imports.
CodeAuthorSubagent = CodeAuthorStage
__all__ += ['CodeAuthorSubagent']
