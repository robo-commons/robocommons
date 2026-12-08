"""Human-in-the-loop review gates for interactive authoring.

A gate shows the user the task's current state and returns a decision:
approve, modify named fields, reject, or fork a prior version.
:class:`GateName` defines four gates:

  G1_PRE_AUTHOR     — review the task plan before any code is written
  G2_POST_AUTHOR    — review the generated schema and code
  G3_POST_VALIDATE  — review validation results and snapshots
  G4_POST_COMMIT    — after commit: steer, start a new task, or finish

The CLI loop (``robocommons/cli/hitl_loop.py``) runs G1_PRE_AUTHOR and
G4_POST_COMMIT; the other two are defined but not run. :class:`MultiGateRouter`
only presents a gate and logs the decision; the caller runs authoring,
validation and commit. :data:`FIELD_DEPENDENCY_MAP` says which stages an
edit to a plan field re-runs.

:class:`GateTransport` is the user-facing side (:class:`StdinGateTransport`
for the CLI). Claude Code sessions steer through the authoring tools in
``robocommons/tools/authoring_tools.py`` instead.

Each decision prints ``[hitl] gate=<GateName> outcome=<GateOutcome> id=<sid>``
to stderr.
"""
from __future__ import annotations

from contextlib import suppress
import dataclasses
import enum
import json
import logging
import time
import uuid
from typing import Any, Dict, List, Optional, Protocol

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Gate identity + outcomes
# ---------------------------------------------------------------------------


class GateName(str, enum.Enum):
    G1_PRE_AUTHOR = "G1_PRE_AUTHOR"
    G2_POST_AUTHOR = "G2_POST_AUTHOR"
    G3_POST_VALIDATE = "G3_POST_VALIDATE"
    G4_POST_COMMIT = "G4_POST_COMMIT"


class GateOutcome(str, enum.Enum):
    """User decision at a gate.

    APPROVED  : continue to the next gate or commit
    MODIFIED  : re-author what the edit affects (see modified_fields)
    REJECTED  : abandon this task version
    FORKED    : at G4_POST_COMMIT, branch from a prior version (see fork_parent_id)
    """

    APPROVED = "approved"
    MODIFIED = "modified"
    REJECTED = "rejected"
    FORKED = "forked"


# ---------------------------------------------------------------------------
# Request / response packets
# ---------------------------------------------------------------------------


@dataclasses.dataclass
class GateRequest:
    """What the gate shows the user."""

    gate: GateName
    session_id: str
    task_version_id: str = ""
    proposal: Optional[Dict[str, Any]] = None
    code: Optional[str] = None
    snapshot_paths: List[str] = dataclasses.field(default_factory=list)
    validation_summary: Optional[Dict[str, Any]] = None
    alignment_score: Optional[float] = None
    prior_versions: List[Dict[str, Any]] = dataclasses.field(default_factory=list)
    notes: str = ""


@dataclasses.dataclass
class GateResponse:
    """The user's decision."""

    outcome: GateOutcome
    modified_fields: Dict[str, Any] = dataclasses.field(default_factory=dict)
    fork_parent_id: Optional[str] = None
    free_text: str = ""


class PlanGateStop(Exception):
    """Stops an authoring turn at the plan gate, before code is written.

    Raised by the plan approver the HITL driver installs on the orchestrator
    (``_plan_gate``). It unwinds through ``_author_inner``, which calls the
    approver after manifest expansion and before the code author, so no
    bundle is written for an unapproved plan. ``response`` carries the
    user's GateResponse so the driver can act on a MODIFIED or REJECTED
    decision."""

    def __init__(self, response: "GateResponse") -> None:
        super().__init__(f"plan gate stopped: {response.outcome.value}")
        self.response = response


# ---------------------------------------------------------------------------
# Transport — abstract user-input surface
# ---------------------------------------------------------------------------


class GateTransport(Protocol):
    """How a gate talks to the user (e.g. ``StdinGateTransport`` for the CLI)."""

    def present(self, req: GateRequest) -> None:
        """Show the gate context to the user (render proposal, snapshot, etc)."""

    def prompt(self, req: GateRequest) -> GateResponse:
        """Block until the user decides; return their structured response."""

    def announce(self, message: str) -> None:
        """Show a one-line status message."""


# ---------------------------------------------------------------------------
# Field dependency map: which stages an edit re-runs
# ---------------------------------------------------------------------------


# Stages to re-run when a ``TaskPlan.to_dict()`` field changes. An empty set
# means the change lives only in the schema; an unknown key re-runs everything.
FIELD_DEPENDENCY_MAP: Dict[str, frozenset[str]] = {
    # Label-only edits: no new code
    "task_name":                  frozenset(),
    "intent":                     frozenset({"alignment_review"}),
    "language_instruction":       frozenset({"alignment_review"}),
    # Edits that need new code and re-validation
    "assets":                     frozenset({"codegen", "phase1_4", "phase5", "phase6"}),
    "predicates":                 frozenset({"codegen", "phase5"}),
    "goal_state":                 frozenset({"codegen", "phase5"}),
    "invariant_predicates":       frozenset({"codegen", "phase5", "phase6"}),
    # No codegen, so the HITL driver applies these to the plan directly.
    "initial_state.subgoals_satisfied": frozenset({"phase6"}),
    "initial_state.description":  frozenset({"phase6"}),
    # Same code on another measured surface; the binder still checks placeability.
    "workspace_binding":          frozenset({"phase1_4", "phase5", "phase6"}),
}


def stages_affected(modified_fields: Dict[str, Any]) -> frozenset[str]:
    """Union of downstream stages affected by all named fields.

    Any field not in :data:`FIELD_DEPENDENCY_MAP` returns every stage that
    appears in the map.
    """
    EVERYTHING = frozenset({"codegen", "phase1_4", "phase5", "phase6", "alignment_review"})
    acc: frozenset[str] = frozenset()
    for field in modified_fields:
        if field in FIELD_DEPENDENCY_MAP:
            acc = acc | FIELD_DEPENDENCY_MAP[field]
        else:
            return EVERYTHING
    return acc


# ---------------------------------------------------------------------------
# Telemetry
# ---------------------------------------------------------------------------


def _emit(line: str) -> None:
    from robocommons.core.session.telemetry import emit_raw as _telemetry_emit_raw
    _telemetry_emit_raw(line)


def _short_id() -> str:
    return uuid.uuid4().hex[:8]


# ---------------------------------------------------------------------------
# StdinGateTransport — default CLI implementation
# ---------------------------------------------------------------------------


# Titles shown to the user in place of the GateName values.
_GATE_TITLE = {
    "G1_PRE_AUTHOR": "Review the task plan before it is built  (step 1 of 2)",
    "G4_POST_COMMIT": "Task built & validated — approve, steer, or start over  (step 2 of 2)",
}


def _fmt_assets(assets) -> str:
    """One-line human summary of the scene assets from TaskPlan ``assets``."""
    parts = []
    for a in assets or []:
        if not isinstance(a, dict):
            continue
        cls = a.get("cls") or a.get("class") or "?"
        cnt = int(a.get("count") or 1)
        props = a.get("properties") or {}
        detail = ""
        for k in ("color", "colors", "labels", "letters", "variants"):
            v = props.get(k)
            if isinstance(v, (list, tuple)) and v:
                detail = f" ({', '.join(map(str, v))})"
                break
        tag = f"{cnt}× {cls}{detail}" if cnt != 1 else f"{cls}{detail}"
        role = a.get("role") or ""
        if role and role not in ("prop", ""):
            tag += f" [{role}]"
        parts.append(tag)
    return " · ".join(parts) or "(none)"


def _subgoal_labels(proposal) -> list:
    """Human labels for each goal predicate — the steps that can be pre-done."""
    out = []
    for i, p in enumerate(proposal.get("predicates") or []):
        if isinstance(p, dict):
            out.append(p.get("goal_invariant") or p.get("name") or f"step {i}")
    return out


def _fmt_goal(proposal) -> str:
    labels = _subgoal_labels(proposal)
    if labels:
        return " · ".join(labels)
    gs = proposal.get("goal_state") or {}
    invs = gs.get("invariants") or []
    if invs:
        return " · ".join(map(str, invs))
    return gs.get("description") or "(goal not specified)"


_INIT_REL_WORDS = {"on_surface": "on", "inside": "in",
                   "stacked_on": "stacked on", "beside": "beside"}


def _fmt_initial(proposal) -> str:
    isp = proposal.get("initial_state") or {}
    sat = [k for k in (isp.get("subgoals_satisfied") or []) if isinstance(k, int)]
    labels = _subgoal_labels(proposal)
    bits = []
    # Show the decoded initial arrangement so the user can veto it at plan review.
    for d in (proposal.get("metadata") or {}).get("init_decls") or ():
        if not isinstance(d, dict):
            continue
        p = d.get("params") or {}
        subj = p.get("props") or p.get("prop") or p.get("top") or ""
        if isinstance(subj, (list, tuple)):
            subj = ", ".join(map(str, subj))
        obj = (p.get("surface") or p.get("container") or p.get("bottom")
               or p.get("reference") or "")
        if subj and obj:
            rel = _INIT_REL_WORDS.get(str(d.get("kind")), str(d.get("kind")))
            bits.append(f"{subj} {rel} {obj}")
    if sat:
        done = ", ".join(labels[k] for k in sat if 0 <= k < len(labels))
        bits.append(f"pre-completed: {done or sat}")
    if bits:
        return " · ".join(bits)
    return "scattered, nothing pre-done (fully randomized)"


def _plan_fields(proposal) -> list:
    """The five human-facing fields as (num, label, value) — the gate view."""
    instr = (proposal.get("language_instruction")
             or proposal.get("intent") or "(none)")
    meta = proposal.get("metadata") or {}
    wb = meta.get("workspace_binding") or {}
    ws = (wb.get("label") or wb.get("ref") or wb.get("body")
          or "(automatic binding)")
    assets, goal, initial = (_fmt_assets(proposal.get("assets")), _fmt_goal(proposal),
                             _fmt_initial(proposal))
    if meta.get("authoring_mode") == "session":
        # Before codegen the session author has not chosen these yet; show the
        # domain's available manifest assets instead of an empty list.
        if not proposal.get("assets"):
            dom_assets = meta.get("domain_assets") or []
            if dom_assets:
                assets = f"(manifest pool: {_fmt_assets(dom_assets)})"
            else:
                assets = "(the author picks from the domain's assets)"
        if not proposal.get("predicates"):
            goal = "(the author derives it from your request)"
        if not (meta.get("init_decls") or (proposal.get("initial_state") or {})
                .get("subgoals_satisfied")):
            initial = "(the author derives it from your request)"
    return [
        ("1", "Robot instruction", str(instr)),
        ("2", "Assets", assets),
        ("3", "Goal", goal),
        ("4", "Initial state", initial),
        ("5", "Workspace", str(ws)),
    ]


def _emit_block(lines: list) -> None:
    """Print the gate view, in a Rich panel when Rich is available."""
    body = "\n".join(lines)
    with suppress(Exception):
        from rich.console import Console
        from rich.panel import Panel
        Console().print(Panel.fit(body, border_style="cyan"))
        return
    print(body, flush=True)


class StdinGateTransport:
    """Default CLI gate transport. Renders to stdout, reads from stdin."""

    def present(self, req: GateRequest) -> None:
        p = req.proposal or {}
        title = _GATE_TITLE.get(req.gate.value, req.gate.value)
        # Never title a failed build "built & validated".
        if (isinstance(req.validation_summary, dict)
                and req.validation_summary.get("ok") is False):
            title = ("Task FAILED validation — steer (MODIFY <change>) or "
                     "start over (REJECT <new task>)  (step 2 of 2)")
        lines = [f"=== {title} ==="]
        name = p.get("task_name") or p.get("name")
        if name:
            lines.append(str(name))
        # Prefer the measured label; raw surface names can be hashes.
        wb = (p.get("metadata") or {}).get("workspace_binding") or {}
        if wb.get("label"):
            lines.append(f"workspace: {wb['label']}")
        elif wb.get("body"):
            kind = ("interior floor of" if wb.get("kind") == "interior_floor"
                    else "top of")
            lines.append(f"workspace: {kind} {wb['body']}")
        if p:
            lines.append("")
            for num, label, val in _plan_fields(p):
                lines.append(f"  [{num}] {label:<18} {val}")
        _emit_block(lines)
        if req.validation_summary is not None:
            ok = req.validation_summary.get("ok")
            failed = req.validation_summary.get("stage_failed")
            print(f"  validation: {'PASSED' if ok else 'FAILED'}"
                  + (f" (at {failed})" if not ok and failed else ""), flush=True)
            err = req.validation_summary.get("error")
            if not ok and err:
                print(f"  error: {err}", flush=True)
        # alignment_score rates code quality, not intent match. Whether the
        # intent was verified depends on how the goal was built: compiled from
        # the decoded intent ("measured") or authored free-form.
        _iv = None
        if isinstance(req.validation_summary, dict):
            _iv = (req.validation_summary.get("validator") or {}).get(
                "intent_validation")
        _cq = (f" · code quality {req.alignment_score}"
               if req.alignment_score is not None else "")
        if _iv == "measured":
            print(f"  intent: measured-validated ✓{_cq}", flush=True)
        elif _iv == "authored_unvalidated":
            # The fix is a predicate over sim state, not visual review: renders
            # are unreliable under occlusion and viewpoint.
            print("  intent: NOT deterministically verified — free-form goal "
                  f"(no privileged-state predicate checks the intent){_cq}",
                  flush=True)
        elif req.alignment_score is not None:
            # No intent signal: show the score as code quality, not intent match.
            print(f"  code quality: {req.alignment_score}", flush=True)
        if req.snapshot_paths:
            print(f"  snapshots: {len(req.snapshot_paths)} image(s) in the run dir",
                  flush=True)
        if req.prior_versions:
            print(f"  prior versions: {len(req.prior_versions)} (FORK <id> to branch)",
                  flush=True)
        if req.notes:
            print(f"  note: {req.notes}", flush=True)

    def prompt(self, req: GateRequest) -> GateResponse:
        p = req.proposal or {}
        has_fork = bool(req.prior_versions)
        choices = ("  Enter = approve    1-5 = change that field    R = reject"
                   + ("    FORK <id>" if has_fork else ""))
        print("\n" + choices, flush=True)
        while True:
            try:
                raw = input("> ").strip()
            except EOFError:  # Ctrl-D / end of piped input → accept and finish
                return GateResponse(outcome=GateOutcome.APPROVED)
            low = raw.lower()
            if raw == "" or low in ("a", "approve", "y", "yes"):
                return GateResponse(outcome=GateOutcome.APPROVED)
            if low in ("r", "reject", "n", "no") or low.startswith("reject"):
                return GateResponse(
                    outcome=GateOutcome.REJECTED,
                    free_text=raw[6:].strip() if low.startswith("reject") else "")
            if has_fork and low.startswith("fork"):
                return GateResponse(outcome=GateOutcome.FORKED,
                                    fork_parent_id=raw[4:].strip())
            if raw in ("1", "2", "3", "4", "5"):
                resp = self._capture_field_edit(raw, p)
                if resp is not None:
                    return resp
                # Nothing changed: stay in plan review rather than approving.
                print(choices, flush=True)
                continue
            # Explicit MODIFY/REJECT/FORK verbs also work.
            parsed = _parse_gate_line(raw)
            if not (parsed.outcome == GateOutcome.APPROVED
                    and (parsed.free_text or "").strip()):
                return parsed
            # Never silently approve a line we did not understand.
            print("  Didn't recognize that — pick 1-5 to change a field, "
                  "Enter to approve, or R to reject.", flush=True)

    # -- guided field edits: the human picks a field number, not a schema key --
    def _capture_field_edit(self, choice: str, proposal: dict) -> Optional[GateResponse]:
        """The edit for field ``choice``, or None when nothing changed."""
        if choice == "4":
            return self._capture_subgoal_edit(proposal)
        if choice == "5":
            return self._capture_workspace_edit(proposal)
        if choice == "2":
            dom_assets = ((proposal.get("metadata") or {}).get("domain_assets")
                          or proposal.get("assets") or [])
            if dom_assets:
                print(f"  Available manifest assets: {_fmt_assets(dom_assets)}",
                      flush=True)
        msg, key = {
            "1": ("New robot instruction (plain English):", "language_instruction"),
            "2": ("Describe the assets to use (plain English):", "assets"),
            "3": ("Describe the new goal (plain English):", "intent"),
        }[choice]
        print(f"  {msg}", flush=True)
        val = self._read_line()
        if not val:
            print("  (no change)", flush=True)
            return None
        return GateResponse(outcome=GateOutcome.MODIFIED, modified_fields={key: val})

    def _capture_workspace_edit(self, proposal: dict) -> Optional[GateResponse]:
        """Field 5: pick another work surface.

        Lists the measured surfaces when the plan carries them. The answer (a
        ref like 'counter#2', a body name or a word) is resolved by the author
        loop; the binder still checks placeability at boot."""
        rows = ((proposal.get("metadata") or {}).get("work_surfaces") or [])
        if rows:
            print("  Measured work surfaces:", flush=True)
            for r in rows:
                print(f"    {r.get('label') or r.get('ref') or r.get('body')}",
                      flush=True)
        print("  Workspace (ref like counter#2, body name, or word; "
              "blank = no change):", flush=True)
        val = self._read_line()
        if not val:
            print("  (no change)", flush=True)
            return None
        return GateResponse(outcome=GateOutcome.MODIFIED,
                            modified_fields={"workspace_binding": val})

    def _capture_subgoal_edit(self, proposal: dict) -> Optional[GateResponse]:
        """Field 4: pick which subgoals start already done.

        Returns a MODIFIED response setting ``initial_state.subgoals_satisfied``."""
        labels = _subgoal_labels(proposal)
        if not labels:
            print("  This task has no discrete steps to pre-complete.", flush=True)
            return None
        print("  Which steps should already be DONE at the start?", flush=True)
        for i, lab in enumerate(labels):
            print(f"    {i}) {lab}", flush=True)
        print("  Pick any (e.g. 0 or 0,1), or blank for fully random:", flush=True)
        val = self._read_line()
        idxs = []
        if val:
            for tok in val.replace(",", " ").split():
                if tok.lstrip("-").isdigit():
                    idxs.append(int(tok))
            idxs = sorted({i for i in idxs if 0 <= i < len(labels)})
        # A task with every step pre-done is already solved; keep one open.
        if idxs and len(idxs) >= len(labels):
            idxs = idxs[:-1]
            print(f'  (can\'t pre-complete every step — leaving "{labels[-1]}" '
                  f"for the robot)", flush=True)
        return GateResponse(
            outcome=GateOutcome.MODIFIED,
            modified_fields={"initial_state.subgoals_satisfied": idxs})

    def _read_line(self) -> str:
        try:
            return input("  > ").strip()
        except EOFError:
            return ""

    def announce(self, message: str) -> None:
        print(f"[hitl] {message}", flush=True)


def _parse_gate_line(line: str) -> GateResponse:
    """Parse a single-line gate response. Tolerant; defaults to APPROVE on empty."""
    if not line:
        return GateResponse(outcome=GateOutcome.APPROVED)
    head = line.split()[0].upper()
    if head in {"APPROVE", "A", "YES", "Y"}:
        return GateResponse(outcome=GateOutcome.APPROVED)
    if head in {"REJECT", "R", "NO", "N"}:
        return GateResponse(outcome=GateOutcome.REJECTED, free_text=line[len(head):].strip())
    if head in {"FORK", "F"}:
        parent_id = line[len(head):].strip()
        return GateResponse(outcome=GateOutcome.FORKED, fork_parent_id=parent_id)
    if head in {"MODIFY", "M", "EDIT", "E"}:
        rest = line[len(head):].strip()
        if "=" not in rest:
            return GateResponse(outcome=GateOutcome.MODIFIED, free_text=rest)
        field, _, raw_value = rest.partition("=")
        field = field.strip()
        raw_value = raw_value.strip()
        # Best-effort JSON parse — falls through to string literal otherwise.
        try:
            value = json.loads(raw_value)
        except json.JSONDecodeError:
            value = raw_value
        return GateResponse(outcome=GateOutcome.MODIFIED, modified_fields={field: value})
    # Fallback: treat unknown verb as a free-text annotation + APPROVE.
    return GateResponse(outcome=GateOutcome.APPROVED, free_text=line)


# ---------------------------------------------------------------------------
# MultiGateRouter
# ---------------------------------------------------------------------------


@dataclasses.dataclass
class GateRunLog:
    """Trace of one task lifecycle's gate interactions."""

    session_id: str
    visited: List[GateName] = dataclasses.field(default_factory=list)
    outcomes: Dict[str, GateOutcome] = dataclasses.field(default_factory=dict)
    modified_fields: Dict[str, Dict[str, Any]] = dataclasses.field(default_factory=dict)
    rejected_at: Optional[GateName] = None
    forked_from: Optional[str] = None


class MultiGateRouter:
    """Presents gates through a transport and logs each decision in ``self.log``.

    The router does not run authoring, validation or commit. The caller runs
    those and calls :meth:`run_gate` at each review point:

        router = MultiGateRouter(transport)
        proposal = call_authoring_agent(...)
        g1 = router.run_gate(GateName.G1_PRE_AUTHOR, proposal=proposal, ...)
        if g1.outcome == GateOutcome.MODIFIED:
            proposal = apply_field_edits(proposal, g1.modified_fields)
        ...
    """

    def __init__(self, transport: GateTransport, session_id: str = "") -> None:
        self.transport = transport
        self.session_id = session_id or _short_id()
        self.log = GateRunLog(session_id=self.session_id)

    def run_gate(
        self,
        gate: GateName,
        *,
        proposal: Optional[Dict[str, Any]] = None,
        code: Optional[str] = None,
        snapshot_paths: Optional[List[str]] = None,
        validation_summary: Optional[Dict[str, Any]] = None,
        alignment_score: Optional[float] = None,
        prior_versions: Optional[List[Dict[str, Any]]] = None,
        task_version_id: str = "",
        notes: str = "",
    ) -> GateResponse:
        """Present the gate, prompt the user, log the outcome and return it.

        Also prints a ``[hitl]`` telemetry line and emits a
        ``GateDecisionEvent``.
        """
        req = GateRequest(
            gate=gate,
            session_id=self.session_id,
            task_version_id=task_version_id,
            proposal=proposal,
            code=code,
            snapshot_paths=list(snapshot_paths or []),
            validation_summary=validation_summary,
            alignment_score=alignment_score,
            prior_versions=list(prior_versions or []),
            notes=notes,
        )
        t0 = time.monotonic()
        self.transport.present(req)
        resp = self.transport.prompt(req)
        elapsed = time.monotonic() - t0

        self.log.visited.append(gate)
        self.log.outcomes[gate.value] = resp.outcome
        if resp.modified_fields:
            self.log.modified_fields[gate.value] = dict(resp.modified_fields)
        if resp.outcome == GateOutcome.REJECTED:
            self.log.rejected_at = gate
        if resp.outcome == GateOutcome.FORKED:
            self.log.forked_from = resp.fork_parent_id

        affected = (
            stages_affected(resp.modified_fields) if resp.outcome == GateOutcome.MODIFIED else frozenset()
        )
        _emit(
            f"[hitl] gate={gate.value} outcome={resp.outcome.value} "
            f"id={self.session_id} elapsed_s={elapsed:.3f} "
            f"affected_stages={sorted(affected)}"
        )
        # Mirror the decision into the run's event stream, using plain strings.
        # Only G1_PRE_AUTHOR runs inside the bundle's event sink;
        # G4_POST_COMMIT comes after the bundle is written and is only in
        # telemetry. Add a session-level sink in run_interactive if that gate
        # must be in the bundle.
        with suppress(Exception):  # an event sink must never break the gate
            from robocommons.core.session.event_loop import (
                GateDecisionEvent, emit_event_sync,
            )
            emit_event_sync(GateDecisionEvent(
                gate=gate.value, outcome=resp.outcome.value,
                session_id=self.session_id,
            ))
        return resp


__all__ = [
    "GateName",
    "GateOutcome",
    "GateRequest",
    "GateResponse",
    "GateTransport",
    "StdinGateTransport",
    "FIELD_DEPENDENCY_MAP",
    "stages_affected",
    "MultiGateRouter",
    "GateRunLog",
    "PlanGateStop",
]
