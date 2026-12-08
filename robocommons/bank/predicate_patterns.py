"""Learned predicates: composed relations that told goal from initial state in a past task.

When an accepted task declares ``novel_relations`` in its schema,
:func:`maybe_promote_learned_relations` probes each relation's body. One that is
True at the goal and False at the initial state is saved to the
:class:`PredicateLibrary` and offered to later tasks in the
``<learned_relations>`` prompt block. A passing probe shows the relation
discriminated in that task's scenes, not that it is correct in general, so
later tasks must check it again.
"""
from __future__ import annotations

from contextlib import suppress
import logging
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional

from robocommons.core.env import genv

_log = logging.getLogger(__name__)

#: Probe verdict for a predicate that is True at the goal pose and False at the
#: initial pose; the string ``_probe_predicate_scenarios_handler`` emits.
PROMOTABLE_VERDICT = "PREDICATE_CONSISTENT_WITH_GOAL"

VERIFIED = "verified"
REJECTED = "rejected"


def _builtin_vocabulary() -> set:
    """Names a learned relation may not shadow.

    ``is_at_state``, the placement_ops vocabulary and the framework's
    predicate vocabulary; an import failure shrinks the set instead of raising."""
    names: set = {"is_at_state"}
    with suppress(Exception):
        from robocommons.core import placement_ops
        names |= set(getattr(placement_ops, "__all__", []))
    with suppress(Exception):
        from robocommons.core.framework import active_framework
        fn = getattr(active_framework(), "predicate_vocabulary", None)
        names |= set((fn() if callable(fn) else None) or ())
    return names


def _library_root() -> Path:
    override = genv("PREDICATE_LIBRARY", "")
    from robocommons.bank.paths import framework_state_root
    return Path(override) if override else framework_state_root("learned_predicates")


@dataclass
class PredicateRecord:
    """One learned, probe-verified composed relation."""

    name: str                       # snake_case relation name, e.g. "is_wedged_between"
    body: str                       # the composed _success() snippet (measured primitives only)
    intent_gloss: str = ""          # one-line natural description of what it asserts
    verdict: str = ""               # the probe verdict that gated promotion
    status: str = VERIFIED          # verified | rejected
    domain: str = ""                # provenance: where it was first verified
    source_task: str = ""           # provenance: the task that authored it
    uses: List[str] = field(default_factory=list)  # built-in measured methods it composes
    # Asset class a helper was written for, so later tasks on it reuse the
    # helper; "" means unbound.
    binds_to: str = ""
    evidence: Dict[str, Any] = field(default_factory=dict)

    @property
    def slug(self) -> str:
        return re.sub(r"[^a-z0-9]+", "_", self.name.lower()).strip("_")[:80]

    def to_dict(self) -> dict:
        return {
            "name": self.name,
            "body": self.body,
            "intent_gloss": self.intent_gloss,
            "verdict": self.verdict,
            "status": self.status,
            "domain": self.domain,
            "source_task": self.source_task,
            "uses": list(self.uses),
            "binds_to": self.binds_to,
            "evidence": self.evidence,
        }

    @classmethod
    def from_dict(cls, d: dict) -> "PredicateRecord":
        return cls(
            name=str(d.get("name", "")),
            body=str(d.get("body", "")),
            intent_gloss=str(d.get("intent_gloss", "")),
            verdict=str(d.get("verdict", "")),
            status=str(d.get("status", VERIFIED)),
            domain=str(d.get("domain", "")),
            source_task=str(d.get("source_task", "")),
            uses=list(d.get("uses", [])),
            binds_to=str(d.get("binds_to", "")),
            evidence=dict(d.get("evidence") or {}),
        )


class PredicateLibrary:
    """Load / look-up / promote persisted learned relations."""

    def __init__(self, root: Optional[Path] = None) -> None:
        self.root = Path(root) if root else _library_root()

    def _path_for(self, name: str) -> Path:
        return self.root / f"{PredicateRecord(name=name, body='').slug}.yaml"

    def get(self, name: str) -> Optional[PredicateRecord]:
        import yaml
        path = self._path_for(name)
        if not path.is_file():
            return None
        try:
            return PredicateRecord.from_dict(yaml.safe_load(path.read_text()) or {})
        except Exception:
            return None

    def save(self, record: PredicateRecord) -> Path:
        import yaml
        self.root.mkdir(parents=True, exist_ok=True)
        path = self._path_for(record.name)
        path.write_text(yaml.safe_dump(record.to_dict(), sort_keys=False))
        return path

    def list_verified(self, *, domain: Optional[str] = None) -> List[PredicateRecord]:
        """All verified records, optionally filtered to ``domain`` (records with
        no domain are universal and always included). Deterministic order."""
        if not self.root.is_dir():
            return []
        out: List[PredicateRecord] = []
        for p in sorted(self.root.glob("*.yaml")):
            try:
                import yaml
                rec = PredicateRecord.from_dict(yaml.safe_load(p.read_text()) or {})
            except Exception:
                continue
            if rec.status != VERIFIED:
                continue
            if domain and rec.domain and rec.domain != domain:
                continue
            out.append(rec)
        return out

    def promote_if_verified(
        self,
        *,
        name: str,
        body: str,
        probe_verdict: str,
        intent_gloss: str = "",
        domain: str = "",
        source_task: str = "",
        uses: Optional[List[str]] = None,
        binds_to: str = "",
        evidence: Optional[Dict[str, Any]] = None,
    ) -> Optional[PredicateRecord]:
        """Save the relation if the probe showed it discriminates.

        Returns the saved record, or None when the verdict is not
        :data:`PROMOTABLE_VERDICT`, the name shadows a built-in, or a verified
        record with a different body exists.
        """
        if probe_verdict != PROMOTABLE_VERDICT:
            return None
        # A shadowing body would be advertised as verified over the real primitive.
        if name in _builtin_vocabulary():
            _log.warning(
                "[predicate_library] REFUSED novel relation %r: name collides "
                "with the built-in measured vocabulary — compose under a new "
                "name instead of shadowing a primitive", name,
            )
            return None
        # Never replace a verified body; re-promoting the same body refreshes provenance.
        existing = self.get(name)
        if (existing is not None and existing.status == VERIFIED
                and existing.body.strip() != body.strip()):
            _log.warning(
                "[predicate_library] REFUSED novel relation %r: a verified "
                "record with a DIFFERENT body already exists (domain %r, "
                "source %r) — not overwriting", name,
                existing.domain, existing.source_task,
            )
            return None
        rec = PredicateRecord(
            name=name, body=body, intent_gloss=intent_gloss,
            verdict=probe_verdict, status=VERIFIED, domain=domain,
            source_task=source_task, uses=list(uses or []),
            binds_to=binds_to,
            evidence=dict(evidence or {}),
        )
        self.save(rec)
        return rec


def promote_novel_relations_from_schema(
    task_schema: dict,
    probe_verdict: str,
    *,
    domain: str = "",
    source_task: str = "",
    library: Optional[PredicateLibrary] = None,
    per_relation_verdicts: Optional[Dict[str, str]] = None,
    evidence: Optional[Dict[str, Any]] = None,
) -> List[PredicateRecord]:
    """Promote the relations in ``task_schema["novel_relations"]`` that passed the probe.

    Entries are ``{name, body, gloss?, uses?, binds_to?}`` dicts. Each uses its
    verdict from ``per_relation_verdicts`` when present, else
    ``probe_verdict``. A missing or malformed field promotes nothing.
    Returns the promoted records.
    """
    lib = library or PredicateLibrary()
    promoted: List[PredicateRecord] = []
    try:
        declared = task_schema.get("novel_relations") or []
    except AttributeError:
        return promoted
    if not isinstance(declared, list):
        return promoted
    for entry in declared:
        if not isinstance(entry, dict):
            continue
        name = str(entry.get("name") or "").strip()
        body = str(entry.get("body") or "").strip()
        if not name or not body:
            continue
        verdict_for = (per_relation_verdicts or {}).get(name, probe_verdict)
        try:
            rec = lib.promote_if_verified(
                name=name, body=body, probe_verdict=verdict_for,
                intent_gloss=str(entry.get("gloss") or entry.get("intent_gloss") or ""),
                domain=domain, source_task=source_task,
                uses=list(entry.get("uses") or []),
                binds_to=str(entry.get("binds_to") or "").strip(),
                evidence=evidence,
            )
        except Exception:
            rec = None
        if rec is not None:
            promoted.append(rec)
        else:
            # Not proven to discriminate: keep it out of the library, and say so.
            _log.warning(
                "[predicate_library] REFUSED novel relation %r: not promoted "
                "(probe verdict %r, required %r)",
                name, verdict_for, PROMOTABLE_VERDICT,
            )
    return promoted


def maybe_promote_learned_relations(
    code: str,
    task_name: str,
    task_schema: dict,
    *,
    domain: str = "",
    probe_fn: Optional[Any] = None,
    library: Optional[PredicateLibrary] = None,
    evidence: Optional[Dict[str, Any]] = None,
) -> List[PredicateRecord]:
    """Probe a validated task's success predicate and promote its declared novel relations.

    The task must discriminate (True at goal, False at initial). Each relation
    must also appear in ``code`` and discriminate on its own body (the probe
    re-run with ``predicate_body``), so a tautological conjunct cannot ride on
    a discriminating sibling. ``probe_fn`` defaults to the real probe handler.
    Returns the promoted records; any failure returns [].
    """
    try:
        declared = (task_schema or {}).get("novel_relations") or []
        if not declared or not isinstance(declared, list):
            return []
        fn = probe_fn
        if fn is None:
            from robocommons.tools.probing_tools import _probe_predicate_scenarios_handler as fn
        payload = fn(task_code=code, task_name=task_name)
        verdict = str((payload or {}).get("verdict") or "")
        per_relation: Dict[str, str] = {}
        if verdict == PROMOTABLE_VERDICT:
            for entry in declared:
                if not isinstance(entry, dict):
                    continue
                name = str(entry.get("name") or "").strip()
                body = str(entry.get("body") or "").strip()
                if not name or not body:
                    continue
                if not re.search(rf"\b{re.escape(name)}\b", code):
                    # an unreferenced relation cannot be what the task checks
                    per_relation[name] = "RELATION_NOT_REFERENCED_IN_CODE"
                    continue
                try:
                    rel_payload = fn(
                        task_code=code, task_name=task_name,
                        predicate_body=body,
                    )
                    per_relation[name] = (
                        str((rel_payload or {}).get("verdict") or "")
                        or "INDETERMINATE"
                    )
                except Exception:
                    per_relation[name] = "INDETERMINATE"
        return promote_novel_relations_from_schema(
            task_schema, verdict, domain=domain, source_task=task_name,
            library=library, per_relation_verdicts=per_relation,
            evidence=evidence,
        )
    except Exception:
        return []


def render_learned_predicates_block(
    *, domain: Optional[str] = None, max_chars: int = 1800,
    library: Optional[PredicateLibrary] = None,
) -> str:
    """The ``<learned_relations>`` prompt block of verified relations, or '' when there are none."""
    try:
        lib = library or PredicateLibrary()
        recs = lib.list_verified(domain=domain)
    except Exception:
        return ""
    if not recs:
        return ""
    lines = [
        "LEARNED_RELATIONS (historical goal/initial discrimination observations).",
        "Revalidate against the current task; these controls do not prove semantic equivalence:",
    ]
    # Sorted so helpers bound to the same asset class appear together.
    for r in sorted(recs, key=lambda r: (r.binds_to, r.name)):
        gloss = f"  # {r.intent_gloss}" if r.intent_gloss else ""
        bound = f" [asset: {r.binds_to}]" if r.binds_to else ""
        lines.append(f"  {r.name}(...){bound}{gloss}")
        # Include the body so the author adapts it instead of re-deriving it.
        for body_line in (r.body or "").splitlines():
            lines.append(f"      {body_line}")
        if r.uses:
            lines.append(f"      composes: {', '.join(r.uses)}")
    block = "<learned_relations>\n" + "\n".join(lines) + "\n</learned_relations>"
    if max_chars and len(block) > max_chars:
        block = block[: max_chars - 24] + "\n# ...(truncated)\n</learned_relations>"
    return block


__all__ = [
    "PredicateLibrary",
    "PredicateRecord",
    "promote_novel_relations_from_schema",
    "render_learned_predicates_block",
    "PROMOTABLE_VERDICT",
    "VERIFIED",
    "REJECTED",
]
