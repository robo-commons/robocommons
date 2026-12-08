"""Learned code patterns: snippets that used an asset's novel API in accepted tasks.

:class:`CodePatternStore` keeps one YAML file per asset class and intent. A
pattern is promoted once :data:`PROMOTION_RUNS` distinct runs record the same
snippet against the same class API (``surface_hash``); a pattern whose class
API has since changed is demoted and not served. Promoted patterns render as
the ``<learned_idioms>`` prompt block. Files live under
``framework_state_root("learned")`` unless the ``IDIOM_STORE`` setting (read
through ``genv``, e.g. ``ROBOCOMMONS_IDIOM_STORE``) overrides it."""
from __future__ import annotations

import hashlib
import json
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional

from robocommons.core.env import genv
from robocommons.bank.paths import framework_state_root
from robocommons.assets.fingerprint import surface_hash

PROMOTION_RUNS = 2


def _store_root() -> Path:
    override = genv("IDIOM_STORE", "")
    return Path(override) if override else framework_state_root("learned")


@dataclass
class CodePatternEntry:
    asset_class: str
    capabilities: List[str]
    intent_pattern: str
    snippet: str
    surface_hash: str
    status: str = "candidate"            # candidate | promoted
    evidence: List[Dict] = field(default_factory=list)
    novel_methods_used: List[str] = field(default_factory=list)

    @property
    def slug(self) -> str:
        base = f"{self.asset_class}_{self.intent_pattern}"
        return re.sub(r"[^a-z0-9]+", "_", base.lower()).strip("_")[:80]

    def to_dict(self) -> dict:
        return {
            "asset_class": self.asset_class,
            "capabilities": list(self.capabilities),
            "intent_pattern": self.intent_pattern,
            "snippet": self.snippet,
            "surface_hash": self.surface_hash,
            "status": self.status,
            "evidence": list(self.evidence),
            "novel_methods_used": list(self.novel_methods_used),
        }

    @classmethod
    def from_dict(cls, d: dict) -> "CodePatternEntry":
        return cls(
            asset_class=str(d.get("asset_class", "")),
            capabilities=list(d.get("capabilities", [])),
            intent_pattern=str(d.get("intent_pattern", "")),
            snippet=str(d.get("snippet", "")),
            surface_hash=str(d.get("surface_hash", "")),
            status=str(d.get("status", "candidate")),
            evidence=list(d.get("evidence", [])),
            novel_methods_used=list(d.get("novel_methods_used", [])),
        )


class CodePatternStore:
    """Load / lookup / record learned idioms with hash invalidation."""

    def __init__(self, root: Optional[Path] = None) -> None:
        self.root = Path(root) if root else _store_root()

    # ── persistence ────────────────────────────────────────────────────
    def _path_for(self, entry: CodePatternEntry) -> Path:
        return self.root / f"{entry.slug}.yaml"

    def load_all(self) -> List[CodePatternEntry]:
        import yaml
        if not self.root.is_dir():
            return []
        out: List[CodePatternEntry] = []
        for p in sorted(self.root.glob("*.yaml")):
            try:
                out.append(CodePatternEntry.from_dict(
                    yaml.safe_load(p.read_text()) or {}
                ))
            except Exception:
                continue  # one corrupt file never blocks hydration
        return out

    def save(self, entry: CodePatternEntry) -> Path:
        import yaml
        self.root.mkdir(parents=True, exist_ok=True)
        path = self._path_for(entry)
        path.write_text(yaml.safe_dump(entry.to_dict(), sort_keys=False))
        return path

    # ── evidence + promotion ───────────────────────────────────────────
    def record_evidence(self, entry: CodePatternEntry, run_id: str,
                        extra: Optional[dict] = None) -> CodePatternEntry:
        """Add ``run_id`` as evidence for ``entry``, save it, and return the stored pattern.

        Evidence accumulates only while the snippet, surface hash and methods
        stay identical; otherwise the pattern restarts as a candidate. It is
        promoted at :data:`PROMOTION_RUNS` distinct runs."""
        existing = None
        path = self._path_for(entry)
        if path.is_file():
            import yaml
            try:
                existing = CodePatternEntry.from_dict(
                    yaml.safe_load(path.read_text()) or {}
                )
            except Exception:
                existing = None
        digest = hashlib.sha256(json.dumps(
            [entry.snippet, entry.surface_hash, entry.novel_methods_used],
            sort_keys=True).encode()).hexdigest()
        same = (existing is not None and existing.snippet == entry.snippet
                and existing.surface_hash == entry.surface_hash
                and existing.novel_methods_used == entry.novel_methods_used
                and all(e.get("realization_sha256") == digest for e in existing.evidence))
        target = existing if same else entry
        if not same:
            target.status, target.evidence = "candidate", []
        seen_runs = {e.get("run_id") for e in target.evidence}
        if run_id not in seen_runs:
            target.evidence.append({**(extra or {}), "run_id": run_id, "realization_sha256": digest})
        if (target.status == "candidate"
                and len({e.get("run_id") for e in target.evidence})
                >= PROMOTION_RUNS):
            target.status = "promoted"
        self.save(target)
        return target

    # ── lookup with rot control ────────────────────────────────────────
    def lookup(self, asset_classes: List[str], *,
               promoted_only: bool = True) -> List[CodePatternEntry]:
        """Stored patterns for any of ``asset_classes``, by default promoted ones only.

        A pattern is skipped when its class cannot be resolved or hashed, or
        when the live surface hash differs from the stored one; in that case a
        promoted pattern is also demoted to candidate and saved.
        """
        from robocommons.assets.resolve import resolve_prop_class

        wanted = set(asset_classes)
        out: List[CodePatternEntry] = []
        for entry in self.load_all():
            if entry.asset_class not in wanted:
                continue
            cls, _ = resolve_prop_class(entry.asset_class)
            if cls is None:
                continue  # A missing native class cannot validate a stored API.
            if entry.surface_hash:
                try:
                    live = surface_hash(cls)
                except Exception:
                    continue  # Unknown native API cannot establish applicability.
                if live != entry.surface_hash:
                    if entry.status == "promoted":
                        entry.status = "candidate"
                        entry.evidence = []
                        self.save(entry)
                    continue  # stale — needs re-verification, never served
            digest = hashlib.sha256(json.dumps(
                [entry.snippet, entry.surface_hash, entry.novel_methods_used],
                sort_keys=True).encode()).hexdigest()
            if promoted_only and (entry.status != "promoted" or not entry.evidence
                    or any(e.get("realization_sha256") != digest for e in entry.evidence)):
                continue
            out.append(entry)
        return out

    def render_block(self, entries: List[CodePatternEntry]) -> str:
        """Render promoted idioms as the <learned_idioms> prompt block."""
        if not entries:
            return ""
        best = {}
        for entry in entries:
            current = best.get(entry.asset_class)
            if current is None or (
                len(entry.evidence), -len(entry.snippet)
            ) > (len(current.evidence), -len(current.snippet)):
                best[entry.asset_class] = entry
        lines = ["<learned_idioms>"]
        lines.append(
            "Historical compositions for these native APIs. Observations apply "
            "only to their recorded candidates and checks; semantic review may "
            "have been disabled. Recheck applicability and the current task."
        )
        for e in best.values():
            lines.append(
                f"- {e.asset_class} [{', '.join(e.capabilities)}] — "
                f"{e.intent_pattern} "
                f"(observed in {len(e.evidence)} runs)"
            )
            for ln in e.snippet.rstrip().splitlines():
                lines.append(f"    {ln}")
        lines.append("</learned_idioms>")
        return "\n".join(lines)


__all__ = ["CodePatternEntry", "CodePatternStore", "surface_hash", "PROMOTION_RUNS"]
