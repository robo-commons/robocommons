"""Persist measured researcher findings and attempt history.

Records are keyed by asset class and API fingerprint (``surface_hash``).
Findings can be reused across sessions; an asset whose attempts all came back
empty stays ``unmeasured`` until its fingerprint changes. Files live under
``framework_state_root("researched")`` unless the ``RESEARCH_LEDGER`` setting
(read through ``genv``, e.g. ``ROBOCOMMONS_RESEARCH_LEDGER``) overrides it."""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional

from robocommons.core.env import genv

# Framework-keyed state root (see robocommons.bank.paths.framework_state_root).

# Default number of empty research rounds before an asset is marked
# ``unmeasured`` and not dispatched for research again.
DEFAULT_MAX_ATTEMPTS = 2

MEASURED = "measured"
UNMEASURED = "unmeasured"
PENDING = "pending"


def _ledger_root() -> Path:
    override = genv("RESEARCH_LEDGER", "")
    from robocommons.bank.paths import framework_state_root
    return Path(override) if override else framework_state_root("researched")


@dataclass
class ResearchRecord:
    asset_class: str
    surface_hash: str
    status: str = PENDING                     # measured | unmeasured | pending
    findings: List[Dict[str, str]] = field(default_factory=list)
    attempts: int = 0

    @property
    def slug(self) -> str:
        base = f"{self.asset_class}_{self.surface_hash}"
        return re.sub(r"[^a-z0-9]+", "_", base.lower()).strip("_")[:80]

    def to_dict(self) -> dict:
        return {
            "asset_class": self.asset_class,
            "surface_hash": self.surface_hash,
            "status": self.status,
            "findings": list(self.findings),
            "attempts": self.attempts,
        }

    @classmethod
    def from_dict(cls, d: dict) -> "ResearchRecord":
        return cls(
            asset_class=str(d.get("asset_class", "")),
            surface_hash=str(d.get("surface_hash", "")),
            status=str(d.get("status", PENDING)),
            findings=list(d.get("findings", [])),
            attempts=int(d.get("attempts", 0)),
        )


class ResearchLedger:
    """Load / look-up / update persisted asset-research records."""

    def __init__(self, root: Optional[Path] = None) -> None:
        self.root = Path(root) if root else _ledger_root()

    def _path_for(self, asset_class: str, surface_hash: str) -> Path:
        rec = ResearchRecord(asset_class, surface_hash)
        return self.root / f"{rec.slug}.yaml"

    def get(self, asset_class: str, surface_hash: str) -> Optional[ResearchRecord]:
        import yaml
        path = self._path_for(asset_class, surface_hash)
        if not path.is_file():
            return None
        try:
            return ResearchRecord.from_dict(yaml.safe_load(path.read_text()) or {})
        except Exception:
            return None

    def save(self, record: ResearchRecord) -> Path:
        import yaml
        self.root.mkdir(parents=True, exist_ok=True)
        path = self._path_for(record.asset_class, record.surface_hash)
        path.write_text(yaml.safe_dump(record.to_dict(), sort_keys=False))
        return path

    def record_attempt(
        self,
        asset_class: str,
        surface_hash: str,
        findings: List[Dict[str, str]],
        *,
        max_attempts: int = DEFAULT_MAX_ATTEMPTS,
    ) -> ResearchRecord:
        """Fold one research round into the ledger and return the new record.

        - findings present → ``measured`` (persist them for reuse).
        - else, attempts reach ``max_attempts`` → ``unmeasured`` (stop retrying).
        - else → ``pending`` (will retry on the next pass).
        """
        rec = self.get(asset_class, surface_hash) or ResearchRecord(
            asset_class, surface_hash
        )
        rec.attempts += 1
        if findings:
            rec.status = MEASURED
            rec.findings = list(findings)
        elif rec.attempts >= max_attempts:
            rec.status = UNMEASURED
        else:
            rec.status = PENDING
        self.save(rec)
        return rec


__all__ = [
    "ResearchLedger",
    "ResearchRecord",
    "DEFAULT_MAX_ATTEMPTS",
    "MEASURED",
    "UNMEASURED",
    "PENDING",
]
