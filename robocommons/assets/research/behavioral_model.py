"""Structured observations of native asset behavior and their measurement cache."""
from __future__ import annotations

import json
import re
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional

from robocommons.core.env import genv


def _store_root() -> Path:
    override = genv("BEHAVIOR_STORE", "")
    from robocommons.bank.paths import framework_state_root
    return Path(override) if override else framework_state_root("learned_behavior")


@dataclass
class BehavioralModel:
    """Measured behavior of one asset's novel API.

    Fields hold observations, never concept labels:

      joints        per-joint ``{name, type_measured, axis, range_observed}``.
      actuation     per swept method ``{method, param, observed_effect}``: the
                    swept values and, per observer, the value read back at
                    each (e.g. ``set_state`` at 0, 0.5, 1 and the resulting
                    ``get_state`` values).
      free_space    cavity ``{center, half_extents, frame}`` from the probe's
                    ``interior_free_space`` scenario, or None.
      requires_agent_research
                    ``{name, signature}`` of methods the probe could not
                    characterize (``requires_agent_probe``), minus those the
                    sweep measured as inert.
      surface_hash  ``fingerprint.surface_hash`` of the class; a change to
                    the class API invalidates the model.
    """

    asset_class: str
    joints: List[Dict[str, Any]] = field(default_factory=list)
    actuation: List[Dict[str, Any]] = field(default_factory=list)
    free_space: Optional[Dict[str, Any]] = None
    requires_agent_research: List[Dict[str, str]] = field(default_factory=list)
    agent_researched: List[Dict[str, str]] = field(default_factory=list)
    surface_hash: str = ""

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: dict) -> "BehavioralModel":
        return cls(
            asset_class=str(d.get("asset_class", "")),
            joints=list(d.get("joints", [])),
            actuation=list(d.get("actuation", [])),
            free_space=d.get("free_space"),
            requires_agent_research=list(d.get("requires_agent_research", [])),
            agent_researched=list(d.get("agent_researched", [])),
            surface_hash=str(d.get("surface_hash", "")),
        )


class BehavioralModelStore:
    """Behavioral models on disk, one JSON file per ``surface_hash``.

    The root is ``framework_state_root("learned_behavior")`` unless the
    ``BEHAVIOR_STORE`` setting (read through ``genv``, e.g.
    ``ROBOCOMMONS_BEHAVIOR_STORE``) overrides it. A stored model is served
    as-is until the class API, and so its surface hash, changes.
    """

    def __init__(self, root: Optional[Path] = None) -> None:
        self.root = Path(root) if root else _store_root()

    def _path_for(self, surface_hash: str) -> Path:
        slug = re.sub(r"[^a-z0-9]+", "_", (surface_hash or "").lower()).strip("_")
        return self.root / f"{slug or 'unknown'}.json"

    def save(self, model: BehavioralModel) -> Path:
        self.root.mkdir(parents=True, exist_ok=True)
        path = self._path_for(model.surface_hash)
        path.write_text(json.dumps(model.to_dict(), indent=2, default=str))
        return path

    def load(self, surface_hash: str) -> Optional[BehavioralModel]:
        path = self._path_for(surface_hash)
        if not path.is_file():
            return None
        try:
            return BehavioralModel.from_dict(json.loads(path.read_text()))
        except Exception:
            return None  # corrupt entry never blocks — re-measure


__all__ = [
    "BehavioralModel",
    "BehavioralModelStore",
]
