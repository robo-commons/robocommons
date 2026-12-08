"""Deterministic intent gate and candidate ranking."""
from __future__ import annotations


from robocommons.core.env import genv

from robocommons.authoring.orchestrator.config import OrchestrationResult


class _ReviewGatesMixin:
    @staticmethod
    def _intent_gate_enabled() -> bool:
        """Whether a steer that stops checking an asset its parent's checks
        constrained fails the commit.

        On by default; with the ``INTENT_GATE`` setting at ``"0"`` the drop is
        only reported.
        """
        return genv("INTENT_GATE", "1") != "0"

    @staticmethod
    def _rank_inputs(result: "OrchestrationResult") -> tuple:
        """Rank-key inputs from a candidate's stage_outcomes.

        Returns ``(validator_ok, visual_score, fix_attempts, hard_ok,
        completeness_n, quality)``: hard_ok is the final ok (validator and commit
        gates), completeness_n the bundle's n_present (0 if absent), and quality
        the review alignment score (None if the reviewer did not run)."""
        outc = result.stage_outcomes or {}
        validator_ok = bool((outc.get("validator") or {}).get("ok"))
        vr = outc.get("visual_review") or {}
        visual_score = vr.get("score") if vr.get("ok") else None
        fix_attempts = int(
            (outc.get("validator_summary") or {}).get("fix_attempts_used", 0)
            or (outc.get("recovery") or {}).get("fix_attempts_used", 0)
            or 0
        )
        hard_ok = bool(result.ok)
        completeness_n = int(
            ((outc.get("artifact_curator") or {}).get("completeness") or {})
            .get("n_present", 0) or 0
        )
        quality = (outc.get("validator_summary") or {}).get("alignment_score")
        if isinstance(quality, float):
            quality = int(quality)
        if not isinstance(quality, int) or isinstance(quality, bool):
            quality = None
        return (validator_ok, visual_score, fix_attempts,
                hard_ok, completeness_n, quality)
