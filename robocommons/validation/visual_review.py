"""Candidate ranking helper for best-of-N task authoring."""
from __future__ import annotations

from typing import Optional


def candidate_rank_key(
    validator_ok: bool,
    visual_score: Optional[int],
    fix_attempts: int,
    *,
    hard_ok: Optional[bool] = None,
    completeness: Optional[int] = None,
    quality_score: Optional[int] = None,
) -> tuple:
    """Sort key for best-of-N candidates; sort descending.

    Fields, in order:
      1. hard_ok — the candidate's final ok incl. enabled commit gates
         (defaults to validator_ok when not given)
      2. validator.ok  (True beats False)
      3. bundle completeness n_present  (None/absent → 0)
      4. code-review quality score  (None → -1)
      5. visual/alignment score  (higher beats lower; None → -1)
      6. fewer fix_attempts  (negated so fewer sorts higher)
    """
    return (
        1 if (hard_ok if hard_ok is not None else validator_ok) else 0,
        1 if validator_ok else 0,
        completeness or 0,
        quality_score if isinstance(quality_score, int) else -1,
        visual_score if isinstance(visual_score, int) else -1,
        -int(fix_attempts),
    )


__all__ = ["candidate_rank_key"]
