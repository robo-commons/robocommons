"""Failure summaries for REPLAN rounds, with code snippets elided."""
from __future__ import annotations

from typing import Any

import re


def _sanitize_phase_error(text: str) -> str:
    """Replace ``def name(...):`` snippets in an error with ``<code-elided>``.

    The error still names the failing call; the repairer must read the real
    implementation for its signature.
    """
    return re.sub(r"def\s+\w+\s*\([^)]*\)?\s*:?", "<code-elided>", text or "")


def _summarize_validation_failure(val_out: Any) -> str:
    """Render a validation failure as a compact block for the next REPLAN round.

    Names the failing phases, error kinds, measured culprits and fix attempts.
    Error text goes through :func:`_sanitize_phase_error`, so no code snippet
    reaches the next prompt."""
    if val_out is None:
        return "validator produced no output (early crash before phases)"
    lines = [
        f"verdict={val_out.verdict} "
        f"phases_completed={val_out.phases_completed}/"
        f"{val_out.phases_total} "
        f"fix_attempts_used={val_out.fix_attempts_used}",
    ]
    if val_out.error:
        lines.append(
            f"error: {_sanitize_phase_error(str(val_out.error))[:200]}"
        )
    for entry in (val_out.timeline or {}).get("phases", []):
        if not entry.get("ok", True):
            line = (
                f"FAILED {entry.get('phase')}: "
                f"error_kind={entry.get('error_kind')}"
            )
            if entry.get("error"):
                # The error names what failed. 600 chars: the constraints
                # phase's preamble alone is about 230, and the actionable part
                # comes last.
                line += f" — {_sanitize_phase_error(str(entry['error']))[:600]}"
            lines.append(line)
            if entry.get("trace"):
                # The measured culprit: which prop tilted or moved, resting on what.
                lines.append(
                    "  measured: "
                    f"{_sanitize_phase_error(str(entry['trace']))[:240]}"
                )
            # Failed conditions get their own line so truncation above cannot drop them.
            if entry.get("failed_conditions"):
                lines.append(
                    "  location: " + ", ".join(
                        str(c) for c in entry["failed_conditions"]))
    experiment = getattr(val_out, "experiment", None)
    if experiment:
        import json
        # Measurements are not sanitized, so names, precision and unknowns stay exact.
        lines.append("measured_candidate=" + json.dumps(experiment, ensure_ascii=False))
    return "\n".join(lines)
