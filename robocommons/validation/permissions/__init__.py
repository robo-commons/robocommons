"""Static shell, path and URL checks on code before the sandbox spawns it.

:func:`robocommons.core.sandbox.run_in_sandbox` calls :func:`prefilter_chain`
with ``strict=SandboxConfig.strict_permissions`` and, when the result is not
``safe``, returns a ``permission_denied`` result without spawning.

Warn mode (the default) never blocks; strict mode blocks on any match.
``ROBOCOMMONS_PERMISSION_FAIL_LOUD=1`` turns on strict mode when ``strict=None``,
which is what ``run_in_sandbox`` passes unless the config sets it. Every call
prints a ``[permissions] check=...`` line to stderr.
"""
from __future__ import annotations

import os
import sys
from typing import Optional

from robocommons.core.env import genv
from robocommons.validation.permissions.checks import CheckResult, path_check, shell_check, url_check


_STRICT_ENV = "ROBOCOMMONS_PERMISSION_FAIL_LOUD"


def _is_strict_default() -> bool:
    """Default for ``prefilter_chain(strict=None)``, from PERMISSION_FAIL_LOUD."""
    val = genv("PERMISSION_FAIL_LOUD") or os.environ.get(_STRICT_ENV, "0")
    return str(val) in ("1", "true", "True", "yes")


def _emit(line: str) -> None:
    """Print a telemetry line to stderr, like the sandbox's emit_telemetry."""
    print(line, file=sys.stderr, flush=True)


def prefilter_chain(
    code: str,
    *,
    strict: Optional[bool] = None,
) -> CheckResult:
    """Run the shell, path and URL checks on ``code`` and combine them.

    ``strict=None`` reads ``ROBOCOMMONS_PERMISSION_FAIL_LOUD``. In strict mode
    ``safe`` is False if any check flagged; in warn mode it is always True.
    In both, ``reason`` joins the flagged checks' reasons and each match is
    prefixed with its check kind, e.g. ``[shell] line 3: ...``.
    """
    effective_strict = strict if strict is not None else _is_strict_default()

    sub_results = [shell_check(code), path_check(code), url_check(code)]

    matches: list[str] = []
    reasons: list[str] = []
    flagged_kinds: list[str] = []
    for r in sub_results:
        if not r.safe:
            flagged_kinds.append(r.kind)
            reasons.append(r.reason)
            for m in r.matches:
                matches.append(f"[{r.kind}] {m}")

    any_flagged = bool(flagged_kinds)
    composite_reason = "; ".join(reasons)

    # Emitted in every mode, for later audit.
    _emit(
        f"[permissions] check=triad flagged={','.join(flagged_kinds) or 'none'} "
        f"strict={effective_strict} matches={len(matches)}"
    )

    # Warn mode never blocks.
    if not effective_strict:
        return CheckResult(
            safe=True,
            reason=composite_reason,    # carry the diagnostic anyway
            matches=matches,
            kind="triad_warn",
        )

    return CheckResult(
        safe=not any_flagged,
        reason=composite_reason,
        matches=matches,
        kind="triad_strict",
    )


__all__ = ["prefilter_chain", "CheckResult"]
