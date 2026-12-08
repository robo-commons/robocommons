"""Static check for shell-injection patterns in authored code.

Flags ``os.system``, ``shell=True``, ``os.popen``, ``eval``/``exec`` and
similar. A static scan catches only common patterns; the sandbox's rlimits
and temp dir remain the runtime defence. Returns a ``CheckResult``; the
caller decides whether to block. Never raises.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import List


@dataclass(frozen=True)
class CheckResult:
    """One permission check's verdict.

    ``safe=True`` means nothing matched. ``matches`` holds each offending
    line as ``"line N: <text>"``.
    """

    safe: bool
    reason: str = ""
    matches: List[str] = field(default_factory=list)
    kind: str = ""


# (label, regex) pairs; a matching label goes into ``reason``.
_SHELL_PATTERNS = [
    ("os.system call", re.compile(r"\bos\.system\s*\(")),
    ("subprocess shell=True", re.compile(r"shell\s*=\s*True")),
    ("os.popen call", re.compile(r"\bos\.popen\s*\(")),
    ("dynamic eval", re.compile(r"\beval\s*\(")),
    ("dynamic exec", re.compile(r"\bexec\s*\(")),
    ("backtick __import__ popen", re.compile(
        r"__import__\s*\(\s*['\"]os['\"]\s*\)\.popen"
    )),
    ("commands deprecated module", re.compile(r"\bimport\s+commands\b")),
    ("pty.spawn shell", re.compile(r"\bpty\.spawn\s*\(")),
    # A piped command string passed to subprocess.run.
    ("subprocess.run + string", re.compile(
        r"subprocess\.run\s*\(\s*['\"][^'\"]*\|[^'\"]*['\"]"
    )),
]


def check(code: str) -> CheckResult:
    """Scan ``code`` for shell-injection patterns. Never raises.

    Args:
        code: The Python source to scan. May be empty.

    Returns:
        A :class:`CheckResult` with ``safe=True`` when no patterns
        matched. On a match, ``safe=False``, ``reason`` is a comma-
        separated summary, and ``matches`` is the list of ``line N: ...``
        annotations.
    """
    if not code:
        return CheckResult(safe=True, kind="shell")

    matches: List[str] = []
    reasons: List[str] = []
    lines = code.splitlines()
    for i, line in enumerate(lines, start=1):
        for label, pat in _SHELL_PATTERNS:
            if pat.search(line):
                matches.append(f"line {i}: {line.strip()[:120]}")
                if label not in reasons:
                    reasons.append(label)

    safe = not matches
    reason = "" if safe else "shell-injection risk: " + ", ".join(reasons)
    return CheckResult(safe=safe, reason=reason, matches=matches, kind="shell")


__all__ = ["check", "CheckResult"]
