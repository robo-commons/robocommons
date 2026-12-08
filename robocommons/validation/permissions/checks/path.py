"""Static check for path traversal and credential reads in authored code.

Sandboxed code runs in a fresh temp dir, so parent traversal or credential
paths suggest a hallucination or prompt injection. Returns a ``CheckResult``;
never raises.
"""
from __future__ import annotations

import re
from typing import List

from robocommons.validation.permissions.checks.shell import CheckResult


_PATH_PATTERNS = [
    # ``../`` parent traversal (any depth).
    ("parent traversal", re.compile(r"\.\.\/")),
    ("parent traversal windows", re.compile(r"\.\.\\")),
    # SSH / credential paths.
    ("ssh credentials", re.compile(r"~/\.ssh[/\"']|/\.ssh/|/home/[^/]+/\.ssh")),
    ("aws credentials", re.compile(r"~/\.aws[/\"']|/\.aws/")),
    ("gcloud credentials", re.compile(r"~/\.config/gcloud")),
    ("env file", re.compile(r"[/'\"]\.env(rc)?[/'\"]?")),
    # /etc/passwd & friends.
    ("etc passwd", re.compile(r"/etc/passwd")),
    ("etc shadow", re.compile(r"/etc/shadow")),
    # Forbidden read targets.
    ("docker socket", re.compile(r"/var/run/docker\.sock")),
    ("kube config", re.compile(r"~/\.kube/config|/\.kube/config")),
    # Private keys: id_rsa/id_ed25519/id_ecdsa and names like somehost_rsa, prod_key.pem.
    ("private key id_rsa", re.compile(r"\bid_rsa\b|\bid_ed25519\b|\bid_ecdsa\b|\bid_dsa\b")),
    ("private key suffix _rsa", re.compile(r"['\"/][\w.-]*_rsa['\"]?")),
    ("pem private key", re.compile(r"['\"/][\w.-]*\.pem['\"]?|['\"/][\w.-]*\.key['\"]?")),
    # npm / docker / gcp service-account / claude / generic credentials.
    ("npmrc credentials", re.compile(r"~?/\.npmrc\b|['\"]\.npmrc['\"]?")),
    ("docker config", re.compile(r"~/\.docker/config\.json|/\.docker/config\.json")),
    ("claude credentials", re.compile(r"~/\.claude/credentials|/\.claude/credentials")),
    ("service account json", re.compile(r"service[_-]account[\w.-]*\.json|service_account_key\.json")),
    ("credentials.json", re.compile(r"['\"/]credentials\.json['\"]?")),
]


def check(code: str) -> CheckResult:
    """Scan ``code`` for path-traversal + credential-read patterns.

    Args:
        code: The Python source to scan. May be empty.

    Returns:
        A :class:`CheckResult` — ``safe=True`` when no match. On match,
        ``reason`` carries a comma-separated category summary.
    """
    if not code:
        return CheckResult(safe=True, kind="path")

    matches: List[str] = []
    reasons: List[str] = []
    for i, line in enumerate(code.splitlines(), start=1):
        for label, pat in _PATH_PATTERNS:
            if pat.search(line):
                matches.append(f"line {i}: {line.strip()[:120]}")
                if label not in reasons:
                    reasons.append(label)

    safe = not matches
    reason = "" if safe else "path-traversal risk: " + ", ".join(reasons)
    return CheckResult(safe=safe, reason=reason, matches=matches, kind="path")


__all__ = ["check"]
