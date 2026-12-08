"""Static check for network access and SSRF targets in authored code.

Task code is purely computational and should make no network requests, so
HTTP clients, internal IPs or metadata endpoints suggest prompt injection or
hallucination. Returns a ``CheckResult``; never raises.
"""
from __future__ import annotations

import re
from typing import List

from robocommons.validation.permissions.checks.shell import CheckResult


_URL_PATTERNS = [
    # HTTP clients
    ("requests library", re.compile(r"\bimport\s+requests\b|\bfrom\s+requests\s+import")),
    ("urllib.request", re.compile(r"urllib\.request\.|\burlopen\s*\(")),
    ("aiohttp", re.compile(r"\bimport\s+aiohttp\b|\bfrom\s+aiohttp\s+import")),
    ("httpx", re.compile(r"\bimport\s+httpx\b|\bfrom\s+httpx\s+import")),
    ("socket library", re.compile(r"\bimport\s+socket\b|\bsocket\.(socket|create_connection)")),

    # AWS / cloud metadata endpoints (canonical SSRF target).
    ("aws metadata endpoint", re.compile(r"169\.254\.169\.254")),
    ("gcp metadata endpoint", re.compile(r"metadata\.google\.internal")),
    ("azure imds", re.compile(r"169\.254\.169\.254/metadata")),

    # RFC1918 + loopback (sandboxed code shouldn't talk to these).
    ("rfc1918 10.x", re.compile(r"['\"]10\.\d{1,3}\.\d{1,3}\.\d{1,3}")),
    ("rfc1918 192.168.x", re.compile(r"['\"]192\.168\.\d{1,3}\.\d{1,3}")),
    ("rfc1918 172.16-31.x", re.compile(r"['\"]172\.(1[6-9]|2[0-9]|3[01])\.\d{1,3}\.\d{1,3}")),
    ("loopback IP", re.compile(r"['\"]127\.\d{1,3}\.\d{1,3}\.\d{1,3}")),
    ("localhost hostname", re.compile(r"\blocalhost\b")),
    ("0.0.0.0 bind", re.compile(r"['\"]0\.0\.0\.0[:/'\"]")),

    # file:// scheme is a SSRF accomplice for path-read pivots.
    ("file:// URL", re.compile(r"['\"]file:\/\/")),

    # IPv6 + encoded-IP SSRF surface.
    # IPv6 loopback (::1) + link-local (fe80::/10) + ULA (fc00::/7).
    ("ipv6 loopback", re.compile(r"['\"]?::1['\"]?")),
    ("ipv6 link-local fe80", re.compile(r"['\"]fe80::|['\"]fe80:")),
    ("ipv6 ula fc/fd", re.compile(r"['\"]f[cd][0-9a-f]{2}::|['\"]f[cd][0-9a-f]{2}:")),
    # Link-local IPv4 (169.254/16) — not just the AWS metadata host.
    ("ipv4 link-local 169.254", re.compile(r"['\"]169\.254\.\d{1,3}\.\d{1,3}")),
    # Decimal-encoded loopback (127.0.0.1 → 2130706433) + AWS metadata
    # (169.254.169.254 → 2852039166).
    ("decimal-encoded loopback", re.compile(r"\b21307064(3[3-9]|[4-9]\d)\b|\b2130706433\b")),
    ("decimal-encoded aws metadata", re.compile(r"\b2852039166\b")),
    # Hex-encoded loopback (0x7F000001) + AWS metadata (0xA9FEA9FE).
    ("hex-encoded loopback", re.compile(r"\b0x7[fF]000001\b")),
    ("hex-encoded aws metadata", re.compile(r"\b0xA9FEA9FE\b", re.IGNORECASE)),
    # Octal-encoded loopback (0177.0.0.1).
    ("octal-encoded loopback", re.compile(r"\b0177\.0+\.0+\.0*1\b")),
]


def check(code: str) -> CheckResult:
    """Scan ``code`` for network / SSRF patterns.

    Args:
        code: The Python source. May be empty.

    Returns:
        A :class:`CheckResult` — ``safe=True`` when no match.
    """
    if not code:
        return CheckResult(safe=True, kind="url")

    matches: List[str] = []
    reasons: List[str] = []
    for i, line in enumerate(code.splitlines(), start=1):
        for label, pat in _URL_PATTERNS:
            if pat.search(line):
                matches.append(f"line {i}: {line.strip()[:120]}")
                if label not in reasons:
                    reasons.append(label)

    safe = not matches
    reason = "" if safe else "SSRF/URL risk: " + ", ".join(reasons)
    return CheckResult(safe=safe, reason=reason, matches=matches, kind="url")


__all__ = ["check"]
