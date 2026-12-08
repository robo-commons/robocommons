"""Per-tool timing statistics from the MCP call ledger.

The MCP server's ``_call_tool`` appends a ``start`` and a ``done`` row per
call to ``<cache dir>/mcp_tool_calls.jsonl`` (the ``TOOL_LEDGER`` setting
overrides the path); the stage hook also records the adversarial review
there. The file is shared across processes: the Claude author's prompt shows
the measured costs, and the stage hook and the author loop use them to
reserve time for a final validation. A missing or empty ledger gives empty
stats and fixed defaults.
"""
from __future__ import annotations

from robocommons.core.env import cache_dir

from contextlib import suppress
import json
import math
import os
import time
from pathlib import Path
from typing import Dict, Optional, Tuple


def tool_ledger_path() -> Path:
    from robocommons.core.env import genv
    raw = genv("TOOL_LEDGER") or ""
    return (Path(raw) if raw else
            cache_dir() / "mcp_tool_calls.jsonl")


def record_tool_call(row: dict) -> None:
    """Append ``row`` to the ledger with a timestamp and pid. Best effort."""
    with suppress(OSError, TypeError, ValueError):  # Timing failure never changes a task verdict.
        path = tool_ledger_path()
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("a") as stream:
            stream.write(json.dumps({"ts": time.strftime("%Y%m%d_%H%M%S"),
                                     "pid": os.getpid(), **row}) + "\n")


def completion_reserve_s(domain: str = "") -> dict[str, float]:
    """Seconds an author session keeps in reserve to finish its work.

    Returns ``{"validation": validation_reserve_s(domain), "handoff": 10.0}``.
    The independent review is not included; it runs after export on its own
    deadline.
    """
    return {"validation": validation_reserve_s(domain),
            "handoff": 10.0}


def validation_reserve_s(domain: str = "") -> float:
    """Estimated seconds for one ``validate_task_draft`` call.

    The p90 over ``domain``'s ledger rows, at least 30 s. Without enough rows
    for the domain, the global p90 (at least 30 s) plus 24 s, since heavy
    scenes run slower than the global pool. With no usable stats, 90 s.
    Covers one validation, not review or repair.
    """
    stats = tool_cost_stats(bucket=domain).get("validate_task_draft") if domain else None
    surcharge = 0.0
    if not stats:
        stats = tool_cost_stats().get("validate_task_draft")
        surcharge = 24.0
    if not stats or not math.isfinite(stats[1]) or stats[1] < 0:
        return 90.0
    return max(30.0, float(stats[1])) + surcharge


def tool_cost_stats(min_n: int = 5,
                    bucket: Optional[str] = None) -> Dict[str, Tuple[float, float]]:
    """``{tool: (median_s, p90_s)}`` over ledger rows with ``phase == "done"``.

    Tools with fewer than ``min_n`` rows are left out; below 5 a median is
    noise.

    ``bucket``: count only rows whose ``domain`` equals it. A heavy scene
    can cost several times the global median, so callers use the bucket
    when it has the tool and fall back to the global stats, labelled, when
    it does not. The server stamps ``domain`` from the ``DOMAIN`` setting,
    else the active domain; rows without one count only in the global pool.
    Returns {} on any error."""
    try:
        led = tool_ledger_path()
        if not led.is_file():
            return {}
        per: Dict[str, list] = {}
        for ln in led.read_text(errors="replace").splitlines():
            try:
                r = json.loads(ln)
            except ValueError:
                continue
            if (r.get("phase") == "done"
                    and isinstance(r.get("elapsed_s"), (int, float))
                    and (bucket is None or r.get("domain") == bucket)):
                per.setdefault(str(r.get("tool", "?")), []).append(
                    float(r["elapsed_s"]))
        out: Dict[str, Tuple[float, float]] = {}
        for tool, vals in per.items():
            if len(vals) < int(min_n):
                continue
            vals.sort()
            out[tool] = (vals[len(vals) // 2],
                         vals[min(len(vals) - 1, int(len(vals) * 0.9))])
        return out
    except Exception:
        return {}
