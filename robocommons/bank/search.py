"""Search the task repository: accepted bundles ranked against a natural-language or keyword query.

``python -m robocommons.bank.search "mug upright on a plate" [--domain kitchen_molmo] [--framework molmospaces] [--root DIR ...] [--limit 20] [--json]``
(or ``robocommons-search ...``) prints the matching run directories, best first; each is a
validated bundle the framework's native runtime loads, so a result list forms an evaluation subset.
When ``--root`` is omitted, both ``results/sessions`` and ``results/runs`` under ``state_root()``
are scanned if present.
"""
from __future__ import annotations

import argparse
import json
import re
from pathlib import Path
from typing import Dict, Iterator, List, Optional, Sequence, Tuple

_STOP = {"a", "an", "the", "of", "and", "with", "to", "its", "is", "it", "that", "one", "task"}


def _stem(w: str) -> str:
    """Normalize common English plurals (and ``-fe`` singulars) to a canonical stem."""
    if len(w) > 4 and w.endswith("ies"):
        return w[:-3] + "y"
    if len(w) > 4 and w.endswith("ves"):
        return w[:-3] + "f"
    if len(w) > 4 and w.endswith(("xes", "zes", "ches", "shes", "ses")):
        return w[:-2]
    if len(w) > 3 and w.endswith("s") and not w.endswith("ss"):
        return w[:-1]
    if len(w) > 3 and w.endswith("fe"):
        return w[:-1]
    return w


def _words(text: str) -> set[str]:
    """Lowercase word stems of ``text``; CamelCase splits and plurals stem cleanly."""
    words = re.findall(r"[a-z0-9]+", re.sub(r"([a-z0-9])([A-Z])", r"\1 \2", text).lower())
    return {_stem(w) for w in words if w not in _STOP}


def _default_roots() -> List[Path]:
    """Existing ``results/sessions`` and ``results/runs`` directories under ``state_root()`` (or repo root)."""
    from robocommons.core.env import state_root
    candidates = [state_root() / "results", Path(__file__).resolve().parents[2] / "results"]
    roots: List[Path] = []
    seen: set[Path] = set()
    for results in candidates:
        for sub in (results / "sessions", results / "runs"):
            if sub.is_dir():
                resolved = sub.resolve()
                if resolved not in seen:
                    seen.add(resolved)
                    roots.append(sub)
    return roots


def _schema_framework(schema: Dict) -> str:
    """Framework identifier recorded in ``schema`` (with env-class and built-in domain fallbacks)."""
    meta = schema.get("metadata") or {}
    fw = str(schema.get("framework") or meta.get("framework") or "").strip()
    if fw:
        return fw
    env_cls = str(meta.get("framework_env_class") or "").strip()
    if env_cls:
        return env_cls.split(":", 1)[0].split(".", 1)[0]
    if schema.get("domain") in ("blocks", "kitchen"):
        return "roboeval"
    return ""


def export_complete(run_dir: Path) -> bool:
    """True when the bundle's commit record (written last) is readable and reports
    no missing artifacts and no export errors. Validation may still have failed."""
    try:
        commit = json.loads((Path(run_dir) / "commit" / "commit_manifest.json").read_text())
        completeness = commit["artifact_completeness"]
        return (isinstance(completeness.get("missing"), list) and not completeness["missing"]
                and not commit.get("export_errors"))
    except (OSError, ValueError, KeyError, TypeError, AttributeError):
        return False


def accepted_bundles(roots: Sequence[Path]) -> Iterator[Tuple[Path, Dict]]:
    """``(run_dir, task_schema)`` for every bundle under ``roots`` whose run manifest says
    ``verdict: pass`` and whose export completed."""
    seen: set[Path] = set()
    for root in roots:
        base = Path(root).expanduser()
        if not base.is_dir():
            continue
        for schema in sorted(base.rglob("code/task.schema.json")):
            run_dir = schema.parent.parent
            resolved = run_dir.resolve()
            if resolved in seen:
                continue
            # Incomplete exports stay on disk for diagnosis but are not offered.
            try:
                if (not re.search(r"(?m)^verdict:\s*pass\s*$", (run_dir / "run_manifest.yaml").read_text())
                        or not export_complete(run_dir)):
                    continue
                payload = json.loads(schema.read_text())
            except (OSError, ValueError, UnicodeError):
                continue
            if not isinstance(payload, dict):
                continue
            seen.add(resolved)
            yield run_dir, payload


def describe(schema: Dict) -> str:
    """The searchable text of a task: name, instruction, request, domain, framework and assets."""
    assets = " ".join(
        f"{a.get('cls', '')} {a.get('handle_name', '')} {(a.get('properties') or {}).get('request_word', '')}"
        for a in schema.get("assets") or [] if isinstance(a, dict)
    )
    return " ".join(str(x) for x in (
        schema.get("task_name", ""),
        schema.get("language_instruction", ""),
        schema.get("intent", ""),
        schema.get("domain", ""),
        _schema_framework(schema),
        assets,
    ))


def search(
    query: str,
    roots: Optional[Sequence[Path]] = None,
    *,
    domain: Optional[str] = None,
    framework: Optional[str] = None,
    limit: int = 20,
) -> List[Dict]:
    """Accepted bundles sharing words with ``query``, most shared query words first."""
    scan_roots = _default_roots() if roots is None else roots
    want = _words(query)
    fw_want = framework.strip().lower() if framework else None
    hits: List[Dict] = []
    for run_dir, schema in accepted_bundles(scan_roots):
        if domain and schema.get("domain") != domain:
            continue
        try:  # a malformed bundle is skipped, not fatal to the search
            fw = _schema_framework(schema)
            if fw_want:
                meta = schema.get("metadata") or {}
                env_pkg = str(meta.get("framework_env_class") or "").split(":", 1)[0].split(".", 1)[0].lower()
                dom = str(schema.get("domain") or "").lower()
                recorded = str(schema.get("framework") or meta.get("framework") or "").lower()
                if recorded:  # inference from the env class or domain only when unrecorded
                    if recorded != fw_want and fw.lower() != fw_want:
                        continue
                elif fw.lower() != fw_want and env_pkg != fw_want and dom != fw_want:
                    continue
            text = describe(schema)
        except (AttributeError, TypeError, ValueError):
            continue
        shared = want & _words(text)
        if want and not shared:
            continue
        hits.append({
            "score": round(len(shared) / max(len(want), 1), 3),
            "run_dir": str(run_dir),
            "task_name": str(schema.get("task_name") or ""),
            "domain": str(schema.get("domain") or ""),
            "framework": fw,
            "language_instruction": str(schema.get("language_instruction") or ""),
        })
    hits.sort(key=lambda h: (-h["score"], h["task_name"]))
    return hits[:limit]


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("query", help="words or a description of the behavior to evaluate")
    parser.add_argument(
        "--root", action="append", type=Path,
        help="directory of bundles (repeatable; default: existing results/sessions and results/runs)",
    )
    parser.add_argument("--domain", help="filter to an exact domain identifier (e.g. kitchen_robocasa)")
    parser.add_argument(
        "--framework",
        help="filter to a framework name, case-insensitive (e.g. roboeval, libero, molmospaces, robocasa)",
    )
    parser.add_argument("--limit", type=int, default=20, help="maximum number of hits to return (default: 20)")
    parser.add_argument("--json", action="store_true", help="emit results as JSON")
    args = parser.parse_args(argv)
    hits = search(
        args.query,
        args.root,
        domain=args.domain,
        framework=args.framework,
        limit=args.limit,
    )
    if args.json:
        print(json.dumps(hits, indent=1))
    else:
        for h in hits:
            print(
                f"{h['score']:.2f}  {h['domain']:<16} {h['task_name']:<44} "
                f"{h['language_instruction']}\n      {h['run_dir']}"
            )
    return 0 if hits else 1


if __name__ == "__main__":
    raise SystemExit(main())
