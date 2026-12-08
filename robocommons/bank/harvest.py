"""Harvest learned code patterns from accepted task code.

For each asset class, :func:`harvest_code_patterns` collects the statements in
the task's functions that use one of the class's novel methods and records
them, with the run's evidence, in a :class:`CodePatternStore`, which handles
promotion after repeated runs."""
from __future__ import annotations

import ast
from typing import Dict, List, Optional

from robocommons.core.env import genv
from robocommons.bank.code_patterns import CodePatternEntry, CodePatternStore
from robocommons.assets.fingerprint import surface_hash

_TRACE = genv("IDIOM_TRACE", "1") != "0"


def _trace(line: str) -> None:
    if _TRACE:
        import sys
        print(f"[idiom][harvest] {line}", file=sys.stderr, flush=True)


def _novel_method_names(class_name: str) -> Dict[str, List[str]]:
    """{class_name: [novel method names]} — empty when unresolvable."""
    from robocommons.assets.asset_introspector import introspect_asset
    from robocommons.assets.resolve import resolve_prop_class

    cls, _ = resolve_prop_class(class_name)
    if cls is None:
        return {}
    report = introspect_asset(cls)
    names = [m.name for m in report.novel_methods]
    return {class_name: names} if names else {}


class _NovelCallCollector(ast.NodeVisitor):
    """Collect statements directly in a function body that reference any
    target method name as an attribute."""

    def __init__(self, targets: frozenset) -> None:
        self.targets = targets
        self.hits: List[ast.stmt] = []
        self.methods_seen: set = set()

    def visit_FunctionDef(self, node: ast.FunctionDef) -> None:
        for stmt in node.body:
            found = [
                sub.attr for sub in ast.walk(stmt)
                if isinstance(sub, ast.Attribute) and sub.attr in self.targets
            ]
            if found:
                self.hits.append(stmt)
                self.methods_seen.update(found)
        self.generic_visit(node)

    visit_AsyncFunctionDef = visit_FunctionDef  # type: ignore[assignment]


def harvest_code_patterns(
    code: str,
    asset_classes: List[str],
    run_id: str,
    *,
    intent: str = "",
    store: Optional[CodePatternStore] = None,
    evidence: Optional[dict] = None,
) -> List[CodePatternEntry]:
    """Record, per class in ``asset_classes``, the statements of ``code`` using its novel methods.

    Keeps up to 12 statements per class. Returns the recorded entries; empty
    when the code uses no novel API or does not parse.
    """
    from robocommons.assets.resolve import resolve_prop_class

    store = store or CodePatternStore()
    try:
        tree = ast.parse(code)
    except SyntaxError as exc:
        _trace(f"skip run={run_id}: code unparseable ({exc})")
        return []

    recorded: List[CodePatternEntry] = []
    for class_name in dict.fromkeys(asset_classes):
        novel = _novel_method_names(class_name).get(class_name, [])
        if not novel:
            continue
        collector = _NovelCallCollector(frozenset(novel))
        collector.visit(tree)
        if not collector.hits:
            continue
        snippet_lines: List[str] = []
        for stmt in collector.hits[:12]:  # cap — idioms are minimal shapes
            try:
                snippet_lines.append(ast.unparse(stmt))
            except Exception:
                continue
        if not snippet_lines:
            continue
        cls, _ = resolve_prop_class(class_name)
        from robocommons.assets.asset_introspector import introspect_asset
        report = introspect_asset(cls)
        used = sorted(collector.methods_seen)
        entry = CodePatternEntry(
            asset_class=class_name,
            # Registered capabilities only, never inferred labels.
            capabilities=sorted(list(report.capabilities_registered)),
            intent_pattern=f"compose {'+'.join(used)}",
            snippet="\n".join(dict.fromkeys(snippet_lines)),
            surface_hash=surface_hash(cls),
            novel_methods_used=used,
        )
        saved = store.record_evidence(
            entry, run_id, extra={**(evidence or {}), "intent": intent[:200]},
        )
        recorded.append(saved)
        _trace(
            f"recorded class={class_name} methods={used} "
            f"status={saved.status} runs={len(saved.evidence)}"
        )
    return recorded


__all__ = ["harvest_code_patterns"]
