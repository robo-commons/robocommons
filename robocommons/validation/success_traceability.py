"""Traceability guard for authored ``_success()`` predicates.

Success parameters must come from the instruction or the manifest, not from the
author's own solution: a predicate anchored on a literal layout table only
confirms the goal the author staged. Free parameters fit at check time ("make a
circle" is ``∃ center, radius: all cubes on it``), and scalar tolerances, axis
vectors and colours stay legal. The guard flags literal tables of >= 3
coordinate tuples, and comparisons with a literal pose, reachable from the
success call graph, inline or via a class constant.

Modes, from ``SUCCESS_TRACEABILITY`` read through ``genv`` (a ``ROBOCOMMONS_``
or ``ROBOEVAL_`` prefix):
  - ``warn`` (default): telemetry only; verdicts are unchanged.
  - ``enforce``: phase 1 fails with FORBIDDEN_PATTERN.
  - ``off``: skip entirely.
"""
from __future__ import annotations

import ast
from contextlib import suppress
from dataclasses import dataclass
from typing import List, Optional, Set

from robocommons.validation.checks_static import _reachable_methods


# A layout table is >= _MIN_TABLE_ROWS 2- or 3-element numeric literals with at
# least one non-integer value (an all-int grid of counts is not a pose).
_MIN_TABLE_ROWS = 3


def _numeric_literal(node: ast.AST) -> Optional[float]:
    if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)) \
            and not isinstance(node.value, bool):
        return float(node.value)
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.USub, ast.UAdd)):
        inner = _numeric_literal(node.operand)
        return inner if inner is None else (-inner if isinstance(node.op, ast.USub) else inner)
    return None


def _coord_shaped(node: ast.AST) -> Optional[List[float]]:
    """A 2/3-length tuple/list of numeric literals, else None."""
    if not isinstance(node, (ast.Tuple, ast.List)):
        return None
    if len(node.elts) not in (2, 3):
        return None
    vals = [_numeric_literal(e) for e in node.elts]
    if any(v is None for v in vals):
        return None
    return [v for v in vals if v is not None]


def _is_layout_table(node: ast.AST) -> bool:
    """A literal list/tuple of >= _MIN_TABLE_ROWS coordinate-shaped rows with
    at least one non-integer value (pose-like, not a count grid)."""
    if not isinstance(node, (ast.Tuple, ast.List)):
        return False
    rows = [_coord_shaped(e) for e in node.elts]
    rows = [r for r in rows if r is not None]
    if len(rows) < _MIN_TABLE_ROWS:
        return False
    return any(v != int(v) for r in rows for v in r)


def _pose_like(node: ast.AST) -> bool:
    """A coordinate-shaped literal with at least one non-integer value.

    (0, 0, 1) axis vectors and integer grids stay legal; (0.42, -0.17)
    target positions do not."""
    coords = _coord_shaped(node)
    return coords is not None and any(v != int(v) for v in coords)


def _is_anchor_comparison(node: ast.AST) -> bool:
    """State compared with, or subtracted from, a literal pose.

    The single-target form of a solution-anchored check:
    ``np.allclose(pos, (x, y, z))``, ``norm(xy - (x, y))``,
    ``pos == (x, y, z)``."""
    if isinstance(node, ast.Call):
        fn = node.func
        fname = (fn.attr if isinstance(fn, ast.Attribute)
                 else fn.id if isinstance(fn, ast.Name) else "")
        if fname in ("allclose", "isclose", "array_equal"):
            return any(_pose_like(a) for a in node.args)
    if isinstance(node, ast.BinOp) and isinstance(node.op, (ast.Sub, ast.Add)):
        return _pose_like(node.left) or _pose_like(node.right)
    if isinstance(node, ast.Compare):
        return _pose_like(node.left) or any(
            _pose_like(c) for c in node.comparators)
    return False


@dataclass
class TraceabilityFinding:
    line: int
    detail: str


def success_entrypoint() -> str:
    """The active framework's success method name, else ``_success``.

    Read from ``lifecycle_entrypoints()``, as ``structural_gates`` does.
    Frameworks rename it (molmospaces uses ``judge_success``), and an AST
    check keyed on the wrong name would find nothing."""
    try:
        from robocommons.core.framework import lifecycle_entrypoints
        return lifecycle_entrypoints().get("success_entrypoint") or "_success"
    except Exception:
        return "_success"


def stage_check_prefix() -> str:
    """The active framework's per-predicate check-method prefix, else ``_check_``.

    A hardcoded prefix would make scanners match nothing and report clean, so
    tool descriptions and handlers all read it here."""
    try:
        from robocommons.core.framework import lifecycle_entrypoints
        return lifecycle_entrypoints().get("stage_check_prefix") or "_check_"
    except Exception:
        return "_check_"


def evaluate_success_with_trace(env, entrypoint) -> tuple[bool, dict]:
    """Call the judge once; return ``(success, {check_name: observed bool})``.

    A profiler records the return value of each check method
    (:func:`stage_check_prefix`) and the bool returned by any method the judge
    calls directly, on the judge's own object, which may sit behind an env
    wrapper. Checks are not called separately. A recorded check need not
    decide the verdict: the judge may OR them.
    """
    import sys

    checks = {}
    prefix = stage_check_prefix()
    owner = getattr(entrypoint, "__self__", env)
    entry_code = getattr(entrypoint, "__code__", None)
    previous = sys.getprofile()

    def record(frame, event, value):
        if previous is not None:
            previous(frame, event, value)
        if (event == "return" and frame.f_locals.get("self") is owner
                and frame.f_code is not entry_code
                and not frame.f_code.co_name.startswith("<")
                and (frame.f_code.co_name.startswith(prefix)
                     or (isinstance(value, bool) and frame.f_back is not None
                         and frame.f_back.f_code is entry_code))):
            with suppress(TypeError, ValueError):  # not a boolean condition; do not invent a false leaf
                checks[frame.f_code.co_name] = bool(value)

    sys.setprofile(record)
    try:
        return bool(entrypoint()), checks
    finally:
        sys.setprofile(previous)


def _success_call_graph(cls: ast.ClassDef) -> Set[str]:
    """Names of methods reachable from the success entrypoint via ``self.<m>()``."""
    methods = {n.name: n for n in cls.body
               if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef))}
    return _reachable_methods(methods, success_entrypoint())


def scan_solution_anchored(code: str) -> List[TraceabilityFinding]:
    """Findings for author-anchored layout tables in the success call graph."""
    try:
        tree = ast.parse(code)
    except SyntaxError:
        return []  # phase 1's own syntax gate owns this failure
    findings: List[TraceabilityFinding] = []
    for cls in [n for n in ast.walk(tree) if isinstance(n, ast.ClassDef)]:
        reach = _success_call_graph(cls)
        if not reach:
            continue
        methods = {n.name: n for n in cls.body
                   if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef))}
        # class-level constants that hold a layout table
        table_consts: Set[str] = set()
        for stmt in cls.body:
            targets = []
            if isinstance(stmt, ast.Assign):
                targets, value = stmt.targets, stmt.value
            elif isinstance(stmt, ast.AnnAssign) and stmt.value is not None:
                targets, value = [stmt.target], stmt.value
            else:
                continue
            if _is_layout_table(value):
                for t in targets:
                    if isinstance(t, ast.Name):
                        table_consts.add(t.id)
        for name in reach:
            fn = methods.get(name)
            if fn is None:
                continue
            for node in ast.walk(fn):
                if _is_anchor_comparison(node):
                    findings.append(TraceabilityFinding(
                        line=getattr(node, "lineno", fn.lineno),
                        detail=(
                            f"success path ({cls.name}.{name}) compares state "
                            f"against a literal coordinate — an author-chosen "
                            f"target position is not instruction-traceable; "
                            f"quantify over free parameters instead"),
                    ))
                elif _is_layout_table(node):
                    findings.append(TraceabilityFinding(
                        line=getattr(node, "lineno", fn.lineno),
                        detail=(
                            f"literal layout table in success path "
                            f"({cls.name}.{name}) — success parameters must "
                            f"be instruction/manifest-traceable, or free "
                            f"parameters fit at check time (e.g. best-fit "
                            f"circle), never author-chosen geometry"),
                    ))
                elif (isinstance(node, ast.Attribute)
                      and isinstance(node.value, ast.Name)
                      and node.value.id in ("self", cls.name)
                      and node.attr in table_consts):
                    findings.append(TraceabilityFinding(
                        line=getattr(node, "lineno", fn.lineno),
                        detail=(
                            f"success path ({cls.name}.{name}) reads "
                            f"class-level layout table {node.attr!r} — "
                            f"author-chosen geometry anchoring the predicate"),
                    ))
                elif (isinstance(node, ast.Name) and node.id in table_consts):
                    findings.append(TraceabilityFinding(
                        line=getattr(node, "lineno", fn.lineno),
                        detail=(
                            f"success path ({cls.name}.{name}) reads "
                            f"class-level layout table {node.id!r} — "
                            f"author-chosen geometry anchoring the predicate"),
                    ))
    # dedup by (line, first 40 chars)
    seen: Set[tuple] = set()
    out = []
    for f in findings:
        key = (f.line, f.detail[:40])
        if key not in seen:
            seen.add(key)
            out.append(f)
    return out


def traceability_mode() -> str:
    """``warn`` (default), ``enforce`` or ``off``, from ``genv("SUCCESS_TRACEABILITY")``."""
    from robocommons.core.env import genv
    mode = (genv("SUCCESS_TRACEABILITY", "warn") or "warn").strip().lower()
    return mode if mode in ("warn", "enforce", "off") else "warn"
