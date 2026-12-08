"""AST checks that authored code actually reads asset identity on its success path.

:func:`success_result_methods` lists the attribute calls whose results can
reach the success method's return value; phase 5 uses it to require a
declared label verifier there.

:func:`check_observability_contract` applies two rules to each subject the
code constructs:

  rule 1  an identity observer or verifier call affects the success value.
  rule 2  an orientation-dependent subject passes one of its direction
          parameters as an explicit keyword argument.
"""
from __future__ import annotations

import ast
from typing import Any, Dict, List, Tuple


def _called_attr_names(tree: ast.AST) -> Dict[str, List[ast.Call]]:
    """{method_name: [Call nodes]} for every attribute call in the code."""
    out: Dict[str, List[ast.Call]] = {}
    for node in ast.walk(tree):
        if isinstance(node, ast.Call) and isinstance(
            node.func, ast.Attribute,
        ):
            out.setdefault(node.func.attr, []).append(node)
    return out


def success_result_methods(tree: ast.AST) -> set[str]:
    """Names of attribute calls whose results can reach the success method's return value.

    Follows assignments inside each method and ``self.<m>()`` calls between
    methods of the first class that defines the success entrypoint.
    """
    for cls in (n for n in ast.walk(tree) if isinstance(n, ast.ClassDef)):
        methods = {n.name: n for n in cls.body
                   if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef))}
        from robocommons.validation.success_traceability import success_entrypoint
        entry = success_entrypoint()
        if entry not in methods:
            continue
        direct: Dict[str, set[str]] = {}
        for name, fn in methods.items():
            names: set[str] = set()
            attrs: set[str] = set()
            calls: set[str] = set()

            def add_refs(node: ast.AST) -> None:
                names.update(n.id for n in ast.walk(node)
                             if isinstance(n, ast.Name))
                attrs.update(n.attr for n in ast.walk(node)
                             if isinstance(n, ast.Attribute)
                             and isinstance(n.value, ast.Name)
                             and n.value.id == "self")
                calls.update(n.func.attr for n in ast.walk(node)
                             if isinstance(n, ast.Call)
                             and isinstance(n.func, ast.Attribute))

            for node in ast.walk(fn):
                if isinstance(node, ast.Return) and node.value is not None:
                    add_refs(node.value)
                elif isinstance(node, ast.If) and any(
                        isinstance(child, ast.Return)
                        for child in (*node.body, *node.orelse)):
                    add_refs(node.test)
            changed = True
            while changed:
                changed = False
                for node in ast.walk(fn):
                    if isinstance(node, ast.Assign):
                        targets, value = node.targets, node.value
                    elif isinstance(node, ast.AnnAssign) and node.value is not None:
                        targets, value = [node.target], node.value
                    elif (isinstance(node, ast.Expr)
                          and any(isinstance(n, ast.Name)
                                  and n.id != "self" and n.id in names
                                  for n in ast.walk(node.value))):
                        before = (len(names), len(attrs), len(calls))
                        add_refs(node.value)
                        changed |= before != (len(names), len(attrs), len(calls))
                        continue
                    else:
                        continue
                    target_names = {t.id for t in targets
                                    if isinstance(t, ast.Name)}
                    target_attrs = {t.attr for t in targets
                                    if isinstance(t, ast.Attribute)
                                    and isinstance(t.value, ast.Name)
                                    and t.value.id == "self"}
                    if not (target_names & names or target_attrs & attrs):
                        continue
                    before = (len(names), len(attrs), len(calls))
                    add_refs(value)
                    changed |= before != (len(names), len(attrs), len(calls))
            direct[name] = calls

        closed = {name: set(calls) for name, calls in direct.items()}
        changed = True
        while changed:
            changed = False
            for name, calls in closed.items():
                expanded = set(calls)
                for called in calls & methods.keys():
                    expanded.update(closed.get(called, ()))
                if expanded != calls:
                    closed[name] = expanded
                    changed = True
        return closed.get(entry, set())
    return set()


def check_observability_contract(
    code: str, subjects: List[Dict[str, Any]],
) -> Tuple[bool, List[str]]:
    """Check ``code`` against the contract; return ``(ok, violations)``.

    ``subjects`` is ``[{class_name, observers, verifiers, oriented, dir_api}, ...]``;
    an empty list passes, and so does a subject whose class the code never
    constructs.
    """
    if not subjects:
        return True, []
    try:
        tree = ast.parse(code)
    except SyntaxError as exc:
        return False, [f"code unparseable: {exc}"]

    calls = _called_attr_names(tree)
    # Plan assets are the whole domain, so a subject binds only when the code
    # constructs that class.
    constructed = {
        node.func.id
        for node in ast.walk(tree)
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name)
    } | {
        node.func.attr
        for node in ast.walk(tree)
        if isinstance(node, ast.Call)
        and isinstance(node.func, ast.Attribute)
    }
    result_methods = success_result_methods(tree)
    violations: List[str] = []
    for s in subjects:
        cls = s.get("class_name", "?")
        if cls not in constructed:
            continue  # asset not used by this task — vacuously ok
        identity_api = list(s.get("observers", [])) + list(
            s.get("verifiers", []),
        )
        used = [n for n in identity_api if n in result_methods]
        if not used:
            violations.append(
                f"{cls}: no identity observer/verifier affects the returned "
                "success value — group "
                f"membership must be READ via one of {sorted(identity_api)}, "
                f"never via construction-time lists alone."
            )
            continue  # rule 2 is meaningless until identity is read
        if s.get("oriented"):
            dir_api: Dict[str, str] = dict(s.get("dir_api", {}) or {})
            threaded = False
            for method, param in dir_api.items():
                for call in calls.get(method, []):
                    if any(kw.arg == param for kw in call.keywords):
                        threaded = True
                        break
                if threaded:
                    break
            if not threaded:
                expects = "; ".join(
                    f"{m}(..., {p}=<view primary_face_dir>)"
                    for m, p in sorted(dir_api.items())
                ) or "(no direction-parameterized API introspected)"
                violations.append(
                    f"{cls}: identity is ORIENTATION-DEPENDENT but no "
                    f"call threads a direction kwarg — orient/verify "
                    f"toward the viewer explicitly: {expects}. The "
                    f"probe proved default-direction verification does "
                    f"not certify camera visibility."
                )
    return not violations, violations


__all__ = ["check_observability_contract", "success_result_methods"]
