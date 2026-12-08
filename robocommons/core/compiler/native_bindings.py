"""Compile-time checks for orientation goals built with a framework's own API.

A framework opts in by returning code expressions from
``orientation_codegen()``. The compiler wraps them in task-local methods
(:mod:`native_orientation`) and never adds methods or dependencies to the
framework. Nothing here starts a simulator or a model.
"""
from __future__ import annotations

import ast
import importlib
import inspect
import math

from robocommons.core.compiler.compiler_tables import CompileError

_REQUIRED = {"quaternion", "position", "stable_poses", "place", "settle", "support", "contact"}
_ARGUMENTS = {name: name for name in ("prop", "surface", "quat", "position")}


def uses_native_orientation(ir) -> bool:
    from robocommons.core.framework import active_framework
    fw = active_framework()
    style = getattr(fw, "placement_style", lambda: None)()
    return style != "measured_raw" and (
        any(op.op in {"orient", "rotate"} for op in ir.layout)
        or any(p.kind in {"oriented", "rotated"} for p in ir.plan.predicates))


def orientation_bindings(framework):
    getter = getattr(framework, "orientation_codegen", None)
    if not callable(getter):
        return None
    try:
        bindings = getter()
        if bindings is None:
            return None
        if not isinstance(bindings, dict):
            raise ValueError("expected a mapping")
        missing = _REQUIRED - bindings.keys()
        if missing:
            raise ValueError(f"missing native bindings: {sorted(missing)}")
        for key in _REQUIRED | ({"height"} if "height" in bindings else set()):
            value = bindings[key]
            if not isinstance(value, str) or not value.strip():
                raise ValueError(f"{key} must be a nonempty native code expression")
            ast.parse(value.format(**_ARGUMENTS))
        imports = bindings.get("imports", [])
        if not isinstance(imports, (list, tuple)) or not all(isinstance(s, str) for s in imports):
            raise ValueError("imports must be a list of native import statements")
        helpers = bindings.get("helpers", [])
        if not isinstance(helpers, (list, tuple)) or not all(isinstance(s, str) for s in helpers):
            raise ValueError("helpers must be a list of task-local native method definitions")
        for helper in helpers:
            ast.parse(helper)
        return bindings
    except Exception as exc:
        raise CompileError(f"orientation_codegen native API contract: {exc}") from exc


def validate_orientation_bindings(ir, bindings):
    """Check, before any simulation, that each oriented prop's class has the
    methods and signatures the ``place`` binding calls.

    Also rejects pre-completed orientation goals and orient or rotate ops
    with ``settle=False``. Raises CompileError."""
    completed = set(ir.plan.initial_state.subgoals_satisfied or [])
    if any(index in completed and pred.kind in {"oriented", "rotated"}
           for index, pred in enumerate(ir.plan.predicates)):
        raise CompileError("Pre-completed orientation goals need an explicit reference distinct from "
                           "the settled reset; native orientation templates use reset-relative goals. "
                           "Preserve this initial-state clause with native authoring.")
    calls = [node for node in ast.walk(ast.parse(bindings["place"].format(**_ARGUMENTS)))
             if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute)
             and isinstance(node.func.value, ast.Name) and node.func.value.id == "prop"]
    for op in ir.layout:
        if op.op not in {"orient", "rotate"}:
            continue
        if not op.settle:
            raise CompileError("Native orientation lowering requires settle=True to verify candidates.")
        source = ir.source_for(op.prop_role)
        try:
            cls = getattr(importlib.import_module(source.import_path), source.cls)
            for call in calls:
                method = inspect.getattr_static(cls, call.func.attr)
                inspect.signature(method).bind(
                    object(), *[object() for _ in call.args],
                    **{kw.arg: object() for kw in call.keywords})
        except (ImportError, AttributeError, TypeError, ValueError) as exc:
            raise CompileError(
                f"Native orientation API mismatch for {source.import_path}:{source.cls}: {exc}. "
                "Repair the descriptor binding or use native authoring; this is not physical infeasibility.") from exc


def orientation_predicate_template(kind, params):
    """The native check template for ``kind``, or None if it has none.

    ``on_surface``, ``oriented`` and ``rotated`` get one; field validation
    still happens in ``render_check_body``. Raises ValueError for a
    ``tolerance`` outside (0, 90) degrees or a non-bool ``signed``."""
    if kind == "on_surface":
        return ("def _check_on_surface(self):\n"
                "    return all(self._orientation_on(p, {surface_ref}) for p in {props})")
    if kind not in {"oriented", "rotated"}:
        return None
    tolerance = params.get("tolerance", 8.0)
    if (isinstance(tolerance, bool) or not isinstance(tolerance, (int, float))
            or not math.isfinite(tolerance) or not 0 < tolerance < 90):
        raise ValueError("orientation tolerance must be a finite angle in degrees between 0 and 90")
    signed = params.get("signed", False)
    if type(signed) is not bool:
        raise ValueError("rotated signed must be boolean")
    request = "{degrees}" if kind == "rotated" else "{orientation}"
    return (f"def _check_{kind}(self):\n"
            f"    return self._orientation_check({{prop}}, {request}, "
            f"rotated={kind == 'rotated'}, tolerance={float(tolerance)!r}, signed={signed})")


def orientation_controls(ir, op):
    """The ``tolerance`` (degrees) and ``signed`` settings for an orient or
    rotate op.

    Taken from the op's goal predicate so construction and check agree;
    defaults 8.0 and False. Raises CompileError if the op sets a value that
    disagrees with the predicate."""
    from robocommons.core.compiler.layout_solver import _role_for_ref
    kind = 'rotated' if op.op == 'rotate' else 'oriented'
    controls = {'tolerance': 8.0, 'signed': False}
    for pred in ir.plan.predicates:
        if pred.kind == kind and _role_for_ref(pred.params.get('prop'), ir.sources) == op.prop_role:
            controls.update({key: pred.params[key] for key in controls if key in pred.params})
    for key in controls:
        if key in (op.params or {}):
            if controls[key] != op.params[key] and any(
                    pred.kind == kind and key in pred.params
                    and _role_for_ref(pred.params.get('prop'), ir.sources) == op.prop_role
                    for pred in ir.plan.predicates):
                raise CompileError(f"Orientation layout {key} disagrees with its goal predicate")
            controls[key] = op.params[key]
    orientation_predicate_template(kind, controls)  # validate types/ranges before emitting literals
    controls['tolerance'] = float(controls['tolerance'])
    return controls


def verified_orientation_reads(cls, framework, reachable):
    """Goal kinds the class measures through unmodified compiler-emitted
    orientation methods.

    Scans the ``reachable`` methods for calls to ``_orientation_on``,
    ``_orientation_check`` or ``_orientation_flat`` and returns the matching
    kinds (``on_surface``, ``oriented``, ``rotated``, ``flat_initial``).
    Returns an empty set unless every orientation method and descriptor
    helper matches the compiler's template AST exactly; a method name alone
    never counts. This is static: it says nothing about physical behavior.
    """
    methods = {node.name: node for node in cls.body
               if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))}
    def self_calls(method):
        return [node for node in ast.walk(method) if isinstance(node, ast.Call)
                and isinstance(node.func, ast.Attribute)
                and isinstance(node.func.value, ast.Name) and node.func.value.id == "self"]
    calls = [call for name in reachable for call in self_calls(methods[name])]
    if not any(call.func.attr in {"_orientation_on", "_orientation_check", "_orientation_flat"} for call in calls):
        return set()
    from robocommons.core.compiler.native_orientation import native_orientation_methods

    try:
        bindings = orientation_bindings(framework)
        if bindings is None:
            return set()
        templates = native_orientation_methods(bindings) + list(bindings.get("helpers", []))
        expected = {method.name: method for text in templates
                    for method in ast.parse(text).body if isinstance(method, ast.FunctionDef)}
    except (CompileError, SyntaxError, ValueError, TypeError):
        return set()
    if any(name not in methods or ast.dump(methods[name]) != ast.dump(template)
           for name, template in expected.items()):
        return set()
    # A class/instance assignment must not replace a verified method, nor may
    # the descriptor helper depend on an unverified task-local override.
    for node in ast.walk(cls):
        if isinstance(node, ast.Attribute) and isinstance(node.ctx, ast.Store):
            if isinstance(node.value, ast.Name) and node.value.id == "self" and node.attr in expected:
                return set()
    for node in cls.body:
        if isinstance(node, (ast.Assign, ast.AnnAssign)):
            targets = node.targets if isinstance(node, ast.Assign) else [node.target]
            if any(isinstance(part, ast.Name) and part.id in expected
                   for target in targets for part in ast.walk(target)):
                return set()
    if any(call.func.attr in methods and call.func.attr not in expected
           for method in expected.values() for call in self_calls(method)):
        return set()
    kinds = set()
    for call in calls:
        if call.func.attr == "_orientation_flat" and "_orientation_flat" in reachable:
            kinds.add("flat_initial")
        elif call.func.attr == "_orientation_on":
            kinds.add("on_surface")
        elif call.func.attr == "_orientation_check":
            rotated = next((kw.value for kw in call.keywords if kw.arg == "rotated"), None)
            if isinstance(rotated, ast.Constant) and type(rotated.value) is bool:
                kinds.add("rotated" if rotated.value else "oriented")
    return kinds
