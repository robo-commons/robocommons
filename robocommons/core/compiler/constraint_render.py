"""Safe rendering of the constraint check templates.

:func:`render_check_body` fills a kind's template from a predicate's params.
Each placeholder is filled by type (resolved handle, numeric literal, number
list, checked identifier), never by pasting the raw string, and
:func:`assert_safe_predicate_body` then checks that the result is a pure read.
"""
from __future__ import annotations

import ast
from contextlib import suppress
import string
import textwrap
from typing import Any, Dict, Optional

# Partial-module import by design: constraint_templates imports this module
# at its END, after every name below exists.
from robocommons.core.compiler.constraint_templates import (
    canon_ref,
    get_template,
    match_asset_instance,
)

# The author picks a `kind` and the template owns the call form, so a wrong-arity
# predicate call cannot be written. The expander renders from the same templates
# and defaults.

# Placeholders are filled by type, never by raw substitution: through str.format
# a numeric `tol` could carry `__import__(...)`.
_COLLECTION_HANDLE_FIELDS = frozenset({"props"})         # iterated -> must be a list
_SINGLE_HANDLE_FIELDS = frozenset({
    "surface", "top", "bottom", "prop", "container", "articulated",
    "reference",                                         # beside(prop, reference)
})                                                       # one prop -> reject a list
_NUMERIC_FIELDS = frozenset({"tol", "threshold", "tol_mult", "sep_mult"})
_QUAT_FIELDS = frozenset({"target_quat"})
# World direction 3-vectors (the `reads` camera view_dir), filled like quats.
_VECTOR_FIELDS = frozenset({"face_dir"})
_DIRECTION_FIELDS = frozenset({"direction"})
# Discovered method names (identifier-checked) and per-prop content sequences
# (repr'd string lists), both stamped from the asset's marks or plan data.
_METHOD_FIELDS = frozenset({"verify"})
_CONTENT_SEQ_FIELDS = frozenset({"labels"})
_NUMERIC_DEFAULTS = {"tol": 0.1, "threshold": 0.8, "tol_mult": 4.0, "sep_mult": 6.0}


def _numeric_default(kind: str, name: str) -> float:
    """Default for a numeric field; ``state_closed`` uses ``threshold`` 0.1."""
    if kind == "state_closed" and name == "threshold":
        return 0.1
    return _NUMERIC_DEFAULTS[name]
# Author-declared roles (not class names) that mark a support surface, for {table_ref}.
_SURFACE_ROLES = frozenset({"surface", "support_surface", "table", "workspace"})
# Calls a predicate body may never make (arbitrary code or side effects).
_DANGEROUS_CALL_NAMES = frozenset({
    "__import__", "exec", "eval", "compile", "open", "globals", "locals", "vars",
    "setattr", "delattr", "getattr", "input", "breakpoint", "memoryview",
    "__build_class__", "system", "popen",
})


def resolve_handle_reference(ref: Any, asset_descs) -> str:
    """Resolve a reference (``"all_cubes"``, a handle, a role or a class name)
    to ``self.<handle>``, or ``self.<handle>[i]`` for ``<handle>_N``. Accepts
    any objects with ``handle_name`` and ``role``. Raises ``ValueError`` when
    ``ref`` is not a string or matches no asset; the raw string is never
    returned, since it would render as an undefined name."""
    if not isinstance(ref, str):
        raise ValueError(
            f"constraint reference must be a string handle, got "
            f"{type(ref).__name__}: {ref!r}"
        )
    # Match by handle, role or class name (see match_asset).
    a, index = match_asset_instance(ref, asset_descs)
    if a is not None:
        suffix = f"[{index}]" if index is not None else ""
        return f"self.{a.handle_name}{suffix}"
    raise ValueError(f"reference {ref!r} matches no asset handle or role")


def _count_of(expr: str, asset_descs) -> int:
    """The declared count of the asset whose handle the ``self.<handle>`` expr names."""
    handle = expr[len("self."):] if expr.startswith("self.") else expr
    if "[" in handle:
        return 1
    for a in asset_descs:
        if a.handle_name == handle:
            return int(getattr(a, "count", 1) or 1)
    return 1


def _numeric_fill(value: Any, kind: str, field_name: str) -> str:
    """Coerce a numeric placeholder to a float literal (``repr(float)``).
    Anything else, including NaN and infinity, raises, so ``str.format``
    cannot inject code."""
    try:
        v = ast.literal_eval(value) if isinstance(value, str) else value
        num = float(v)
    except Exception as exc:
        raise ValueError(
            f"{kind}: field {field_name!r} must be a numeric literal, got "
            f"{value!r}"
        ) from exc
    if num != num or num in (float("inf"), float("-inf")):
        raise ValueError(f"{kind}: field {field_name!r} must be finite, got {num!r}")
    return repr(num)


def _quat_fill(value: Any, kind: str, field_name: str) -> str:
    """Coerce a quaternion or vector placeholder to a list-of-floats literal."""
    # The interpreter's "camera" sentinel is accepted as a fixed literal, never
    # caller text. A renderer that uses it must translate it to a runtime camera
    # read, not paste it into a judge.
    if isinstance(value, str) and value.strip().lower() == "camera":
        return '"camera"'
    try:
        lit = ast.literal_eval(value) if isinstance(value, str) else value
    except Exception as exc:
        raise ValueError(
            f"{kind}: field {field_name!r} must be a numeric list literal, got "
            f"{value!r}"
        ) from exc
    if not (isinstance(lit, (list, tuple)) and lit and all(
            isinstance(x, (int, float)) and not isinstance(x, bool) for x in lit)):
        raise ValueError(
            f"{kind}: field {field_name!r} must be a non-empty numeric list, got "
            f"{value!r}"
        )
    return repr([float(x) for x in lit])


def _surface_top() -> str:
    """The base surface's contact-geom accessor: the framework's ``surface_top_accessor``, else ``table_top``.

    Predicate call names live in the template text and change by registering a
    template; only this injected accessor needs a framework hook."""
    try:
        from robocommons.core.framework import active_framework
        acc = getattr(active_framework(), "surface_top_accessor", None)
        name = acc() if callable(acc) else acc
        return name or "table_top"
    except Exception:
        return "table_top"


def _resolve_table_ref(params: Dict[str, Any], asset_descs, kind: str) -> str:
    """The support surface (``self.<handle>``) for stacked_on's base-support clause.

    Uses the ``table`` param, else an asset with a surface role, else a measured
    flat surface that is not the stack's top or bottom. Raises ValueError if none."""
    if params.get("table"):
        return resolve_handle_reference(params["table"], asset_descs)
    for a in asset_descs:
        if getattr(a, "role", None) in _SURFACE_ROLES:
            return f"self.{a.handle_name}"
    # Fallback: a measured flat surface (tray, plate) outside the stack.
    with suppress(Exception):
        from robocommons.assets.research.measured_affordances import measure_asset_affordances
        _skip = {canon_ref(params.get("top", "")), canon_ref(params.get("bottom", ""))}
        for a in asset_descs:
            cls = getattr(a, "cls", "") or ""
            hn = getattr(a, "handle_name", "")
            if not cls or canon_ref(hn) in _skip or canon_ref(cls) in _skip:
                continue
            if measure_asset_affordances(cls).get("placement_kind") == "surface":
                return f"self.{hn}"
    raise ValueError(
        f"{kind}: needs a support surface for its 'not on the surface' clause but "
        f"no asset has a surface role ({sorted(_SURFACE_ROLES)}) and no 'table' "
        f"param was given. Declare a surface asset (by role) or author the "
        f"predicate via rendered_code."
    )


def _template_fields(tmpl: str) -> set:
    """The set of ``{placeholder}`` names a template actually uses (escaped ``{{``
    are ignored)."""
    return {fn for _, fn, _, _ in string.Formatter().parse(tmpl) if fn}


def resolve_surface_ref(ref: str, canon_key: str, asset_descs) -> str:
    """The ``{surface_ref}`` for ``on_surface``: the resolved ``self.<handle>``,
    returned unchanged.

    ``placement_ops.is_on`` takes the support object itself, so a Table, tray
    or plate all use the bare handle. ``_fill_field`` and the expander's
    ``_render_predicate_template`` both call this so they render the same
    text. ``canon_key`` and ``asset_descs`` are unused."""
    return ref


def render_base_support(bottom_ref: str, table_ref: str) -> str:
    """The ``{base_support}`` clause of ``stacked_on``, an
    ``is_on(<bottom>, <table>) and`` prefix to its main check.

    It requires the stack's base to rest on the support surface, so a tower
    knocked off the table fails. ``is_on`` requires support from below, so a
    base leaning on a rim fails too. Callers emit it only when
    ``bottom_is_base`` and pass resolved refs; ``_fill_field`` and the
    expander share it so both render the same text."""
    return f"is_on({bottom_ref}, {table_ref}) and "


def _fill_field(kind: str, name: str, params: Dict[str, Any], asset_descs) -> str:
    """The typed substitution for one template placeholder. Raises
    ``ValueError`` for a value of the wrong type or an unknown placeholder."""
    if name in _COLLECTION_HANDLE_FIELDS:
        val = params.get(name)
        # A list of handles fills a list literal; a string ('all_cubes') is one reference.
        if isinstance(val, (list, tuple)):
            exprs = [resolve_handle_reference(v, asset_descs) for v in val]
            return "[" + ", ".join(exprs) + "]"
        expr = resolve_handle_reference(val, asset_descs)
        # A single prop must be wrapped so `for p in {props}` always iterates.
        return expr if _count_of(expr, asset_descs) > 1 else f"[{expr}]"
    if name in _SINGLE_HANDLE_FIELDS:
        expr = resolve_handle_reference(params.get(name), asset_descs)
        if _count_of(expr, asset_descs) > 1:
            raise ValueError(
                f"{kind}: field {name!r} expects a single prop but role "
                f"{params.get(name)!r} resolves to a list — index the element or "
                f"author via rendered_code."
            )
        return expr
    if name in _NUMERIC_FIELDS:
        return _numeric_fill(params.get(name, _numeric_default(kind, name)), kind, name)
    if name in _QUAT_FIELDS:
        return _quat_fill(params.get(name), kind, name)
    if name in _VECTOR_FIELDS:
        # +Z (readable from above) until ir_builder stamps the real view direction.
        return _quat_fill(params.get(name, [0.0, 0.0, 1.0]), kind, name)
    if name in _DIRECTION_FIELDS:
        from robocommons.core.direction_semantics import (
            PLANAR_RELATIVE_TOKENS,
            RELATIVE_TOKENS,
        )
        from robocommons.core.placement_ops._shared import _WORLD_DIRECTIONS
        val = str(params.get(name, "+y") or "+y").strip().lower()
        allowed = (set(_WORLD_DIRECTIONS) - RELATIVE_TOKENS) \
            | set(PLANAR_RELATIVE_TOKENS)
        if val not in allowed:
            raise ValueError(
                f"{kind}: direction {val!r} is not one of {sorted(allowed)}")
        return repr(val)
    if name in _METHOD_FIELDS:
        # A discovered method name; must be a plain public identifier.
        val = str(params.get(name, "") or "")
        if not val.isidentifier() or val.startswith("_"):
            raise ValueError(
                f"{kind}: field {name!r} must be a discovered public method "
                f"identifier, got {val!r} — the provisioner stamps it from the "
                f"asset's idiom marks; missing means discovery declined.")
        return val
    if name in _CONTENT_SEQ_FIELDS:
        # Per-prop content zipped against {props}: short printable strings, repr'd.
        val = params.get(name)
        if not isinstance(val, (list, tuple)) or not val:
            raise ValueError(
                f"{kind}: field {name!r} must be a non-empty content list — "
                f"the provisioner stamps it; missing means discovery declined.")
        items = []
        for x in val:
            s = str(x)
            if len(s) > 8 or not s.isprintable():
                raise ValueError(
                    f"{kind}: content item {s!r} is not a short printable "
                    f"string")
            items.append(repr(s))
        return "[" + ", ".join(items) + "]"
    if name == "orientation":
        # A token from the resolver's vocabulary or a selector quat, under either
        # the `orientation` or the `target_quat` param.
        val = params.get("orientation", params.get("target_quat"))
        if isinstance(val, str):
            from robocommons.core.placement_ops import (
                ORIENTATION_TOKENS, _norm_orientation_token,
            )
            tok = _norm_orientation_token(val)
            if tok not in ORIENTATION_TOKENS:
                raise ValueError(
                    f"{kind}: orientation token {val!r} is not one of "
                    f"{sorted(ORIENTATION_TOKENS)} (and is not a quat list)"
                )
            return repr(tok)
        return _quat_fill(val, kind, "orientation")
    if name == "surface_ref":
        # Single-source bare-handle surface ref (see resolve_surface_ref).
        return resolve_surface_ref(
            resolve_handle_reference(params.get("surface"), asset_descs),
            canon_ref(params.get("surface")), asset_descs,
        )
    if name == "table_ref":
        return _resolve_table_ref(params, asset_descs, kind)
    if name == "base_support":
        # The stack base must rest on the surface. Omitted for a mid-tower pair
        # (bottom_is_base False), whose support another decl asserts.
        if not params.get("bottom_is_base", True):
            return ""
        return render_base_support(
            resolve_handle_reference(params.get("bottom"), asset_descs),
            _resolve_table_ref(params, asset_descs, kind),
        )
    if name == "any_prop":
        # Read as ``self.{any_prop}[0]``, so prefer a multi-count list over a
        # single prop such as a table, which is not subscriptable.
        _multi = [a for a in asset_descs if int(getattr(a, "count", 1) or 1) > 1]
        if _multi:
            return _multi[0].handle_name
        if asset_descs:
            return asset_descs[0].handle_name
        # Raise, so the plan goes to the authoring model, rather than emit a
        # handle that may not exist.
        raise ValueError(
            f"{kind}: field {name!r} has no resolvable prop in asset_descs — "
            f"cannot render a group-gap reference; declining to free-form.")
    if name == "partition":
        pb = params.get("partition_by", "color")
        if not (isinstance(pb, str) and pb.isidentifier()):
            raise ValueError(
                f"{kind}: partition_by must be an identifier, got {pb!r}"
            )
        return pb
    if name == "check_opts":
        # Optional keywords for is_oriented / is_rotated, emitted only when the
        # constraint sets them, so placement and check use the same settings.
        opts = []
        if "tolerance" in params:
            opts.append("tol_deg=" + _numeric_fill(params["tolerance"], kind, "tolerance"))
        if kind == "rotated" and "signed" in params:
            if type(params["signed"]) is not bool:
                raise ValueError(f"{kind}: signed must be a boolean, got {params['signed']!r}")
            opts.append(f"signed={params['signed']!r}")
        return "".join(", " + o for o in opts)
    if name == "degrees":
        # rotated kind: numeric world-z yaw literal.
        d = params.get("degrees")
        if not (isinstance(d, (int, float)) and not isinstance(d, bool)):
            raise ValueError(
                f"{kind}: degrees must be a number, got {d!r}"
            )
        return repr(float(d))
    raise ValueError(f"{kind}: unrecognized template placeholder {name!r}")


def assert_safe_predicate_body(body: str, name: str = "") -> None:
    """Raise ``ValueError`` unless a ``_check`` body is a pure boolean read.

    Rejects nested def or class, imports, lambdas, ``del``/``global``/
    ``nonlocal``, dunder attributes, assignment to ``self.<attr>``, and calls
    in ``_DANGEROUS_CALL_NAMES`` (``__import__``, ``exec``, ``eval``,
    ``open``, ``getattr``, ``system`` and others). Applied both to
    template-rendered bodies and to authored ``rendered_code``."""
    wrapped = "def _p(self):\n" + textwrap.indent(body, "    ")
    try:
        tree = ast.parse(wrapped)
    except SyntaxError as exc:
        raise ValueError(
            f"predicate {name!r} body is not valid python (line {exc.lineno}: "
            f"{exc.msg})"
        ) from exc
    fn = tree.body[0]
    for node in ast.walk(fn):
        if node is fn:
            continue
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            raise ValueError(
                f"predicate {name!r} body declares a nested function {node.name!r} "
                f"— not allowed (method-injection vector)."
            )
        if isinstance(node, ast.ClassDef):
            raise ValueError(f"predicate {name!r} body declares a class — not allowed.")
        if isinstance(node, (ast.Import, ast.ImportFrom)):
            raise ValueError(f"predicate {name!r} body contains an import — not allowed.")
        if isinstance(node, ast.Lambda):
            raise ValueError(f"predicate {name!r} body uses a lambda — not allowed.")
        if isinstance(node, (ast.Delete, ast.Global, ast.Nonlocal)):
            raise ValueError(f"predicate {name!r} body uses del/global/nonlocal — not allowed.")
        if isinstance(node, ast.Attribute) and isinstance(node.attr, str) \
                and node.attr.startswith("__"):
            raise ValueError(
                f"predicate {name!r} body accesses dunder attribute {node.attr!r} "
                f"— not allowed."
            )
        if isinstance(node, ast.Call):
            f = node.func
            callee = (f.id if isinstance(f, ast.Name)
                      else f.attr if isinstance(f, ast.Attribute) else None)
            if callee in _DANGEROUS_CALL_NAMES:
                raise ValueError(
                    f"predicate {name!r} body calls {callee!r} — not allowed "
                    f"(arbitrary-code / side-effect)."
                )
        if isinstance(node, (ast.Assign, ast.AugAssign, ast.AnnAssign)):
            targets = node.targets if isinstance(node, ast.Assign) else [node.target]
            for t in targets:
                if isinstance(t, ast.Attribute) and isinstance(t.value, ast.Name) \
                        and t.value.id == "self":
                    raise ValueError(
                        f"predicate {name!r} body assigns to self.{t.attr} — a "
                        f"_check must be a pure read, not a mutation."
                    )


def render_check_body(kind: str, params: Optional[Dict[str, Any]] = None,
                      asset_descs=(), *, predicate_template: Optional[str] = None) -> str:
    """The body of a goal predicate's ``_check`` method (statements at zero
    indent, no ``def`` line), rendered from the template for ``kind``.

    ``predicate_template`` replaces the registered template's source (native
    orientation uses this). Placeholders are filled by type, never by the
    raw string, and the body is checked with :func:`assert_safe_predicate_body`.
    Raises ``ValueError`` for an unknown kind, an unresolved handle, a count
    mismatch, a non-numeric numeric field or an unsafe body."""
    template = get_template(kind)  # raises on unknown
    params = dict(params or {})
    source = predicate_template if predicate_template is not None else template.predicate_template
    fields = _template_fields(source)
    # A single-prop field whose role has count > 1 ("two strawberries in the
    # bin") renders as all(...) over the list. Only one such field: two would
    # need a pairing with no sound meaning.
    fanout: list = []
    fill: Dict[str, str] = {}
    for f in fields:
        if f in _SINGLE_HANDLE_FIELDS and not fanout:
            try:
                expr = resolve_handle_reference(params.get(f), asset_descs)
            except ValueError:
                expr = None
            if expr is not None and _count_of(expr, asset_descs) > 1:
                fanout.append(("_e0", expr))
                fill[f] = "_e0"
                continue
        fill[f] = _fill_field(kind, f, params, asset_descs)
    try:
        full = source.format(**fill)
    except KeyError as exc:  # pragma: no cover — fields come from the template
        raise ValueError(
            f"constraint template {kind!r} references missing placeholder {exc}."
        ) from exc
    body = _extract_check_body(full)
    if fanout:
        stmt = body.strip()
        if "\n" in stmt or not stmt.startswith("return "):
            raise ValueError(
                f"{kind}: a counted role cannot fan out over a multi-statement "
                f"template — index the element or author via rendered_code."
            )
        var, lst = fanout[0]
        body = f"return all(({stmt[len('return '):]}) for {var} in {lst})"
    assert_safe_predicate_body(body, kind)
    return body


def _extract_check_body(full_def: str, name: Optional[str] = None) -> str:
    """The dedented body of a rendered ``def _check...(self):`` template.

    With ``name``, only ``def _check_<name>(`` is stripped; otherwise any
    ``def _check`` followed by ``(`` or ``_`` (not ``def _checkpoint``). Other defs
    stay for the sanitizer to reject. A bare body is returned as is."""
    lines = full_def.splitlines()
    for i, ln in enumerate(lines):
        s = ln.lstrip()
        if name is not None:
            matched = s.startswith(f"def _check_{name}(")
        else:
            matched = s.startswith("def _check") and len(s) > 10 and s[10] in "(_"
        if matched:
            return textwrap.dedent("\n".join(lines[i + 1:])).strip("\n")
    return textwrap.dedent(full_def).strip("\n")


def needs_partition_helper(kind: str) -> bool:
    """True if the kind's template calls ``self._partition_by_<dim>()``
    (``groups_compact``, ``groups_separated``). The compiler generates that
    helper, and ``derive_layout`` lowers these predicates to a ``cluster_by``
    op."""
    try:
        return "_partition_by_" in get_template(kind).predicate_template
    except ValueError:
        return False
