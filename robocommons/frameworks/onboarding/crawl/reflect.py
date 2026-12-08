"""Static class, signature, and AST reflection primitives for descriptor crawling.

High-level role:
  Provides import-safe object loading, MRO/method/annotation inspection, and AST
  call-site mining consumed by ``crawl.recipes``, ``crawl.draft``, and
  ``crawl.render`` before any environment is booted.

Low-level layout:
  1. Convention tables (``_MODEL_ATTRS``, ``_DATA_ATTRS``, ``_HANDLE_ATTRS``,
     ``_ASSET_PATH_ATTRS``, ``_MGR_SINGULAR``) and ``_EMIT`` render-kind dispatch.
  2. Object import and MRO inspection (``_import_obj``, ``_callable_names``,
     ``_abstract_method_names``, ``_init_assigned_attrs``, ``_returns_a_value``,
     ``_reset_respawns``, ``_native_reset_pose_fields``, ``_stub_signature``,
     ``_trivial_return``).
  3. Object-manager, Protocol, and import-line helpers (``_manager_attr``,
     ``_fetch_method``, ``_protocol_members``, ``_import_line``).
  4. Example constructor call mining (``_find_ctor_call``), scanning function
     bodies first and falling back to module top-level / ``__main__`` blocks.
"""
from __future__ import annotations

from contextlib import suppress
import importlib
import inspect
from typing import Any, Optional


# Env attributes the harness reads by convention; only class-level properties
# can be confirmed without instantiating the env.
_MODEL_ATTRS = ("mj_model", "model")             # raw_model fallback order
_DATA_ATTRS = ("current_data", "data")           # raw_data fallback order
_HANDLE_ATTRS = ("current_data", "physics", "mj_data", "data")  # physics_handle
_ASSET_PATH_ATTRS = ("_model_path", "xml_path", "asset_path", "mjcf_path")
# The env attr the measured_prop_for body-id fallback expects (singular).
_MGR_SINGULAR = "object_manager"

# How render_descriptor_draft emits each field; unlisted fields become a
# zero-arg method returning the value ("method0").
_EMIT = {
    "name": "attr",
    "uri_scheme": "attr",
    "is_target_env": "is_target",
    "physics_handle": "method_env",       # return env.<value>
    "step_physics": "method_env_n",       # env.<value>(int(n_steps))
    "framework_imports": "imports",
    "codegen_preamble": "preamble",
    "raw_model": "ptr_comment",
    "raw_data": "ptr_comment",
    "resolve_body_id": "body_id",
    "env_hooks": "env_hooks",
    "settle": "settle_raw",
    "build_probe_env": "probe_env",
    "asset_mjcf": "asset_ptr",
    "asset_root": "path_root",
    "preset_root": "path_root",
    "camera_geometry": "camera_mod",
    "framework_api_block": "api_block",
    "prop_package": "prop_pkg",
    "instantiate_env": "instantiate",
    "build_from_config": "registry",      # optional member, not in the Protocol
    "scene_preset": "scene_preset",       # renders scene_for_preset (optional)
    "emit_companions": "companions",      # optional member, not in the Protocol
    "clone_native_subtree": "clone_native",  # optional member, not in the Protocol
    "sandbox_pythonpath": "pkg_root",
}


def _import_obj(path: str) -> Optional[Any]:
    """``'pkg.mod:Class'`` or ``'pkg.mod.Class'`` → the object, or ``None``."""
    if not path:
        return None
    try:
        import sys
        mod_name, name = path.split(":", 1) if ":" in path else path.rsplit(".", 1)
        mod = importlib.import_module(mod_name)
        obj = getattr(mod, name, None)
        if obj is not None:
            return obj
        # Support decorators that register a class in a module-visible dict
        # without returning the class (e.g. LIBERO's @register_problem -> TASK_MAPPING).
        owners = [mod, *(sys.modules.get(getattr(v, "__module__", "") or "")
                         for v in vars(mod).values())]
        for owner in dict.fromkeys(o for o in owners if o is not None):
            for val in vars(owner).values():
                if isinstance(val, dict):
                    for key in (name, name.lower()):
                        cand = val.get(key)
                        if isinstance(cand, type) and cand.__name__ == name:
                            return cand
        return None
    except Exception:
        return None


def _callable_names(cls) -> set:
    try:
        return {n for n, _ in inspect.getmembers(cls, callable)}
    except Exception:
        return set()


def _abstract_method_names(cls) -> list:
    """The abstract methods a subclass has to override to instantiate ``cls``."""
    try:
        return sorted(getattr(cls, "__abstractmethods__", ()) or ())
    except Exception:
        return []


def _returns_a_value(fn) -> bool:
    """True if ``fn`` returns a value other than None (e.g. a gym reset's ``(obs, info)``)."""
    import ast
    import textwrap
    try:
        tree = ast.parse(textwrap.dedent(inspect.getsource(fn)))
    except (OSError, TypeError, SyntaxError, ValueError):
        return False
    for node in ast.walk(tree):
        if isinstance(node, ast.Return) and node.value is not None:
            if not (isinstance(node.value, ast.Constant) and node.value.value is None):
                return True
    return False


def _reset_respawns(fn) -> bool:
    """True if ``fn`` re-runs the sim reset (``self._env.reset()``, ``mj_resetData``).

    Such a reset undoes an earlier placement, so it must not run after placing."""
    import ast
    import textwrap
    try:
        tree = ast.parse(textwrap.dedent(inspect.getsource(fn)))
    except (OSError, TypeError, SyntaxError, ValueError):
        return False
    for node in ast.walk(tree):
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute):
            f = node.func
            if f.attr == "reset" and isinstance(f.value, ast.Attribute) \
                    and f.value.attr in ("_env", "env"):
                return True
            if f.attr.startswith("mj_reset") or f.attr in ("reset_data", "resetData"):
                return True
    return False


def _native_reset_pose_fields(cls) -> Optional[tuple[str, str]]:
    """Names of the class-level position and quaternion fields ``reset`` passes to ``set_pose``.

    Matches ``set_pose(self.<pos>, self.<quat>)`` where the class defaults are
    3 and 4 long and the quaternion is identity (wxyz). Returns ``(pos, quat)``
    only when exactly one pair matches, else None."""
    import ast
    import textwrap
    try:
        tree = ast.parse(textwrap.dedent(inspect.getsource(cls.reset)))
    except (AttributeError, OSError, TypeError, SyntaxError):
        return None
    candidates = set()
    for node in ast.walk(tree):
        if not (isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute)
                and node.func.attr == "set_pose" and len(node.args) == 2):
            continue
        if not all(isinstance(arg, ast.Attribute) and isinstance(arg.value, ast.Name)
                   and arg.value.id == "self" for arg in node.args):
            continue
        fields = tuple(arg.attr for arg in node.args)
        with suppress(AttributeError, TypeError):
            if (tuple(len(getattr(cls, name)) for name in fields) == (3, 4)
                    and tuple(getattr(cls, fields[1])) == (1, 0, 0, 0)):
                candidates.add(fields)
    return next(iter(candidates)) if len(candidates) == 1 else None


def _stub_signature(fn) -> str:
    """``fn``'s parameter list as names only, so a stub references no unimported types."""
    try:
        parts = []
        for p in inspect.signature(fn).parameters.values():
            if p.kind is p.VAR_POSITIONAL:
                parts.append("*" + p.name)
            elif p.kind is p.VAR_KEYWORD:
                parts.append("**" + p.name)
            else:
                parts.append(p.name)
        return "(" + ", ".join(parts) + ")"
    except (TypeError, ValueError):
        return "(self, *args, **kwargs)"


def _empty_construction(cls) -> Optional[str]:
    """An import-and-construct stub body for a class buildable with no data, else None.

    Applies when ``cls`` has no required ctor args, or one sequence-like arg
    (passed ``[]``). Abstract methods returning such a class (molmo's
    SensorSuite) need a real instance; returning None crashes the eval loop."""
    if not isinstance(cls, type):
        return None
    mod = getattr(cls, "__module__", None)
    qual = getattr(cls, "__qualname__", getattr(cls, "__name__", None))
    if not mod or not qual or "." in qual or mod in ("builtins", None):
        return None  # nested/local/builtin — not safely importable by a flat name
    try:
        params = list(inspect.signature(cls.__init__).parameters.values())[1:]  # drop self
    except (TypeError, ValueError):
        return None
    required = [p for p in params
                if p.default is inspect.Parameter.empty
                and p.kind in (p.POSITIONAL_ONLY, p.POSITIONAL_OR_KEYWORD, p.KEYWORD_ONLY)]
    imp = f"from {mod} import {qual}"
    if not required:
        return f"{imp}\n    return {qual}()"
    if len(required) == 1:
        ann = str(getattr(required[0], "annotation", "")).lower()
        if any(k in ann for k in ("sequence", "list", "tuple", "iterable", "collection")):
            return f"{imp}\n    return {qual}([])"
    return None


def _trivial_return(fn) -> str:
    """A trivial ``return`` line matching ``fn``'s return annotation, for an abstract-method stub.

    str gives "", arrays batch zeros, bool False, int 0, float 0.0, a
    constructible class an empty instance, else None. ``np`` comes from the
    codegen preamble."""
    try:
        ann = inspect.signature(fn).return_annotation
    except (TypeError, ValueError):
        ann = inspect.Signature.empty
    if ann is inspect.Signature.empty or ann is None:
        return "return None"
    # Resolve string annotations (from __future__ import annotations) to classes.
    if isinstance(ann, str):
        with suppress(Exception):
            import typing
            ann = typing.get_type_hints(fn).get("return", ann)
    s = (ann if isinstance(ann, str) else getattr(ann, "__name__", str(ann))).lower()
    if s == "str" or s.startswith("str"):
        return 'return ""'
    if "ndarray" in s or "array" in s or s.startswith("np."):
        # Zeros of size n_batch (default 1) for abstract reward/array methods during evaluation.
        return "return np.zeros(int(getattr(self._env, 'n_batch', 1)), dtype=np.float32)"
    if "bool" in s:
        return "return False"
    if s == "int":
        return "return 0"
    if s == "float":
        return "return 0.0"
    built = _empty_construction(ann)  # a constructible framework class (e.g. SensorSuite)
    if built:
        return built
    return "return None"


def _has(cls, attr: str) -> bool:
    try:
        return cls is not None and hasattr(cls, attr)
    except Exception:
        return False


def _first_attr(cls, cands) -> Optional[str]:
    """First name in ``cands`` present on ``cls`` (no instantiation), else None."""
    return next((a for a in cands if _has(cls, a)), None)


def _init_assigned_attrs(cls) -> set[str]:
    """Attribute names assigned as ``self.<attr> = ...`` across ``cls``'s MRO ``__init__`` methods."""
    import ast
    import textwrap
    found: set[str] = set()
    for base in (getattr(cls, "__mro__", (cls,)) if cls is not None else ()):
        init_fn = base.__dict__.get("__init__") if hasattr(base, "__dict__") else None
        if init_fn is None:
            continue
        try:
            tree = ast.parse(textwrap.dedent(inspect.getsource(init_fn)))
        except (OSError, TypeError, SyntaxError, ValueError):
            continue
        for node in ast.walk(tree):
            targets = (
                node.targets if isinstance(node, ast.Assign)
                else [node.target] if isinstance(node, ast.AnnAssign)
                else ()
            )
            for tgt in targets:
                if (isinstance(tgt, ast.Attribute)
                        and isinstance(tgt.value, ast.Name)
                        and tgt.value.id == "self"):
                    found.add(tgt.attr)
    return found


def _mro_annotations(cls) -> dict:
    """Class-level annotations across the MRO (e.g. ``object_managers: list[ObjectManager]``)."""
    anns: dict = {}
    for c in (getattr(cls, "__mro__", (cls,)) if cls is not None else ()):
        anns.update(getattr(c, "__annotations__", {}) or {})
    return anns


def _manager_attr(env_cls) -> Optional[str]:
    """The env's object-manager attribute name, preferring the plural (batched) one."""
    anns = _mro_annotations(env_cls)
    return next((nm for nm in ("object_managers", "object_manager")
                 if nm in anns or _has(env_cls, nm)), None)


def _fetch_method(mgr_cls) -> Optional[str]:
    """The manager's fetch-objects-by-type method the ``preset_get`` hook calls."""
    return next((nm for nm in ("get_objects_of_type", "get_objects", "get_object")
                 if _has(mgr_cls, nm)), None)


def _current_index_attr(env_cls) -> Optional[str]:
    """A batched env's active-batch index attribute, so preset fetch uses that batch.

    None means batch 0."""
    return next((nm for nm in ("current_batch_index", "current_index", "active_index")
                 if _has(env_cls, nm)), None)


def _protocol_members() -> set:
    """Every FrameworkDescriptor Protocol member, so the crawl can stub each unresolved one."""
    try:
        from robocommons.core.framework import FrameworkDescriptor
        attrs = getattr(FrameworkDescriptor, "_get_protocol_attrs", None)
        return set(attrs()) if attrs else {
            n for n in dir(FrameworkDescriptor) if not n.startswith("_")}
    except Exception:
        return set()


def _top(cls) -> Optional[str]:
    mod = getattr(cls, "__module__", "") or ""
    return mod.split(".")[0] or None


def _import_line(cls) -> Optional[str]:
    import sys
    mod_name = getattr(cls, "__module__", None)
    name = getattr(cls, "__name__", None)
    if not (mod_name and name):
        return None
    with suppress(Exception):
        mod = importlib.import_module(mod_name)
        if getattr(mod, name, None) is None:
            owners = [mod, *(sys.modules.get(getattr(v, "__module__", "") or "")
                             for v in vars(mod).values())]
            for owner in dict.fromkeys(o for o in owners if o is not None):
                for d_name, val in vars(owner).items():
                    if isinstance(val, dict):
                        for key in (name, name.lower()):
                            if val.get(key) is cls:
                                return (f"import {mod_name}; "
                                        f"from {owner.__name__} import {d_name}; "
                                        f"{name} = {d_name}[{key!r}]")
    return f"from {mod_name} import {name}"


def _call_name(func) -> Optional[str]:
    import ast
    if isinstance(func, ast.Name):
        return func.id
    if isinstance(func, ast.Attribute):
        return func.attr
    return None


def _top_level_nodes(stmts):
    """Yield AST nodes from module top-level statements (including ``if __name__ == '__main__':``),
    without descending into nested function or class definitions."""
    import ast
    stack = list(reversed(stmts))
    while stack:
        cur = stack.pop()
        if isinstance(cur, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            continue
        yield cur
        for child in reversed(list(ast.iter_child_nodes(cur))):
            if not isinstance(child, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                stack.append(child)


def _find_ctor_call(example_roots, param_names, target_names):
    """The richest standalone env construction call in the example roots, or None.

    Scans function bodies first; if none contain a matching constructor call,
    falls back to module top-level and ``if __name__ == "__main__":`` statements.
    A call matches by target class name or by at least 3 kwargs shared with the
    env's ``__init__`` (tests often call through a variable). Returns
    ``(score, call, import_map, locals_map)``; locals_map holds the enclosing
    scope's ``name = expr`` assignments for one-hop inlining."""
    import ast
    import os
    from robocommons.assets.construction_recipe import _collect_imports

    parsed_files = []
    for root in example_roots or ():
        if not root or not os.path.isdir(str(root)):
            continue
        for dp, dirs, files in os.walk(str(root)):
            dirs.sort()
            for fn in sorted(files):
                if not fn.endswith(".py"):
                    continue
                fpath = os.path.join(dp, fn)
                try:
                    tree = ast.parse(open(fpath, encoding="utf-8").read())
                except Exception:
                    continue
                parsed_files.append((os.path.abspath(fpath), tree, _collect_imports(tree)))

    def _score_nodes(nodes, imports, fpath):
        locs = {}
        node_list = list(nodes)
        for stmt in node_list:
            if (isinstance(stmt, ast.Assign) and len(stmt.targets) == 1
                    and isinstance(stmt.targets[0], ast.Name)):
                locs[stmt.targets[0].id] = stmt.value
        local_best = None
        for node in node_list:
            if not isinstance(node, ast.Call):
                continue
            names = {k.arg for k in node.keywords if k.arg}
            for k in node.keywords:
                if k.arg is None and isinstance(k.value, ast.Name):
                    dval = locs.get(k.value.id)
                    if isinstance(dval, ast.Dict):
                        names |= {
                            dk.value for dk in dval.keys
                            if isinstance(dk, ast.Constant) and isinstance(dk.value, str)
                        }
            if not names:
                continue
            is_target = _call_name(node.func) in target_names
            overlap = len(names & param_names)
            if not (is_target or overlap >= 3):
                continue
            # A kwarg reading `self` (sampler-bound, e.g. MolmoSpaces) is not liftable.
            if any(isinstance(x, ast.Name) and x.id == "self"
                   for k in node.keywords
                   for x in ast.walk(k.value)):
                continue
            score = len(names) + (10 if is_target else overlap)
            if local_best is None or score > local_best[0]:
                node._module_file = fpath
                local_best = (score, node, imports, locs)
        return local_best

    best = None
    for fpath, tree, imports in parsed_files:
        for fnode in ast.walk(tree):
            if not isinstance(fnode, (ast.FunctionDef, ast.AsyncFunctionDef)):
                continue
            cand = _score_nodes(ast.walk(fnode), imports, fpath)
            if cand is not None and (best is None or cand[0] > best[0]):
                best = cand
    if best is not None:
        return best

    # Fallback: module top-level / `if __name__ == "__main__":` statements.
    for fpath, tree, imports in parsed_files:
        cand = _score_nodes(_top_level_nodes(tree.body), imports, fpath)
        if cand is not None and (best is None or cand[0] > best[0]):
            best = cand
    return best
