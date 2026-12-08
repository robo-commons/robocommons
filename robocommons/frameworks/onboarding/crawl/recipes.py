"""Mine a new framework's source and example files for boot recipes during onboarding.

Each ``discover_*`` function reads source with ``ast`` and returns the
evidence one descriptor member needs, or None when there is none:
``instantiate_env`` from a constructor call (``discover_construction_recipe``,
which also imports the env class to read its signature) or a gym-style
``make`` call (``discover_make_recipe``); ``build_from_config`` from a
registered config (``discover_registry_recipe``); ``emit_companions`` from the
map an eval loop dispatches tasks through (``discover_eval_dispatch_recipe``).
``crawl.draft`` turns the results into a descriptor draft.

Sections, in order: constructor and ``make`` recipes; registered-config
recipes; the eval-dispatch map; drafting ``scene_for_preset`` from a
constructor or ``make`` recipe; smaller facts the draft reads from the
examples and the package (example roots, extra base classes, common imports,
the camera module, MRO names).
"""
from __future__ import annotations

from contextlib import suppress
from typing import Optional

from robocommons.frameworks.onboarding.crawl.reflect import (
    _call_name,
    _find_ctor_call,
    _import_line,
    _import_obj,
    _top,
    _top_level_nodes,
)


# ── Booting from a constructor or make call ──────────────────────────────────


def discover_construction_recipe(env_class_path, example_roots,
                                 *, task_class_path=None):
    """Lift an ``instantiate_env`` body from an env construction in the framework's examples.

    The boot settings (action mode, robot, config) are read from example code.
    The call is found by ``_find_ctor_call`` (class name or shared kwargs);
    locals it reads are inlined (``obs = ObservationConfig(...)``) and a
    ``seed``/``start_seed`` kwarg takes the ``seed`` argument of
    ``instantiate_env``. Returns a dict with ``imports``, ``body``, ``target``
    and ``line``, plus ``mode="ctor"``, ``call_expr``, ``ctor_import``,
    ``call_kwargs`` and ``local_lines`` for ``_draft_scene_preset``. Returns
    None when no call can be lifted, for example when the constructor
    arguments read ``self`` (a sampler builds the env)."""
    import ast
    import inspect
    env_cls = _import_obj(env_class_path)
    task_cls = _import_obj(task_class_path) if task_class_path else None
    targets = {c.__name__ for c in (env_cls, task_cls) if c is not None}
    if not targets:
        return None
    try:
        params = set(inspect.signature(env_cls.__init__).parameters) - {"self"}
    except (TypeError, ValueError):
        params = set()
    best = _find_ctor_call(example_roots, params, targets)
    if best is None:
        return None
    _score, call, imports, locs = best

    used: set = set()
    needed_locals: dict = {}

    def _scan(expr):
        for n in ast.walk(expr):
            if not isinstance(n, ast.Name) or n.id in ("cls", "self", "seed"):
                continue
            used.add(n.id)
            if n.id in locs and n.id not in needed_locals:
                needed_locals[n.id] = locs[n.id]
                _scan(locs[n.id])

    kw_lines: list = []
    call_kwargs: dict = {}
    for kw in call.keywords:
        if kw.arg is None:
            if isinstance(kw.value, ast.Name) and isinstance(locs.get(kw.value.id), ast.Dict):
                dnode = locs[kw.value.id]
                for dk, dv in zip(dnode.keys, dnode.values):
                    if not (isinstance(dk, ast.Constant) and isinstance(dk.value, str) and dv is not None):
                        continue
                    kname = dk.value
                    if kname in ("start_seed", "seed"):
                        kw_lines.append(f"{kname}=int(seed)")
                        call_kwargs[kname] = "int(seed)"
                    else:
                        src_v = ast.unparse(dv)
                        kw_lines.append(f"{kname}={src_v}")
                        call_kwargs[kname] = src_v
                        _scan(dv)
            continue
        if kw.arg in ("start_seed", "seed"):
            kw_lines.append(f"{kw.arg}=int(seed)")   # instantiate_env's seed argument
            call_kwargs[kw.arg] = "int(seed)"
            continue
        src_v = ast.unparse(kw.value)
        kw_lines.append(f"{kw.arg}={src_v}")
        call_kwargs[kw.arg] = src_v
        _scan(kw.value)

    # An inlined local that reads `self` cannot run standalone.
    if any(isinstance(n, ast.Name) and n.id == "self"
           for expr in needed_locals.values() for n in ast.walk(expr)):
        return None
    # Dependencies of dependencies were found later; reverse so they come first.
    local_lines = [f"{name} = {ast.unparse(expr)}"
                   for name, expr in reversed(list(needed_locals.items()))]
    imps = [f"from {imports[n]} import {n}" for n in sorted(used)
            if n in imports and n not in needed_locals]
    body = ("\n".join(local_lines) + ("\n" if local_lines else "")
            + "env = cls(\n    " + ",\n    ".join(kw_lines) + ",\n)\n"
            + "env.reset()\nreturn env")
    return {"imports": imps, "body": body,
            "target": getattr(env_cls, "__name__", "env"), "line": call.lineno,
            "module_file": getattr(call, "_module_file", None),
            # Same shape as make recipes, so _draft_scene_preset can read
            # layout/style kwargs passed to a constructor.
            "mode": "ctor",
            "call_expr": getattr(env_cls, "__name__", "env"),
            "ctor_import": (_import_line(env_cls)
                            or f"from {env_cls.__module__} import {env_cls.__name__}"),
            "call_kwargs": call_kwargs,
            "local_lines": local_lines}


def discover_make_recipe(example_roots):
    """Find a gym-style ``make("Env-Id")`` boot in the framework's examples.

    The id is registered at package import, so neither the constructor scan
    (which needs kwargs) nor the registry scan (which needs a decorated
    config) sees it. Matches calls to ``make``, ``gym_make``, ``load``,
    ``create``, ``build_env``, ``create_env`` or ``make_env`` whose env id
    resolves to a string literal and whose callee is imported or accessed on an
    imported module. When a wrapper forwards ``**kwargs`` or unpacks a local
    config dict, concrete keyword defaults from the wrapper signature or local
    dict are lifted rather than rejecting the call.

    Returns a recipe shaped like ``discover_construction_recipe``'s (``imports``
    and a ``body`` that honors a per-task ``ROBOCOMMONS_ENV_ID`` and
    ``ROBOCOMMONS_ENV_KWARGS``), so the same boot check, ledger caching and
    ``instantiate_env`` rendering apply. Returns None when there is no such
    call."""
    import ast
    import copy
    import inspect
    import os
    from robocommons.assets.construction_recipe import _collect_imports

    _MAKE_NAMES = ("make", "gym_make", "load", "create", "build_env",
                   "create_env", "make_env")

    def _param_info(fnode):
        defaults: dict = {}
        all_params: set = set()
        args = fnode.args
        pos = list(getattr(args, "posonlyargs", ())) + list(args.args)
        n_def = len(args.defaults)
        for i, p in enumerate(pos):
            all_params.add(p.arg)
            if i >= len(pos) - n_def:
                defaults[p.arg] = args.defaults[i - (len(pos) - n_def)]
        for p, d in zip(args.kwonlyargs, args.kw_defaults):
            all_params.add(p.arg)
            if d is not None:
                defaults[p.arg] = d
        if args.vararg:
            all_params.add(args.vararg.arg)
        kwarg_name = args.kwarg.arg if args.kwarg else None
        if kwarg_name:
            all_params.add(kwarg_name)
        unbound = (all_params - set(defaults)) | {"self"}
        return defaults, unbound, kwarg_name

    def _subst_names(expr, mapping):
        if not mapping:
            return expr
        if isinstance(expr, ast.Name) and expr.id in mapping:
            return copy.deepcopy(mapping[expr.id])

        class _Sub(ast.NodeTransformer):
            def visit_Name(self, n):
                if isinstance(n.ctx, ast.Load) and n.id in mapping:
                    return copy.deepcopy(mapping[n.id])
                return n

        return _Sub().visit(copy.deepcopy(expr))

    for root in example_roots or ():
        if not root or not os.path.isdir(str(root)):
            continue
        for dp, dirs, files in os.walk(str(root)):
            dirs.sort()
            for fn in sorted(files):
                if not fn.endswith(".py"):
                    continue
                path = os.path.join(dp, fn)
                try:
                    tree = ast.parse(open(path, encoding="utf-8").read())
                except Exception:
                    continue
                imports = _collect_imports(tree)

                scopes = []
                for fnode in ast.walk(tree):
                    if isinstance(fnode, (ast.FunctionDef, ast.AsyncFunctionDef)):
                        p_defs, unbound, kwarg_name = _param_info(fnode)
                        scopes.append((list(ast.walk(fnode)), p_defs, unbound, kwarg_name))
                scopes.append((list(_top_level_nodes(tree.body)), {}, {"self"}, None))

                for nodes, p_defs, unbound, kwarg_name in scopes:
                    locs: dict = {}
                    for stmt in nodes:
                        if (isinstance(stmt, ast.Assign) and len(stmt.targets) == 1
                                and isinstance(stmt.targets[0], ast.Name)):
                            locs[stmt.targets[0].id] = stmt.value
                    subst_map = {**p_defs}
                    for k_loc, v_loc in locs.items():
                        if isinstance(v_loc, ast.Constant):
                            subst_map[k_loc] = v_loc

                    for node in nodes:
                        if not isinstance(node, ast.Call):
                            continue
                        name = _call_name(node.func)
                        if not (name and name.lower() in _MAKE_NAMES):
                            continue

                        # Resolve callee import before argument lifting.
                        call_expr = imports_list = callee_mod = None
                        mod = imports.get(name)
                        if mod:
                            imports_list = [f"from {mod} import {name}"]
                            call_expr = name
                            callee_mod = mod
                        elif (isinstance(node.func, ast.Attribute)
                              and isinstance(node.func.value, ast.Name)):
                            _vid = node.func.value.id
                            _path = None
                            for imp in ast.walk(tree):
                                if isinstance(imp, ast.Import):
                                    for al in imp.names:
                                        if (al.asname
                                                or al.name.split(".")[0]) == _vid:
                                            _path = al.name
                                elif isinstance(imp, ast.ImportFrom) and imp.module:
                                    for al in imp.names:
                                        if (al.asname or al.name) == _vid:
                                            _path = f"{imp.module}.{al.name}"
                            if _path:
                                imports_list = [f"import {_path} as _entry"]
                                call_expr = f"_entry.{name}"
                                callee_mod = _path
                        if call_expr is None:
                            continue

                        # Resolve env_id from arg0 or env_name=/id= keyword / unpacked local dict.
                        env_id = None
                        pos_args = list(node.args)
                        if pos_args:
                            a0 = _subst_names(pos_args[0], subst_map)
                            if isinstance(a0, ast.Constant) and isinstance(a0.value, str):
                                env_id = a0.value
                                pos_args = pos_args[1:]
                            else:
                                continue

                        # Expand keyword arguments, lifting concrete defaults and skipping
                        # forwarded **kwargs on wrapper definitions.
                        raw_kws: list[tuple[str, ast.AST]] = []
                        liftable = True
                        for kw in node.keywords:
                            if kw.arg is None:
                                if isinstance(kw.value, ast.Name) and kw.value.id == kwarg_name:
                                    continue
                                dnode = (locs.get(kw.value.id)
                                         if isinstance(kw.value, ast.Name) else None)
                                if isinstance(dnode, ast.Dict):
                                    for dk, dv in zip(dnode.keys, dnode.values):
                                        if not (isinstance(dk, ast.Constant)
                                                and isinstance(dk.value, str)
                                                and dv is not None):
                                            liftable = False
                                            break
                                        raw_kws.append((dk.value, dv))
                                    if not liftable:
                                        break
                                    continue
                                liftable = False
                                break
                            raw_kws.append((kw.arg, kw.value))
                        if not liftable:
                            continue

                        if env_id is None:
                            for k_arg, k_val in list(raw_kws):
                                if k_arg in ("env_name", "id"):
                                    resolved_id = _subst_names(k_val, subst_map)
                                    if (isinstance(resolved_id, ast.Constant)
                                            and isinstance(resolved_id.value, str)):
                                        env_id = resolved_id.value
                                        raw_kws = [(a, v) for a, v in raw_kws if a != k_arg]
                                        break
                        if env_id is None:
                            continue

                        extra: list = []
                        call_kwargs: dict = {}
                        used_names: set = set()
                        for a in pos_args:
                            ra = _subst_names(a, subst_map)
                            if isinstance(ra, ast.Constant):
                                extra.append(repr(ra.value))
                            else:
                                liftable = False
                                break
                        if liftable:
                            for k_arg, k_val in raw_kws:
                                if k_arg in ("seed", "start_seed"):
                                    extra.append(f"{k_arg}=int(seed)")
                                    call_kwargs[k_arg] = "int(seed)"
                                    continue
                                rv = _subst_names(k_val, subst_map)
                                referenced = {
                                    x.id for x in ast.walk(rv)
                                    if isinstance(x, ast.Name) and isinstance(x.ctx, ast.Load)
                                }
                                # Reject unbound params, `self`, or unresolvable local variables.
                                bad = False
                                for ref in referenced:
                                    if ref in unbound or ref in ("args",):
                                        bad = True
                                        break
                                    if (ref not in imports
                                            and ref not in ("True", "False", "None", "int", "float",
                                                            "str", "list", "dict", "tuple", "set")):
                                        bad = True
                                        break
                                if bad:
                                    liftable = False
                                    break
                                used_names |= referenced
                                src_val = ast.unparse(rv)
                                extra.append(f"{k_arg}={src_val}")
                                call_kwargs[k_arg] = src_val
                        if not liftable:
                            continue

                        # Lift concrete keyword defaults from an imported wrapper signature
                        # even when that wrapper forwards **kwargs.
                        if callee_mod:
                            with suppress(Exception):
                                fn_obj = _import_obj(f"{callee_mod}:{name}")
                                if callable(fn_obj):
                                    sig = inspect.signature(fn_obj)
                                    for p_idx, (pname, param) in enumerate(sig.parameters.items()):
                                        if (p_idx == 0 and node.args):
                                            continue
                                        if (pname in call_kwargs
                                                or pname in ("self", "cls", "env_name", "id", "env_id")
                                                or param.kind not in (
                                                    inspect.Parameter.POSITIONAL_OR_KEYWORD,
                                                    inspect.Parameter.KEYWORD_ONLY)
                                                or param.default is inspect.Parameter.empty
                                                or param.default is None):
                                            continue
                                        if isinstance(param.default, (str, int, float, bool, list, tuple)):
                                            call_kwargs[pname] = repr(param.default)

                        for ref in sorted(used_names):
                            if ref in imports:
                                imp_ln = f"from {imports[ref]} import {ref}"
                                if imp_ln not in imports_list:
                                    imports_list.append(imp_ln)

                        tail = (", " + ", ".join(extra)) if extra else ""
                        return {
                            "mode": "make",
                            "imports": imports_list,
                            # Scanned later for scene/robot params.
                            "env_id": env_id,
                            "call_expr": call_expr,
                            "call_kwargs": call_kwargs,
                            # ROBOCOMMONS_ENV_ID / ROBOCOMMONS_ENV_KWARGS: per-task class
                            # overrides for the env id and boot kwargs.
                            "body": (
                                f'env = {call_expr}(getattr(cls, "ROBOCOMMONS_ENV_ID", '
                                f'None) or {env_id!r}{tail}, '
                                '**(getattr(cls, "ROBOCOMMONS_ENV_KWARGS", None) or {}))\n'
                                "env.reset()\nreturn env"),
                            "target": name,
                            "line": node.lineno,
                            "module_file": os.path.abspath(path),
                        }
    return None


# ── Booting from a registered config ─────────────────────────────────────────


def discover_registry_recipe(example_roots):
    """Find a config class registered as a boot recipe, for ``build_from_config``.

    Some frameworks (MolmoSpaces) have no standalone constructor to lift; a
    sampler builds the env from a registered config. Their examples declare a
    ``@register_config("Name")`` config class with a field built with a
    ``*sampler*=`` kwarg. This scans the example roots for that shape and
    returns the evidence ``build_from_config`` needs, or None (RoboEval has no
    such configs).

    The match uses shapes, not framework names: a class decorator call whose
    name starts with ``register``, takes a string literal first and is
    imported (the registry module comes from the example's own imports), on a
    class that either has a field whose call takes a ``*sampler*`` kwarg or
    has a base whose name contains "config". A module that also calls
    ``register_user_*`` asset hooks is preferred, as a self-contained recipe.
    Files are walked in sorted order, so the pick is deterministic."""
    import ast
    import importlib.util
    import os
    from robocommons.assets.construction_recipe import _collect_imports
    best = None
    for root in example_roots or ():
        if not root or not os.path.isdir(str(root)):
            continue
        for dp, dirs, files in os.walk(str(root)):
            dirs.sort()
            for fn in sorted(files):
                if not fn.endswith(".py"):
                    continue
                path = os.path.join(dp, fn)
                try:
                    tree = ast.parse(open(path, encoding="utf-8").read())
                except Exception:
                    continue
                imports = _collect_imports(tree)
                # A module that registers its own user assets is a
                # self-contained recipe; prefer it over dataset-bound ones.
                local_bonus = 2 if any(
                    isinstance(n, ast.Call) and str(_call_name(n.func) or "")
                    .startswith("register_user") for n in ast.walk(tree)) else 0
                for node in ast.walk(tree):
                    if not isinstance(node, ast.ClassDef):
                        continue
                    for dec in node.decorator_list:
                        if not (isinstance(dec, ast.Call) and dec.args):
                            continue
                        dname = _call_name(dec.func)
                        if not (dname and dname.startswith("register")):
                            continue
                        arg0 = dec.args[0]
                        if not (isinstance(arg0, ast.Constant)
                                and isinstance(arg0.value, str)):
                            continue
                        reg_mod = imports.get(dname)
                        if not reg_mod:
                            continue
                        sampler_field = sampler_kwarg = sampler_cls = None
                        for stmt in node.body:
                            val = getattr(stmt, "value", None)
                            if isinstance(stmt, ast.AnnAssign) and isinstance(
                                    stmt.target, ast.Name):
                                tgt = stmt.target.id
                            elif (isinstance(stmt, ast.Assign)
                                    and len(stmt.targets) == 1
                                    and isinstance(stmt.targets[0], ast.Name)):
                                tgt = stmt.targets[0].id
                            else:
                                continue
                            if not isinstance(val, ast.Call):
                                continue
                            for kw in val.keywords:
                                if (kw.arg and "sampler" in kw.arg
                                        and isinstance(kw.value, ast.Name)):
                                    sampler_field = tgt
                                    sampler_kwarg = kw.arg
                                    sampler_cls = kw.value.id
                        # A boot config wires a sampler or subclasses a *Config*
                        # base; this rejects decoys like @register_asset("cube").
                        baseish = any(
                            "config" in (
                                b.id if isinstance(b, ast.Name)
                                else getattr(b, "attr", "")).lower()
                            for b in node.bases)
                        if not (sampler_field or baseish):
                            continue
                        score = 2 + (3 if sampler_field else 0) + local_bonus
                        if best is not None and score <= best[0]:
                            continue
                        # Read the sampler's methods from its class; when not
                        # found the render raises NotImplementedError, not a guess.
                        s_build = s_env = None
                        s_target = sampler_cls
                        s_mod = imports.get(sampler_cls) if sampler_cls else None
                        if sampler_cls and not s_mod:
                            # Sampler defined in the example: its imported base
                            # carries the methods.
                            for cd in ast.walk(tree):
                                if not (isinstance(cd, ast.ClassDef)
                                        and cd.name == sampler_cls):
                                    continue
                                for b in cd.bases:
                                    if (isinstance(b, ast.Name)
                                            and imports.get(b.id)):
                                        s_target = b.id
                                        s_mod = imports.get(b.id)
                                        break
                        if s_mod:
                            names = _class_member_names_ast(s_mod, s_target)
                            s_build = next(
                                (m for m in ("update_scene", "build_scene",
                                             "reset_scene", "setup_scene")
                                 if m in names), None)
                            s_env = next((a for a in ("env", "_env")
                                          if a in names), None)
                        # Find the getter by AST, not import: importing runs the
                        # framework's config chain, which version skew can break.
                        getter = None
                        with suppress(Exception):
                            spec = importlib.util.find_spec(reg_mod)
                            src = open(spec.origin, encoding="utf-8").read()
                            getter = next(
                                (n.name for n in ast.walk(ast.parse(src))
                                 if isinstance(n, ast.FunctionDef)
                                 and n.name.startswith("get_")
                                 and "config" in n.name.lower()), None)
                        best = (score, {
                            "mode": "registry",
                            "config_name": arg0.value,
                            "config_class": node.name,
                            "module_file": os.path.abspath(path),
                            "registry_module": reg_mod,
                            "registry_decorator": dname,
                            "getter": getter,
                            "sampler_field": sampler_field,
                            "sampler_kwarg": sampler_kwarg,
                            "sampler_class": sampler_cls,
                            "sampler_build": s_build,
                            "sampler_env_attr": s_env,
                            "line": node.lineno,
                        })
    return best[1] if best else None


def _class_member_names_ast(module_name: str, class_name: str,
                            depth: int = 3) -> set:
    """Method and attribute names of a class, read from source without importing it.

    Follows imported base classes up to ``depth`` hops (sampler methods usually
    live on a base). Returns an empty set on failure."""
    import ast
    import importlib.util
    from robocommons.assets.construction_recipe import _collect_imports
    out: set = set()
    if depth <= 0:
        return out
    try:
        spec = importlib.util.find_spec(module_name)
        tree = ast.parse(open(spec.origin, encoding="utf-8").read())
    except Exception:
        return out
    imports = _collect_imports(tree)
    for node in ast.walk(tree):
        if not (isinstance(node, ast.ClassDef) and node.name == class_name):
            continue
        for stmt in node.body:
            if isinstance(stmt, (ast.FunctionDef, ast.AsyncFunctionDef)):
                out.add(stmt.name)
            elif isinstance(stmt, ast.AnnAssign) and isinstance(
                    stmt.target, ast.Name):
                out.add(stmt.target.id)
            elif isinstance(stmt, ast.Assign):
                for t in stmt.targets:
                    if isinstance(t, ast.Name):
                        out.add(t.id)
        for b in node.bases:
            if isinstance(b, ast.Name) and imports.get(b.id):
                out |= _class_member_names_ast(imports[b.id], b.id, depth - 1)
    return out


# ── Finding the eval-dispatch map ────────────────────────────────────────────


def discover_eval_dispatch_recipe(task_class_path, env_class_path):
    """Find the mapping a framework's eval loop dispatches tasks through, for ``emit_companions``.

    Some frameworks (MolmoSpaces) look a task up in a module-level
    ``mapping[task_identity]`` before importing its class, so an authored task
    has to register itself in that map. This scans the source of the
    framework's own task package (found from the class paths, then its top
    package; not ``example_roots``) and returns the evidence
    ``emit_companions`` needs, or None (RoboEval has no such map).

    The match uses shapes, not framework names: (i) a module-level dict
    literal (ii) whose value type is imported and has "config" in its name,
    which separates it from a same-shaped spec map, and (iii) which some class
    reads with a non-constant subscript or ``.get``. Returns a dict with
    ``gate_module``, ``mapping_name``, ``config_base``,
    ``config_base_module``, ``module_file`` and ``line``.

    # The "config" substring is the value-type gate, so a framework
    # whose config base is named otherwise (TaskSettings, EpisodeParams) is
    # missed: no companion is drafted, never a wrong one. A near-miss is logged
    # to stderr. Upgrade to a subclass-chain resolver, which needs the
    # import/exec this avoids, when such a framework appears. Also handles only
    # a dict literal, not a map filled by ``NAME[k] = Cfg`` at import."""
    import ast
    import importlib.util
    import os
    from robocommons.assets.construction_recipe import _collect_imports
    mod = (task_class_path or env_class_path or "").split(":")[0]
    if not mod:
        return None
    try:
        spec = importlib.util.find_spec(mod)
        pkg_dir = os.path.dirname(spec.origin or "")
    except Exception:
        return None
    if not pkg_dir:
        return None
    # The top package dir maps paths to dotted names and is the fallback scan root.
    top = mod.split(".")[0]
    try:
        top_dir = os.path.dirname(importlib.util.find_spec(top).origin or "")
    except Exception:
        top_dir = None
    if not top_dir:
        return None
    base = os.path.dirname(top_dir)        # the directory containing the top package
    scan_dirs = [pkg_dir]
    if top_dir not in scan_dirs:
        scan_dirs.append(top_dir)          # fallback: gate higher than task pkg
    for root in scan_dirs:
        for dp, dirs, files in os.walk(root):
            dirs.sort()
            for fn in sorted(files):
                if not fn.endswith(".py"):
                    continue
                path = os.path.join(dp, fn)
                try:
                    tree = ast.parse(open(path, encoding="utf-8").read())
                except Exception:
                    continue
                imports = _collect_imports(tree)
                for stmt in tree.body:      # module-level statements only
                    if isinstance(stmt, ast.AnnAssign) and isinstance(
                            stmt.target, ast.Name):
                        mapping_name = stmt.target.id
                    elif (isinstance(stmt, ast.Assign) and len(stmt.targets) == 1
                            and isinstance(stmt.targets[0], ast.Name)):
                        mapping_name = stmt.targets[0].id
                    else:
                        continue
                    if not isinstance(getattr(stmt, "value", None), ast.Dict):
                        continue            # (i) dict literal
                    config_base = _dict_value_config_base(stmt, ast)
                    if not (config_base and "config" in config_base.lower()):
                        if config_base and imports.get(config_base):
                            # Gate shape matches but the type lacks "config":
                            # log it so the miss is visible.
                            import sys as _sys
                            print(
                                f"[crawl][eval-dispatch] near-miss: "
                                f"{os.path.relpath(path, base)}:{stmt.lineno} "
                                f"dict {mapping_name!r} of {config_base!r} — "
                                f"value type lacks 'config'; if this IS the "
                                f"eval gate, hand-author emit_companions",
                                file=_sys.stderr, flush=True)
                        continue            # (ii) value type carries "config"
                    config_base_module = imports.get(config_base)
                    if not config_base_module:
                        continue            # import-resolvable → rejects decoys
                    # (iii) read inside some class by subscript or .get with
                    # a non-constant key (the task identity).
                    dispatched = False
                    for cd in ast.walk(tree):
                        if not isinstance(cd, ast.ClassDef):
                            continue
                        for n in ast.walk(cd):
                            if (isinstance(n, ast.Subscript)
                                    and isinstance(n.value, ast.Name)
                                    and n.value.id == mapping_name
                                    and isinstance(n.ctx, ast.Load)
                                    and not isinstance(n.slice, ast.Constant)):
                                dispatched = True
                            elif (isinstance(n, ast.Call)
                                    and isinstance(n.func, ast.Attribute)
                                    and n.func.attr == "get"
                                    and isinstance(n.func.value, ast.Name)
                                    and n.func.value.id == mapping_name
                                    and n.args
                                    and not isinstance(n.args[0], ast.Constant)):
                                dispatched = True
                            if dispatched:
                                break
                        if dispatched:
                            break
                    if not dispatched:
                        continue
                    rel = os.path.relpath(path, base)
                    gate_module = rel[:-3].replace(os.sep, ".")
                    return {"mode": "eval_dispatch",
                            "gate_module": gate_module,
                            "mapping_name": mapping_name,
                            "config_base": config_base,
                            "config_base_module": config_base_module,
                            "module_file": os.path.abspath(path),
                            "line": stmt.lineno}
    return None


def _dict_value_config_base(stmt, ast):
    """The value type named by a module-level dict assignment, else None.

    Reads ``X: dict[str, type[Base]] = {...}`` (unwrapping ``type[...]``) or,
    un-annotated, the first Name among the dict values. The caller keeps it
    only when the type name contains "config", which separates a config gate
    from a same-shaped spec map."""
    def _unwrap_index(n):
        return n.value if isinstance(n, ast.Index) else n

    def _name_of(n):
        return (n.id if isinstance(n, ast.Name)
                else getattr(n, "attr", "")) or ""

    ann = getattr(stmt, "annotation", None)
    if isinstance(ann, ast.Subscript) and _name_of(ann.value).lower() == "dict":
        sl = _unwrap_index(ann.slice)
        if isinstance(sl, ast.Tuple) and len(sl.elts) == 2:
            v = sl.elts[1]
            if (isinstance(v, ast.Subscript)
                    and _name_of(v.value).lower() == "type"):
                v = _unwrap_index(v.slice)
            if isinstance(v, ast.Name):
                return v.id
        return None                       # annotated but not dict[_, type/Name]
    val = getattr(stmt, "value", None)     # un-annotated: scan the Dict values
    if isinstance(val, ast.Dict):
        for vv in val.values:
            if isinstance(vv, ast.Name):
                return vv.id
    return None


# ── Drafting scene_for_preset from a boot recipe ─────────────────────────────


# Name fragments that mark an example kwarg as scene- or robot-selecting.
_SCENE_PARAM_FRAGMENTS = ("scene", "layout", "style", "house", "task_suite",
                          "split", "variant", "level", "arena", "map", "xml",
                          "bddl")


_ROBOT_PARAM_FRAGMENTS = ("robot", "agent", "embodiment")


def _draft_scene_preset(mk):
    """Draft the optional ``scene_for_preset`` member from a make/ctor recipe's example call.

    Literal kwargs whose names contain a scene fragment become scene params; a
    robot-fragment kwarg becomes the robot override (example value as default);
    a literal ``seed`` threads the runtime seed; other kwargs pass through.
    Returns ``(value, evidence)``, or None when there are no scene kwargs."""
    import ast
    import os
    if not mk or mk.get("mode") not in ("make", "ctor") \
            or not mk.get("call_kwargs"):
        return None
    scene_params: dict = {}
    robot_param = None
    robot_default_src = None
    seed_param = None
    passthrough: list = []
    for name, src in mk["call_kwargs"].items():
        low = name.lower()
        if robot_param is None and any(
                f in low for f in _ROBOT_PARAM_FRAGMENTS):
            robot_param, robot_default_src = name, src
            continue
        if seed_param is None and low == "seed":
            seed_param = name
            continue
        if any(f in low for f in _SCENE_PARAM_FRAGMENTS):
            with suppress(Exception):  # non-literal scene-ish kwarg → passthrough verbatim
                scene_params[name] = ast.literal_eval(src)
                continue
        passthrough.append(f"{name}={src}")
    if not scene_params:
        return None
    if mk["mode"] == "ctor":
        # direct-ctor boot: no env_id; the example's lifted locals (e.g. a
        # controller-config helper call) must be defined before the ctor line.
        locals_pre = "\n".join(mk.get("local_lines") or [])
        tail = (", ".join(passthrough) + ", ") if passthrough else ""
        boot = ((locals_pre + "\n") if locals_pre else "") + (
            f"env = {mk['call_expr']}({tail}**_kw)\nenv.reset()")
    else:
        tail = (", " + ", ".join(passthrough)) if passthrough else ""
        boot = (f"env = {mk['call_expr']}({mk['env_id']!r}{tail}, **_kw)\n"
                f"env.reset()")
    # Passthrough kwargs may use other example imports (e.g. a controller-config
    # helper); copy the import lines they need.
    imports = list(mk.get("imports") or [])
    if mk.get("ctor_import") and mk["ctor_import"] not in imports:
        imports.append(mk["ctor_import"])
    with suppress(Exception):  # fail-open: a missing import still fails loudly at boot
        refd: set = set()
        srcs = [p.split("=", 1)[1] for p in passthrough]
        if robot_default_src:
            srcs.append(robot_default_src)
        for s in srcs:
            for n in ast.walk(ast.parse(str(s), mode="eval")):
                if isinstance(n, ast.Name):
                    refd.add(n.id)
        tree = ast.parse(open(mk["module_file"]).read())
        for node in tree.body:
            if isinstance(node, (ast.Import, ast.ImportFrom)):
                bound = {(a.asname or a.name.split(".")[0])
                         for a in node.names}
                if bound & refd:
                    line = ast.unparse(node)
                    if line not in imports:
                        imports.append(line)
    value = {"imports": imports, "boot": boot,
             "scene_params": scene_params, "robot_param": robot_param,
             "robot_default_src": robot_default_src, "seed_param": seed_param}
    ev = (f"scene params {sorted(scene_params)} + robot param "
          f"{robot_param!r} lifted from the framework's own example call "
          f"({os.path.basename(mk.get('module_file') or '?')}:"
          f"{mk.get('line')})")
    return value, ev


# ── Smaller facts the draft reads from the framework ─────────────────────────


def _default_example_roots(env_class_path):
    """Example dirs for ``example_roots='auto'``, or [] on failure.

    Looks for examples/demos/demo/tests/scripts/docs/tutorials in the framework
    package dir and its parent."""
    import importlib.util
    import os
    out: list = []
    pkg = (env_class_path.split(":")[0].split(".")[0]
           if env_class_path else "")
    try:
        spec = importlib.util.find_spec(pkg)
        origin = os.path.dirname(spec.origin or "")
    except Exception:
        return out
    for base in (origin, os.path.dirname(origin)):
        for sub in ("examples", "demos", "demo", "tests", "scripts",
                    "docs", "tutorials"):
            d = os.path.join(base, sub)
            if os.path.isdir(d) and d not in out:
                out.append(d)
    return out


def _co_bases_from_examples(example_roots, base_name: str):
    """The other bases of example classes that subclass ``base_name`` (e.g. mixins).

    Returns ``(ordered names, {name: import module})``, or ``([], {})``."""
    import ast
    import os
    from robocommons.assets.construction_recipe import _collect_imports
    found: list = []
    mods: dict = {}
    for root in example_roots or ():
        if not root or not os.path.isdir(str(root)):
            continue
        for dp, dirs, files in os.walk(str(root)):
            dirs.sort()
            for fn in sorted(files):
                if not fn.endswith(".py"):
                    continue
                try:
                    tree = ast.parse(
                        open(os.path.join(dp, fn), encoding="utf-8").read())
                except Exception:
                    continue
                imports = _collect_imports(tree)
                for node in ast.walk(tree):
                    if not isinstance(node, ast.ClassDef):
                        continue
                    names = [b.id for b in node.bases
                             if isinstance(b, ast.Name)]
                    if base_name not in names:
                        continue
                    for nm in names:
                        if nm in (base_name, "ABC", "object") or nm in found:
                            continue
                        found.append(nm)
                        if nm in imports:
                            mods[nm] = imports[nm]
    return found, mods


def _common_imports_from_examples(example_roots, base_name: str):
    """Import lines in at least 60% of the example files that subclass ``base_name``.

    Finds helper imports a class scan cannot see. Counts one line per imported
    name and skips relative imports. Returns ``(ordered lines, n_files)``, or
    ``([], 0)`` when no file subclasses ``base_name``."""
    import ast
    import os
    counts: dict = {}
    order: list = []
    n_files = 0
    for root in example_roots or ():
        if not root or not os.path.isdir(str(root)):
            continue
        for dp, dirs, files in os.walk(str(root)):
            dirs.sort()
            for fn in sorted(files):
                if not fn.endswith(".py"):
                    continue
                try:
                    tree = ast.parse(
                        open(os.path.join(dp, fn), encoding="utf-8").read())
                except Exception:
                    continue
                if not any(isinstance(n, ast.ClassDef) and any(
                        isinstance(b, ast.Name) and b.id == base_name
                        for b in n.bases) for n in ast.walk(tree)):
                    continue
                n_files += 1
                lines: set = set()
                for n in ast.walk(tree):
                    if isinstance(n, ast.ImportFrom) and not n.level and n.module:
                        for a in n.names:
                            lines.add(f"from {n.module} import {a.name}"
                                      + (f" as {a.asname}" if a.asname else ""))
                    elif isinstance(n, ast.Import):
                        for a in n.names:
                            lines.add(f"import {a.name}"
                                      + (f" as {a.asname}" if a.asname else ""))
                for ln in sorted(lines):
                    if ln not in counts:
                        order.append(ln)
                    counts[ln] = counts.get(ln, 0) + 1
    if not n_files:
        return [], 0
    return [ln for ln in order if counts[ln] / n_files >= 0.6], n_files


def _camera_module(pkg: Optional[str]) -> Optional[str]:
    """Dotted name of the framework's camera-geometry submodule, or None.

    Reads (never imports) 'camera'-named source files, preferring one that
    defines ``derive_camera_view``; the first in sorted order wins."""
    if not pkg:
        return None
    import importlib.util
    import os
    try:
        spec = importlib.util.find_spec(pkg)
        roots = list(getattr(spec, "submodule_search_locations", None) or ())
    except Exception:
        return None
    cap_hits: list = []   # modules that define derive_camera_view
    name_hits: list = []  # any 'camera'-named source module (fallback)
    for root in roots:
        for dp, dirs, files in os.walk(str(root)):
            # Skip tests: a stray tests/test_camera_*.py would otherwise sort first.
            dirs[:] = sorted(d for d in dirs
                             if d not in ("__pycache__", "tests"))
            for fn in sorted(files):
                if not (fn.endswith(".py") and "camera" in fn.lower()
                        and not fn.startswith("test_")
                        and not fn.endswith("_test.py")):
                    continue
                rel = os.path.relpath(os.path.join(dp, fn[:-3]), str(root))
                mod = pkg + "." + rel.replace(os.sep, ".")
                name_hits.append(mod)
                with suppress(Exception):
                    with open(os.path.join(dp, fn), encoding="utf-8") as fh:
                        if "def derive_camera_view" in fh.read():
                            cap_hits.append(mod)
    # A camera-rig builder must not beat the module defining derive_camera_view.
    if cap_hits:
        return sorted(cap_hits)[0]
    return sorted(name_hits)[0] if name_hits else None


def _init_assigns_self_env(task_cls) -> bool:
    """True when ``task_cls.__init__`` itself assigns ``self._env``; False without source."""
    import ast
    import inspect
    import textwrap
    try:
        tree = ast.parse(textwrap.dedent(inspect.getsource(task_cls.__init__)))
    except Exception:
        return False
    for node in ast.walk(tree):
        targets = (node.targets if isinstance(node, ast.Assign)
                   else [node.target] if isinstance(node, ast.AnnAssign)
                   else ())
        for t in targets:
            if (isinstance(t, ast.Attribute) and t.attr == "_env"
                    and isinstance(t.value, ast.Name) and t.value.id == "self"):
                return True
    return False


def _mro_names_in_pkg(cls, pkg: Optional[str]) -> set:
    """Class names in ``cls``'s MRO whose top package is ``pkg`` (drops object/
    ABC/stdlib bases). Falls back to just the class name."""
    if cls is None:
        return set()
    names = {c.__name__ for c in getattr(cls, "__mro__", (cls,))
             if _top(c) == pkg}
    return names or {getattr(cls, "__name__", "")} - {""}
