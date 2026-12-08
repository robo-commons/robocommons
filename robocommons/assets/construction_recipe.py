"""Discover how an asset is constructed by reading its ``_parse_kwargs`` source.

Some assets build themselves from a content argument: their ``_parse_kwargs``
calls an imported function (a factory) and writes its results back into
``kwargs``. SemanticCube, for example, calls ``ensure_cubes`` on its label.
:func:`extract_construction_recipe` finds that pattern by AST structure alone,
never by asset or factory name, and returns a :class:`ConstructionRecipe`: the
content kwargs the author supplies, the kwargs the factory fills in, and the
simplest constructor call. The ``query_asset_properties`` tool, hydration and
the IR builder read it alongside the hand-set ``AssetAPI.is_factory_coupled``
flag.
"""
from __future__ import annotations

import ast
from contextlib import suppress
import inspect
from dataclasses import dataclass
from typing import Tuple


@dataclass(frozen=True)
class FactoryStep:
    """One call to an imported free function inside ``_parse_kwargs``."""

    func_name: str
    """The callee name as written in the source, e.g. ``"ensure_cubes"``."""
    func_module: str
    """The module the callee was imported from (module-level or function-local
    import), e.g. ``"roboeval.utils.cube_factory"``."""
    call_repr: str
    """The call expression verbatim (``ast.unparse``), e.g. ``"ensure_cubes(str(label))"``."""


@dataclass(frozen=True)
class ConstructionRecipe:
    """How to construct an asset. ``is_factory_constructed`` is true when a
    factory step was found."""

    cls_name: str
    is_factory_constructed: bool
    factory_steps: Tuple[FactoryStep, ...] = ()
    driver_kwargs: Tuple[str, ...] = ()
    """Kwargs the author supplies: read via ``kwargs.get``/``kwargs[...]`` and not
    written by the factory, e.g. ``("label", "letter")``."""
    output_kwargs: Tuple[str, ...] = ()
    """Kwargs ``_parse_kwargs`` writes back (``kwargs[...] = ...`` or
    ``setdefault``), e.g. ``("xml_path", "labels")``; the author need not supply
    them."""
    output_binds: Tuple[str, ...] = ()
    """The statements that write those kwargs, as source text, so a consumer can
    reproduce them exactly."""

    def construction_call(self, mojo_expr: str = "self._mojo",
                          driver_value: str = "<content>") -> str:
        """The simplest constructor call: ``<cls>(<mojo>, <driver>=<value>)`` for a
        factory asset (its ``_parse_kwargs`` runs the factory, so only the first
        driver kwarg is passed), else ``<cls>(<mojo>)``."""
        if self.is_factory_constructed and self.driver_kwargs:
            return f"{self.cls_name}({mojo_expr}, {self.driver_kwargs[0]}={driver_value})"
        return f"{self.cls_name}({mojo_expr})"

    def to_dict(self) -> dict:
        """JSON-serializable form, including ``construction_call()``."""
        return {
            "is_factory_constructed": self.is_factory_constructed,
            "construction_call": self.construction_call(),
            "driver_kwargs": list(self.driver_kwargs),
            "output_kwargs": list(self.output_kwargs),
            "factory_steps": [
                {"func_name": s.func_name, "func_module": s.func_module,
                 "call_repr": s.call_repr}
                for s in self.factory_steps
            ],
            "output_binds": list(self.output_binds),
        }


def _collect_imports(scope: ast.AST) -> dict:
    """name -> module for every import anywhere in ``scope``, including function-local ones."""
    out: dict = {}
    for n in ast.walk(scope):
        if isinstance(n, ast.ImportFrom) and n.module:
            for a in n.names:
                out[a.asname or a.name] = n.module
        elif isinstance(n, ast.Import):
            for a in n.names:
                out[a.asname or a.name.split(".")[0]] = a.name
    return out


def _kwargs_reads(fn: ast.AST) -> set:
    """Keys read via ``kwargs.get("K")`` or ``kwargs["K"]``: the construction inputs."""
    keys: set = set()
    for n in ast.walk(fn):
        if (isinstance(n, ast.Call) and isinstance(n.func, ast.Attribute)
                and n.func.attr == "get" and isinstance(n.func.value, ast.Name)
                and n.func.value.id == "kwargs" and n.args
                and isinstance(n.args[0], ast.Constant)
                and isinstance(n.args[0].value, str)):
            keys.add(n.args[0].value)
        elif (isinstance(n, ast.Subscript) and isinstance(n.value, ast.Name)
              and n.value.id == "kwargs" and isinstance(n.ctx, ast.Load)
              and isinstance(getattr(n, "slice", None), ast.Constant)
              and isinstance(n.slice.value, str)):
            keys.add(n.slice.value)
    return keys


def _kwargs_writes(fn: ast.AST) -> Tuple[set, list]:
    """Keys the factory writes into ``kwargs``, plus the writing statements.

    Covers ``kwargs["K"] = ...`` and ``kwargs.setdefault("K", ...)``; the author
    need not supply these keys.
    """
    keys: set = set()
    binds: list = []
    for n in ast.walk(fn):
        if isinstance(n, ast.Assign):
            for tgt in n.targets:
                if (isinstance(tgt, ast.Subscript) and isinstance(tgt.value, ast.Name)
                        and tgt.value.id == "kwargs"
                        and isinstance(getattr(tgt, "slice", None), ast.Constant)
                        and isinstance(tgt.slice.value, str)):
                    keys.add(tgt.slice.value)
                    with suppress(Exception):
                        binds.append(ast.unparse(n))
        elif (isinstance(n, ast.Call) and isinstance(n.func, ast.Attribute)
              and n.func.attr == "setdefault" and isinstance(n.func.value, ast.Name)
              and n.func.value.id == "kwargs" and n.args
              and isinstance(n.args[0], ast.Constant)
              and isinstance(n.args[0].value, str)):
            keys.add(n.args[0].value)
            with suppress(Exception):
                binds.append(ast.unparse(n))
    return keys, binds


def extract_construction_recipe(prop_class: type) -> ConstructionRecipe:
    """Discover ``prop_class``'s construction recipe from its ``_parse_kwargs`` source.

    A factory step is a call to an imported free function (a bare-name callee
    found in a module-level or function-local import) inside a
    ``_parse_kwargs`` that also writes into ``kwargs``. Matching is structural
    only, with no asset or factory names. Returns a non-factory recipe when the
    source cannot be read or the pattern is absent."""
    name = getattr(prop_class, "__name__", "Asset")
    try:
        src = inspect.getsource(prop_class)
        tree = ast.parse(src)
    except (OSError, TypeError, SyntaxError):
        return ConstructionRecipe(name, False)

    module_imports = _collect_imports(tree)
    steps: list = []
    drivers: set = set()
    outputs: set = set()
    binds_all: list = []

    for node in ast.walk(tree):
        if not (isinstance(node, ast.FunctionDef) and node.name == "_parse_kwargs"):
            continue
        local_imports = dict(module_imports)
        local_imports.update(_collect_imports(node))  # function-local wins
        written, binds = _kwargs_writes(node)
        if not written:
            continue  # no factory products => not a factory self-construction
        read = _kwargs_reads(node)
        for inner in ast.walk(node):
            if not (isinstance(inner, ast.Call) and isinstance(inner.func, ast.Name)):
                continue
            callee = inner.func.id
            if callee not in local_imports:
                continue  # only imported free functions count as a factory
            try:
                call_repr = ast.unparse(inner)
            except Exception:
                call_repr = f"{callee}(...)"
            steps.append(FactoryStep(
                func_name=callee, func_module=local_imports.get(callee, ""),
                call_repr=call_repr,
            ))
        if steps:
            # drivers: kwargs read but not written by _parse_kwargs
            drivers |= (read - written)
            outputs |= written
            binds_all.extend(binds)

    if not steps:
        return ConstructionRecipe(name, False)
    return ConstructionRecipe(
        cls_name=name, is_factory_constructed=True,
        factory_steps=tuple(steps),
        driver_kwargs=tuple(sorted(drivers)),
        output_kwargs=tuple(sorted(outputs)),
        output_binds=tuple(binds_all),
    )


__all__ = ["FactoryStep", "ConstructionRecipe", "extract_construction_recipe"]
