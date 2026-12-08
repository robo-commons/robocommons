"""Static introspection of a Prop subclass: its own API and its MJCF structure.

:func:`introspect_asset` reads the class source with ``inspect`` and ``ast``
and its MJCF file with ElementTree, without instantiating anything, so a class
always yields the same :class:`AssetIntrospectionReport`. The report covers
what the asset registry does not: methods the asset adds beyond the framework
bases (e.g. ``set_state``), ``_parse_kwargs`` parameters, runtime attributes,
named bodies, geoms, sites and joints, primitive geom sizes, site roles, and
public helper functions in the asset's module. The ``<asset_facts>`` block
built by hydration, the ``discover_asset`` tool and the bank harvester read
it. ``ROBOCOMMONS_INTROSPECT_TRACE=0`` silences its ``[introspect]`` lines.

Capabilities appear two ways. ``capabilities_registered`` copies the asset's
AssetRegistry entry. ``behavior_signature`` lists measured structure (joint
counts, types and travel, actuation methods), never an inferred label: a hinge
with 1.6 rad of travel reads ``widest_travel=1.60``, not "openable". No asset
is special-cased by name.

Sections, in order: tracing and the framework base classes; the report and
its parts; the entry point; reading the class source (methods, kwargs,
runtime attributes, module helpers); finding and reading the MJCF; the size
bound from primitive geoms; site roles; the behavior signature.
"""
from __future__ import annotations

import ast
from contextlib import suppress
import functools
import inspect
import logging
import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional
from xml.etree import ElementTree as ET

import numpy as np

from robocommons.core.env import genv


# ── Tracing and the framework base classes ───────────────────────────────────


logger = logging.getLogger(__name__)


_TRACE = genv("INTROSPECT_TRACE", "1") != "0"


def _itrace(line: str) -> None:
    """Print an [introspect] telemetry line unless ROBOCOMMONS_INTROSPECT_TRACE=0."""
    if _TRACE:
        print(line, flush=True)


# Bases whose methods are not novel. PlacementMixin is listed explicitly because
# articulated assets get it outside KinematicProp; otherwise place_on etc. would
# be reported as the asset's own API.
_FRAMEWORK_BASES: frozenset[str] = frozenset(
    {"Prop", "CollidableProp", "KinematicProp", "PlacementMixin", "ABC", "object"}
)


# ── The report and its parts ─────────────────────────────────────────────────


@dataclass
class JointSpec:
    name: str
    type: str  # "hinge" | "slide" | "ball" | "free"
    axis: tuple[float, float, float]
    range: Optional[tuple[float, float]]
    parent_body: str = ""

    def to_dict(self) -> dict:
        return {
            "name": self.name,
            "type": self.type,
            "axis": list(self.axis),
            "range": list(self.range) if self.range else None,
            "parent_body": self.parent_body,
        }


@dataclass
class MethodSpec:
    name: str
    category: str  # see _METHOD_CATEGORIES
    signature: str
    doc: str  # docstring first line, plus " | <usage digest>" when there is one

    def to_dict(self) -> dict:
        return {"name": self.name, "category": self.category,
                "signature": self.signature, "doc": self.doc}


@dataclass
class KwargSpec:
    name: str
    default_repr: str

    def to_dict(self) -> dict:
        return {"name": self.name, "default": self.default_repr}


@dataclass
class RuntimeAttrSpec:
    name: str
    source: str  # "_parse_kwargs" | "_post_init" | "_on_loaded"

    def to_dict(self) -> dict:
        return {"name": self.name, "source": self.source}


@dataclass
class GeomSpec:
    """One MJCF geom with its primitive shape and size, when parseable.

    Mesh geoms have ``mesh_ref`` but ``size=None``: their size is in the
    .obj/.stl file, not the XML."""
    name: str
    type: str  # "box" | "sphere" | "cylinder" | "mesh" | "plane" | ...
    size: Optional[tuple[float, ...]] = None
    mesh_ref: Optional[str] = None
    pos: Optional[tuple[float, float, float]] = None
    parent_body: str = ""

    def to_dict(self) -> dict:
        return {
            "name": self.name, "type": self.type,
            "size": list(self.size) if self.size else None,
            "mesh_ref": self.mesh_ref,
            "pos": list(self.pos) if self.pos else None,
            "parent_body": self.parent_body,
        }


@dataclass
class SiteRoleSpec:
    """A site and what it is for.

    ``consumed_by`` lists the asset's methods that quote the site name.
    ``naming_hint`` reads purpose from a conventional name (``top_surface``,
    ``handle``, ...), which helps when no method uses the site.
    """
    name: str
    consumed_by: list[str] = field(default_factory=list)
    naming_hint: str = ""  # e.g. "top_surface → typical place_on target"

    def to_dict(self) -> dict:
        return {
            "name": self.name,
            "consumed_by": list(self.consumed_by),
            "naming_hint": self.naming_hint,
        }


@dataclass
class AssetIntrospectionReport:
    class_name: str
    bases: list[str]
    capabilities_registered: list[str]
    # Measured structural facts, not inferred labels; see _derive_behavior_signature.
    behavior_signature: list[str]
    xml_path: Optional[str] = None
    named_bodies: list[str] = field(default_factory=list)
    named_geoms: list[str] = field(default_factory=list)
    named_sites: list[str] = field(default_factory=list)
    joints: list[JointSpec] = field(default_factory=list)
    novel_methods: list[MethodSpec] = field(default_factory=list)
    kwargs: list[KwargSpec] = field(default_factory=list)
    runtime_attrs: list[RuntimeAttrSpec] = field(default_factory=list)
    # Parsed geom shapes and sizes; size is None for mesh geoms.
    geoms: list[GeomSpec] = field(default_factory=list)
    # Union AABB half-extents over primitive geoms; None when none parse.
    aabb_half_extents: Optional[tuple[float, float, float]] = None
    # Site roles from the methods that use each site, else naming conventions.
    site_roles: list[SiteRoleSpec] = field(default_factory=list)
    # Public functions in the asset's own module, invisible to the class walk.
    module_helpers: list[MethodSpec] = field(default_factory=list)

    def to_dict(self) -> dict:
        return {
            "class_name": self.class_name,
            "bases": self.bases,
            "capabilities_registered": self.capabilities_registered,
            "behavior_signature": self.behavior_signature,
            "xml_path": self.xml_path,
            "named_bodies": self.named_bodies,
            "named_geoms": self.named_geoms,
            "named_sites": self.named_sites,
            "joints": [j.to_dict() for j in self.joints],
            "novel_methods": [m.to_dict() for m in self.novel_methods],
            "kwargs": [k.to_dict() for k in self.kwargs],
            "runtime_attrs": [a.to_dict() for a in self.runtime_attrs],
            "geoms": [g.to_dict() for g in self.geoms],
            "aabb_half_extents": (
                list(self.aabb_half_extents) if self.aabb_half_extents else None
            ),
            "site_roles": [s.to_dict() for s in self.site_roles],
            "module_helpers": [m.to_dict() for m in self.module_helpers],
        }


# ── The entry point ──────────────────────────────────────────────────────────


@functools.lru_cache(maxsize=None)
def introspect_asset(prop_class: type) -> AssetIntrospectionReport:
    """Introspect a Prop subclass from its source and MJCF, without instantiating it.

    Memoized per class, so every caller shares one report; treat it as
    read-only. Call ``introspect_asset.cache_clear()`` if an asset's registry
    capabilities change mid-process.

    The report covers:
      - MRO base names
      - novel methods (category, signature, docstring first line)
      - ``_parse_kwargs`` kwargs with their defaults
      - runtime attrs from ``_parse_kwargs`` / ``_post_init`` / ``_on_loaded``
      - MJCF: named bodies, geoms, sites, joints, geom sizes, union AABB
      - site roles and module helper functions
      - registered capabilities (from AssetRegistry) and the measured
        behavior signature

    Prints ``[introspect][start]``, ``[introspect][xml]`` and
    ``[introspect][summary]`` lines; silence them with
    ``ROBOCOMMONS_INTROSPECT_TRACE=0``.
    """
    cls_name = prop_class.__name__
    _itrace(f"[introspect][start] class={cls_name}")
    bases = _mro_names(prop_class)
    methods = _introspect_methods(prop_class)
    kwargs = _introspect_kwargs_ast(prop_class)
    runtime_attrs = _introspect_runtime_attrs_ast(prop_class)
    xml_path = _resolve_xml_path(prop_class)
    if xml_path and xml_path.is_file():
        (named_bodies, named_geoms, named_sites, joints, geom_specs,
         aabb_he) = _introspect_xml(xml_path)
        _itrace(
            f"[introspect][xml] {cls_name} path={xml_path.name} "
            f"bodies={len(named_bodies)} geoms={len(named_geoms)} "
            f"sites={len(named_sites)} joints={len(joints)}"
        )
    else:
        named_bodies, named_geoms, named_sites, joints, geom_specs = [], [], [], [], []
        aabb_he = None
        _itrace(f"[introspect][xml] {cls_name} unresolvable (dynamic _model_path or missing file)")
    # Site roles: consuming methods plus naming hints.
    site_roles = _infer_site_roles(prop_class, named_sites)
    # Pull registered capabilities from AssetRegistry if available
    capabilities_registered: list[str] = []
    with suppress(Exception):
        from robocommons.assets import get_registry
        reg = get_registry()
        if hasattr(reg, "get_all_assets"):
            info = reg.get_all_assets().get(cls_name)
            if info is not None:
                caps = getattr(info, "capabilities", None) or []
                capabilities_registered = [
                    str(getattr(c, "value", c)) for c in caps
                ]
    report = AssetIntrospectionReport(
        class_name=cls_name,
        bases=bases,
        capabilities_registered=capabilities_registered,
        behavior_signature=[],
        xml_path=str(xml_path) if xml_path else None,
        named_bodies=named_bodies,
        named_geoms=named_geoms,
        named_sites=named_sites,
        joints=joints,
        novel_methods=methods,
        kwargs=kwargs,
        runtime_attrs=runtime_attrs,
        geoms=geom_specs,
        aabb_half_extents=aabb_he,
        site_roles=site_roles,
        module_helpers=_introspect_module_helpers(prop_class),
    )
    report.behavior_signature = _derive_behavior_signature(report)
    _itrace(
        f"[introspect][summary] {cls_name} "
        f"methods={len(methods)} kwargs={len(kwargs)} "
        f"runtime_attrs={len(runtime_attrs)} joints={len(joints)} "
        f"geoms={len(geom_specs)} aabb={aabb_he} "
        f"site_roles_with_consumers={sum(1 for s in site_roles if s.consumed_by)} "
        f"caps_registered={capabilities_registered} "
        f"behavior_signature={report.behavior_signature}"
    )
    return report


__all__ = [
    "JointSpec",
    "MethodSpec",
    "KwargSpec",
    "RuntimeAttrSpec",
    "AssetIntrospectionReport",
    "introspect_asset",
]


# ── Reading the class source ─────────────────────────────────────────────────


# Method category by name prefix.
_METHOD_CATEGORIES: tuple[tuple[tuple[str, ...], str], ...] = (
    (("set_", "open", "close", "toggle", "actuate", "rotate_to"), "mutator"),
    (("get_", "read_"), "observer"),
    (("is_", "has_", "can_"), "predicate"),
    (("place_", "stack_", "drop_"), "placement"),  # the asset's own; inherited ones are not novel
)


def _classify_method(name: str) -> str:
    for prefixes, cat in _METHOD_CATEGORIES:
        for p in prefixes:
            if name.startswith(p) or name == p.rstrip("_"):
                return cat
    return "other"


def _mro_names(prop_class: type) -> list[str]:
    return [c.__name__ for c in prop_class.__mro__ if c.__name__ != "object"]


def _introspect_methods(prop_class: type) -> list[MethodSpec]:
    """Methods on ``prop_class`` whose names the framework bases do not define."""
    base_method_names: set[str] = set()
    for base in prop_class.__mro__[1:]:
        if base.__name__ in _FRAMEWORK_BASES:
            base_method_names.update(
                name for name, _ in inspect.getmembers(base, predicate=inspect.isfunction)
            )
    novel: list[MethodSpec] = []
    for name, fn in inspect.getmembers(prop_class, predicate=inspect.isfunction):
        if name.startswith("__"):
            continue
        if name in base_method_names:
            continue
        try:
            sig = str(inspect.signature(fn))
        except (TypeError, ValueError):
            sig = "(...)"
        doc = inspect.getdoc(fn) or ""
        first_line = doc.split("\n", 1)[0].strip() if doc else ""
        # The first line alone loses parameter guidance, tolerances and
        # deprecations, so append a capped usage digest.
        usage = _usage_digest(fn, doc)
        novel.append(MethodSpec(
            name=name,
            category=_classify_method(name),
            signature=f"{name}{sig}",
            doc=(f"{first_line} | {usage}" if usage else first_line),
        ))
    return novel


_USAGE_TOKENS = ("deprecated", "default", "tolerance", "use [", "use '",
                 "convention", "auto-computed", "must", "ignored")


def _usage_digest(fn, doc: str, cap: int = 320) -> str:
    """Capped digest of a method's usage notes: deprecations, defaults, tolerances, conventions.

    Also includes ``# DEPRECATED`` comments on parameters in the source signature."""
    lines: list[str] = []
    for ln in (doc or "").splitlines()[1:]:
        s = ln.strip()
        if s and any(t in s.lower() for t in _USAGE_TOKENS):
            lines.append(s)
    with suppress(OSError, TypeError):
        src_head = inspect.getsource(fn).split('"""')[0]
        for ln in src_head.splitlines():
            if "#" in ln and "deprecated" in ln.lower():
                param = ln.split(":")[0].strip().rstrip(",")
                # skip when the docstring already flags this param
                if not any(param in l and "DEPRECATED" in l for l in lines):
                    lines.append(f"{param}: DEPRECATED (source comment)")
    out = " ; ".join(dict.fromkeys(lines))
    return out[:cap]


def _introspect_kwargs_ast(prop_class: type) -> list[KwargSpec]:
    """Extract kwargs.get(name, default) patterns from _parse_kwargs body."""
    try:
        src = inspect.getsource(prop_class)
        tree = ast.parse(src)
    except (OSError, TypeError, SyntaxError):
        return []
    kwargs: list[KwargSpec] = []
    seen: set[str] = set()
    for node in ast.walk(tree):
        if not isinstance(node, ast.FunctionDef) or node.name != "_parse_kwargs":
            continue
        for inner in ast.walk(node):
            if not isinstance(inner, ast.Call):
                continue
            func = inner.func
            if (isinstance(func, ast.Attribute) and func.attr == "get"
                and isinstance(func.value, ast.Name) and func.value.id == "kwargs"
                and inner.args and isinstance(inner.args[0], ast.Constant)):
                kname = inner.args[0].value
                if kname in seen:
                    continue
                seen.add(kname)
                try:
                    default = ast.unparse(inner.args[1]) if len(inner.args) > 1 else "None"
                except Exception:
                    default = "<expr>"
                kwargs.append(KwargSpec(name=kname, default_repr=default))
    return kwargs


def _introspect_runtime_attrs_ast(prop_class: type) -> list[RuntimeAttrSpec]:
    """Extract `self.<attr> = ...` assignments from _parse_kwargs, _post_init, _on_loaded."""
    try:
        src = inspect.getsource(prop_class)
        tree = ast.parse(src)
    except (OSError, TypeError, SyntaxError):
        return []
    targets = {"_parse_kwargs", "_post_init", "_on_loaded"}
    attrs: list[RuntimeAttrSpec] = []
    seen: set[tuple[str, str]] = set()
    for node in ast.walk(tree):
        if not isinstance(node, ast.FunctionDef) or node.name not in targets:
            continue
        for inner in ast.walk(node):
            if isinstance(inner, ast.Assign):
                for tgt in inner.targets:
                    if (isinstance(tgt, ast.Attribute)
                        and isinstance(tgt.value, ast.Name)
                        and tgt.value.id == "self"
                        and not tgt.attr.startswith("_")):
                        key = (tgt.attr, node.name)
                        if key not in seen:
                            seen.add(key)
                            attrs.append(RuntimeAttrSpec(name=tgt.attr, source=node.name))
            # Also handle AnnAssign (self.attr: type = value)
            if isinstance(inner, ast.AnnAssign):
                tgt = inner.target
                if (isinstance(tgt, ast.Attribute)
                    and isinstance(tgt.value, ast.Name)
                    and tgt.value.id == "self"
                    and not tgt.attr.startswith("_")):
                    key = (tgt.attr, node.name)
                    if key not in seen:
                        seen.add(key)
                        attrs.append(RuntimeAttrSpec(name=tgt.attr, source=node.name))
    return attrs


def _introspect_module_helpers(prop_class: type) -> list[MethodSpec]:
    """Public functions defined in the asset's own module, such as orientation helpers.

    Imported and private functions are excluded."""
    out: list[MethodSpec] = []
    try:
        mod = inspect.getmodule(prop_class)
        if mod is None:
            return out
        for name, fn in inspect.getmembers(mod, predicate=inspect.isfunction):
            if name.startswith("_") or getattr(fn, "__module__", "") != mod.__name__:
                continue
            try:
                sig = str(inspect.signature(fn))
            except (TypeError, ValueError):
                sig = "(...)"
            doc = inspect.getdoc(fn) or ""
            first = doc.split("\n", 1)[0].strip()
            usage = _usage_digest(fn, doc, cap=200)
            out.append(MethodSpec(
                name=name, category="module_helper",
                signature=f"{name}{sig}",
                doc=(f"{first} | {usage}" if usage else first),
            ))
    except Exception:
        return out
    return out[:8]


# ── Finding and reading the MJCF ─────────────────────────────────────────────


def _resolve_xml_path(prop_class: type) -> Optional[Path]:
    """Resolve the asset's ``_model_path`` from source without instantiating it, or None.

    Walks the whole MRO, since thin subclasses inherit ``_model_path`` and only
    set the asset_path default. Handles:
      1. `return ASSETS_PATH / "<literal>"`
      2. `return ASSETS_PATH / self.<attr>`, with the default from _parse_kwargs
         (`kwargs.get("<attr>", "<lit>")` or `kwargs.setdefault(...)`);
         the most-derived default wins.
    """
    try:
        # The active framework's asset root; None if it declares none.
        from robocommons.core.framework import active_framework
        ASSETS_PATH = active_framework().asset_root()
        if ASSETS_PATH is None:
            return None
    except Exception:
        return None

    # Collect _model_path (most-derived) + every _parse_kwargs across the MRO.
    model_path_func = None
    parse_kwargs_funcs: list = []  # most-derived first (MRO order)
    for klass in getattr(prop_class, "__mro__", [prop_class]):
        try:
            tree = ast.parse(inspect.getsource(klass))
        except (OSError, TypeError, SyntaxError):
            continue  # C-ext / builtin / unreadable — skip
        for node in ast.walk(tree):
            if isinstance(node, ast.FunctionDef):
                if node.name == "_model_path" and model_path_func is None:
                    model_path_func = node
                elif node.name == "_parse_kwargs":
                    parse_kwargs_funcs.append(node)
    if model_path_func is None:
        return None

    def _default_for(attr_name: str) -> Optional[str]:
        """Most-derived string default for ``self.<attr_name>`` from any
        _parse_kwargs (get(...) or setdefault(...))."""
        for pk in parse_kwargs_funcs:
            for kw in ast.walk(pk):
                # self.<attr> = kwargs.get("<attr>", "<lit>")
                if (isinstance(kw, ast.Assign) and isinstance(kw.value, ast.Call)
                        and isinstance(kw.value.func, ast.Attribute)
                        and kw.value.func.attr == "get"
                        and len(kw.value.args) > 1
                        and isinstance(kw.value.args[0], ast.Constant)
                        and kw.value.args[0].value == attr_name
                        and isinstance(kw.value.args[1], ast.Constant)
                        and isinstance(kw.value.args[1].value, str)):
                    return kw.value.args[1].value
                # kwargs.setdefault("<attr>", "<lit>")
                if (isinstance(kw, ast.Call)
                        and isinstance(kw.func, ast.Attribute)
                        and kw.func.attr == "setdefault"
                        and len(kw.args) > 1
                        and isinstance(kw.args[0], ast.Constant)
                        and kw.args[0].value == attr_name
                        and isinstance(kw.args[1], ast.Constant)
                        and isinstance(kw.args[1].value, str)):
                    return kw.args[1].value
        return None

    for inner in ast.walk(model_path_func):
        if isinstance(inner, ast.Return) and inner.value is not None:
            # Case 1: ASSETS_PATH / "<literal>"
            if (isinstance(inner.value, ast.BinOp) and isinstance(inner.value.op, ast.Div)
                and isinstance(inner.value.right, ast.Constant)
                and isinstance(inner.value.right.value, str)):
                return ASSETS_PATH / inner.value.right.value
            # Case 2: ASSETS_PATH / self.<attr>
            if (isinstance(inner.value, ast.BinOp) and isinstance(inner.value.op, ast.Div)
                and isinstance(inner.value.right, ast.Attribute)
                and isinstance(inner.value.right.value, ast.Name)
                and inner.value.right.value.id == "self"):
                default = _default_for(inner.value.right.attr)
                if default:
                    return ASSETS_PATH / default
    return None


def _introspect_xml(
    xml_path: Path,
) -> tuple[list[str], list[str], list[str], list[JointSpec], list[GeomSpec],
           Optional[tuple[float, float, float]]]:
    """Parse MJCF for named bodies, geoms and sites, joints, geom shapes and the union AABB.

    Mesh geoms have ``size=None``; the AABB is None when every geom is a mesh.
    """
    try:
        tree = ET.parse(xml_path)
        root = tree.getroot()
    except (ET.ParseError, OSError):
        return [], [], [], [], [], None
    bodies = [b.get("name") for b in root.iter("body") if b.get("name")]
    named_geoms = [g.get("name") for g in root.iter("geom") if g.get("name")]
    sites = [s.get("name") for s in root.iter("site") if s.get("name")]
    joints: list[JointSpec] = []
    geom_specs: list[GeomSpec] = []
    for body in root.iter("body"):
        bname = body.get("name", "")
        for joint in body.findall("joint"):
            name = joint.get("name", "")
            jtype = joint.get("type", "hinge")  # MJCF default
            try:
                axis = tuple(float(x) for x in joint.get("axis", "0 0 1").split())
                if len(axis) != 3:
                    axis = (0.0, 0.0, 1.0)
            except ValueError:
                axis = (0.0, 0.0, 1.0)
            jrange: Optional[tuple[float, float]] = None
            rng = joint.get("range")
            if rng:
                with suppress(ValueError):
                    parts = [float(x) for x in rng.split()]
                    if len(parts) == 2:
                        jrange = (parts[0], parts[1])
            joints.append(JointSpec(name=name, type=jtype, axis=axis, range=jrange, parent_body=bname))
        # Primitive geom dimensions are passed on to the authoring model.
        for g in body.findall("geom"):
            gname = g.get("name", "") or ""
            gtype = g.get("type", "sphere")  # MJCF default
            size_tuple = _floats(g.get("size"))
            pos_tuple = _floats(g.get("pos"))
            if pos_tuple is not None and len(pos_tuple) != 3:
                pos_tuple = None
            geom_specs.append(GeomSpec(
                name=gname, type=gtype, size=size_tuple,
                mesh_ref=g.get("mesh"), pos=pos_tuple,
                parent_body=bname,
            ))
    return (bodies, named_geoms, sites, joints, geom_specs,
            _xml_aabb_half_extents(root))


def _floats(attr: Optional[str]) -> Optional[tuple[float, ...]]:
    """Whitespace-separated MJCF numeric attribute -> tuple, None if absent
    or unparseable."""
    if not attr:
        return None
    try:
        parts = tuple(float(x) for x in attr.split())
    except ValueError:
        return None
    return parts or None


# ── The size bound from primitive geoms ──────────────────────────────────────


def _xml_aabb_half_extents(root) -> Optional[tuple[float, float, float]]:
    """Union AABB half-extents over the asset's primitive geoms in the root frame, or None.

    Body and geom ``pos`` and orientation are composed down the tree. The result
    is shown to the authoring model as the asset's size, and an over-claimed
    extent can make a benchmark pass falsely, so it returns None (as for a
    mesh-only asset) rather than guess: on ``xyaxes``/``zaxis``, or on a geom
    with an extent that may inherit a ``<default>`` class rotation. MJCF
    inherits class orientation per attribute, so a geom clears it only by
    re-declaring every rotation attribute the class sets.

    Known gaps: mesh geoms are not read (props/table/table.xml reports only its
    primitive geoms, far under its true height), and ``compiler`` angle and
    eulerseq are read from this file only, not from ``<include>`` files.
    ``<default>``/``childclass`` inheritance is not resolved, so
    google_robot/robot.xml returns None; resolve it here when it needs sizing.
    """
    comp = next(root.iter("compiler"), None)
    degree = (comp is None) or (comp.get("angle", "degree") != "radian")
    eulerseq = (comp.get("eulerseq") or "xyz") if comp is not None else "xyz"
    rot_defaults = [g for d in root.iter("default") for g in d.iter("geom")
                    if (dr := _elem_rot(g, degree, eulerseq)) is None
                    or not np.allclose(dr, np.eye(3))]
    # A rotating class that also sets ``size`` gives extent to geoms read here as extent-less.
    rot_class_sizes = any(g.get("size") for g in rot_defaults)
    # Inheritance is per attribute (a geom's quat does not displace a class
    # euler), so a geom clears the class rotation only by re-declaring all of these.
    class_rot_attrs = {a for g in rot_defaults for a in _ROT_ATTRS if g.get(a)}

    mn = [math.inf] * 3
    mx = [-math.inf] * 3

    def _walk(elem, off, rot) -> bool:
        for g in elem.findall("geom"):
            half = _geom_half_extent(g.get("type", "sphere"),
                                     _floats(g.get("size")))
            gr = _elem_rot(g, degree, eulerseq)
            if gr is None:
                return False
            cleared = bool(class_rot_attrs) and class_rot_attrs <= {
                a for a in _ROT_ATTRS if g.get(a)}
            if (rot_defaults and not cleared
                    and (half is not None or rot_class_sizes)):
                return False  # this geom may inherit an unresolved class rot
            if half is None:
                continue
            p = _floats(g.get("pos")) or (0.0, 0.0, 0.0)
            if len(p) != 3:
                p = (0.0, 0.0, 0.0)
            c = off + rot @ np.asarray(p, float)
            # AABB of the rotated box: |R| @ half — the same corner sweep
            # control.geoms_world_aabb does on the live model.
            h = np.abs(rot @ gr) @ np.asarray(half, float)
            for a in range(3):
                mn[a] = min(mn[a], c[a] - h[a])
                mx[a] = max(mx[a], c[a] + h[a])
        for b in elem.findall("body"):
            br = _elem_rot(b, degree, eulerseq)
            if br is None:
                return False
            bp = _floats(b.get("pos")) or (0.0, 0.0, 0.0)
            if len(bp) != 3:
                bp = (0.0, 0.0, 0.0)
            if not _walk(b, off + rot @ np.asarray(bp, float), rot @ br):
                return False
        return True

    roots = list(root.iter("worldbody")) or [root]
    for r in roots:
        if not _walk(r, np.zeros(3), np.eye(3)):
            return None
    if not all(math.isfinite(v) for v in mn):
        return None
    return tuple(float((mx[a] - mn[a]) / 2.0) for a in range(3))


def _geom_half_extent(gtype: str, size) -> Optional[tuple[float, float, float]]:
    """MJCF ``size`` semantics -> per-axis half-extents.

      box: (hx, hy, hz) already · sphere: (r,) -> r on all 3
      cylinder/capsule: (r, half_height) -> (r, r, half_height)
      plane: (x, y, spacing) -> 2D, nominal z
      mesh / unparseable: None (extent lives in the .obj/.stl, not the XML)
    """
    if not size:
        return None
    s = size
    if gtype == "box" and len(s) >= 3:
        return (s[0], s[1], s[2])
    if gtype == "sphere" and len(s) >= 1:
        return (s[0], s[0], s[0])
    if gtype in ("cylinder", "capsule") and len(s) >= 2:
        return (s[0], s[0], s[1])
    if gtype == "plane" and len(s) >= 2:
        return (s[0], s[1], 0.001)
    return None


# MJCF orientation attributes.
_ROT_ATTRS = ("quat", "euler", "axisangle", "xyaxes", "zaxis")


def _elem_rot(elem, degree: bool, eulerseq: str):
    """MJCF orientation on ``elem`` -> 3x3 (parent frame <- element frame).

    Identity when the element declares no orientation. ``None`` means an
    orientation this parser does not compose; the caller then gives up rather
    than treat the element as axis-aligned.
    """
    if elem.get("xyaxes") or elem.get("zaxis"):
        return None
    q = _floats(elem.get("quat"))
    if q:
        return _quat_mat(*q) if len(q) == 4 else None
    aa = _floats(elem.get("axisangle"))
    if aa:
        if len(aa) != 4:
            return None
        v = np.asarray(aa[:3], float)
        n = float(np.linalg.norm(v))
        if n == 0.0:
            return np.eye(3)
        ang = math.radians(aa[3]) if degree else aa[3]
        return _quat_mat(math.cos(ang / 2.0), *(v / n * math.sin(ang / 2.0)))
    eu = _floats(elem.get("euler"))
    if eu:
        if len(eu) != 3 or len(eulerseq) != 3:
            return None
        m = np.eye(3)
        for ax, a in zip(eulerseq, eu):
            if ax.lower() not in "xyz":
                return None
            r = _axis_mat(ax.lower(), math.radians(a) if degree else a)
            # MJCF: lowercase = intrinsic (moving frame), uppercase = extrinsic
            m = m @ r if ax.islower() else r @ m
        return m
    return np.eye(3)


def _axis_mat(axis: str, ang: float):
    """Rotation about one basis axis, ``ang`` in radians."""
    i = "xyz".index(axis)
    j, k = (i + 1) % 3, (i + 2) % 3
    m = np.eye(3)
    m[j, j] = m[k, k] = math.cos(ang)
    m[j, k], m[k, j] = -math.sin(ang), math.sin(ang)
    return m


def _quat_mat(w: float, x: float, y: float, z: float):
    n = math.sqrt(w * w + x * x + y * y + z * z)
    if n == 0.0:
        return np.eye(3)
    w, x, y, z = w / n, x / n, y / n, z / n
    return np.array([
        [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
        [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
        [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
    ])


# ── Site roles ───────────────────────────────────────────────────────────────


def _infer_site_roles(
    prop_class: type,
    site_names: list[str],
) -> list[SiteRoleSpec]:
    """Role of each site: the methods that quote its name, plus a naming hint.

    Methods come from the class and its non-framework ancestors. Common names
    such as ``top_surface`` also get a hint.
    """
    # Hints for conventional site names, used by any asset.
    _NAMING_HINTS = {
        "top_surface": "consumed by place_on() — load-bearing placement target",
        "base":        "asset's resting surface (the side that rests on a table)",
        "pour_site":   "liquid-pour origin / fill-line target",
        "handle":      "gripper attach point",
        "handle_grasp":"gripper attach point — call body.set_position to this site",
        "tines_tip":   "fork-tine tip — used in spear/pierce predicates",
        "blade_edge":  "knife cutting edge",
        "bowl_center": "spoon-bowl scoop center",
        "flat_rest":   "stable resting orientation for utensils",
    }

    consumed_by: dict[str, list[str]] = {n: [] for n in site_names}
    with suppress(Exception):  # site roles are optional; never block hydration
        for ancestor in prop_class.__mro__:
            if ancestor.__name__ in _FRAMEWORK_BASES:
                continue
            try:
                src = inspect.getsource(ancestor)
            except (TypeError, OSError):
                continue
            # Parse so comments do not count as references.
            try:
                tree = ast.parse(src)
            except SyntaxError:
                continue
            for node in ast.walk(tree):
                if not isinstance(node, ast.FunctionDef):
                    continue
                fn_name = node.name
                if fn_name.startswith("__"):
                    continue
                fn_src = ast.unparse(node) if hasattr(ast, "unparse") else ""
                for site in site_names:
                    # Quoted names, e.g. affordance_sites["site"] or find_site("site").
                    if f"\"{site}\"" in fn_src or f"'{site}'" in fn_src:
                        if fn_name not in consumed_by[site]:
                            consumed_by[site].append(fn_name)

    out: list[SiteRoleSpec] = []
    for name in site_names:
        cons = consumed_by.get(name, [])
        hint = ""
        # Look up an exact match first.
        if name in _NAMING_HINTS:
            hint = _NAMING_HINTS[name]
        else:
            # Substring match on common suffixes (e.g. "lid_handle" → handle).
            for k, v in _NAMING_HINTS.items():
                if k in name and k != name:
                    hint = f"{k}-style: {v}"
                    break
        out.append(SiteRoleSpec(name=name, consumed_by=cons, naming_hint=hint))
    return out


# ── The behavior signature ───────────────────────────────────────────────────


# Kinematic DOF per MuJoCo joint type.
_DOF_BY_TYPE = {"hinge": 1, "slide": 1, "ball": 3, "free": 6}


def _derive_behavior_signature(report: AssetIntrospectionReport) -> list[str]:
    """Measured structural facts about the asset, never inferred concept labels.

    Reports joint counts, types, travel and DOF and the actuation methods it
    exposes, e.g. ``widest_travel=1.60`` rather than "openable"; the consumer
    decides what the motion affords.
    """
    sig: list[str] = []
    joints = report.joints
    actuated = [
        j for j in joints
        if j.range is not None and j.range[0] != j.range[1]
    ]
    if actuated:
        types = ",".join(sorted({j.type for j in actuated}))
        widest = max(abs(j.range[1] - j.range[0]) for j in actuated)
        sig.append(
            f"{len(actuated)} actuated joint(s) [types={types}, "
            f"widest_travel={widest:.2f}]"
        )
    # Joints the line above skips: hinge/slide without a finite range (e.g. a
    # wheel) and multi-DOF ball/free joints.
    unlimited = [
        j for j in joints
        if j.type in ("hinge", "slide")
        and (j.range is None or j.range[0] == j.range[1])
    ]
    if unlimited:
        types = ",".join(sorted({j.type for j in unlimited}))
        sig.append(
            f"{len(unlimited)} unlimited joint(s) [types={types}, "
            f"no travel limit — continuous motion]"
        )
    multidof = [j for j in joints if j.type in _DOF_BY_TYPE and _DOF_BY_TYPE[j.type] > 1]
    if multidof:
        types = ",".join(sorted({j.type for j in multidof}))
        dof = sum(_DOF_BY_TYPE[j.type] for j in multidof)
        sig.append(
            f"{len(multidof)} multi-DOF joint(s) [types={types}, total_dof={dof}]"
        )
    # Total DOF across all joints (0 = rigid body).
    total_dof = sum(_DOF_BY_TYPE.get(j.type, 1) for j in joints)
    if total_dof:
        sig.append(f"kinematic_dof={total_dof}")
    method_names = {m.name for m in report.novel_methods}
    actuation_methods = sorted(
        {"set_state", "get_state", "toggle", "set_on", "actuate"} & method_names
    )
    if actuation_methods:
        sig.append(f"exposes actuation methods: {','.join(actuation_methods)}")
    return sig
