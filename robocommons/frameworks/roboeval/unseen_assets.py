"""Generate prop classes for manifest assets that have an MJCF but no class.

A new asset normally needs a small Prop subclass pointing at its MJCF. For a
manifest asset with an ``xml_path`` and no registered class, this module writes
that subclass into ``<prop package>/_generated/``
(``roboeval/envs/props/_generated/`` for RoboEval) and registers it. The class
subclasses the active framework's unseen-asset base (``ModularArticulateObject``
for RoboEval), which discovers joints and affordances and provides placement.
The result is an ordinary importable prop, so import resolution, introspection
and codegen (``self.x = <Class>(self._mojo)``) need no special case.

Output is deterministic, and a file is rewritten only when its content changes.
Writing into RoboEval's tree is refused while another framework without
``prop_package`` is active.
"""
from __future__ import annotations

from contextlib import suppress
import re
from pathlib import Path
from typing import Any, List, Optional

from robocommons import _detect_pkg_root


def _native_roboeval_root() -> Path:
    root = _detect_pkg_root("roboeval")
    if root is None:
        raise RuntimeError(
            "no roboeval checkout found (set ROBOEVAL_REPO_ROOT) — refusing to "
            "write generated props into an invented tree")
    return root


def _has_custom_unseen_synthesis(fw: Any) -> bool:
    """True only when ``fw`` is RoboEval and exposes its prop package + unseen base."""
    if getattr(fw, "name", "") != "roboeval":
        return False
    try:
        pkg = fw.prop_package()
        base_imp = fw.unseen_base_class_import()
        return bool(pkg is not None and getattr(pkg, "__path__", None) and base_imp and "import" in str(base_imp))
    except Exception:
        return False


def _refuse_cross_framework_fallback() -> None:
    """Raise RuntimeError if a non-default framework is active without full unseen-asset synthesis support.

    Falling back would either write into RoboEval's tree or write a RoboEval
    ModularArticulateObject subclass into a foreign framework's prop package.
    """
    from robocommons.core import framework as _fwmod
    fw = _fwmod._ACTIVE.get()
    try:
        _default_name = getattr(_fwmod.resolve_framework(None), "name", None)
    except Exception:
        _default_name = None  # then any active framework counts as non-default
    if fw is not None and getattr(fw, "name", None) != _default_name:
        raise RuntimeError(
            f"unseen-asset synthesis needs {type(fw).__name__}.prop_package() and "
            f"unseen_base_class_import() — refusing cross-framework synthesis for "
            f"{getattr(fw, 'name', '?')}."
        )


def _generated_dir() -> Path:
    """``<active prop package>/_generated``; RoboEval's tree only for the default framework."""
    with suppress(Exception):
        from robocommons.core.framework import active_framework
        fw = active_framework()
        if _has_custom_unseen_synthesis(fw):
            pkg = fw.prop_package()
            return Path(list(pkg.__path__)[0]) / "_generated"
    _refuse_cross_framework_fallback()
    cand = _native_roboeval_root() / "roboeval" / "envs" / "props" / "_generated"
    if cand.parent.is_dir():
        return cand
    # Creating the dir without a real checkout would make a namespace package
    # that shadows roboeval.
    raise RuntimeError(
        "no roboeval checkout found (set ROBOEVAL_REPO_ROOT) — refusing to "
        "write generated props into an invented tree")


def _generated_import_root() -> str:
    with suppress(Exception):
        from robocommons.core.framework import active_framework
        fw = active_framework()
        if _has_custom_unseen_synthesis(fw):
            pkg = fw.prop_package()
            if getattr(pkg, "__name__", None):
                return f"{pkg.__name__}._generated"
    _refuse_cross_framework_fallback()
    return "roboeval.envs.props._generated"


def _assets_root() -> Path:
    """The active framework's MJCF root; RoboEval's xmls dir only for the default framework."""
    with suppress(Exception):
        from robocommons.core.framework import active_framework
        root = active_framework().asset_root()
        if root:
            return Path(root)
    _refuse_cross_framework_fallback()
    return _native_roboeval_root() / "roboeval" / "envs" / "xmls"


_CLASS_RE = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*$")


def _snake(name: str) -> str:
    s = re.sub(r"(?<!^)(?=[A-Z])", "_", name).lower()
    return re.sub(r"[^a-z0-9_]+", "_", s).strip("_")


def _resolve_xml_abs(xml_path: str) -> Path:
    """Absolute path for a manifest ``xml_path`` (absolute or relative to the asset root).

    Raises FileNotFoundError if the file does not exist.
    """
    p = Path(xml_path)
    if not p.is_absolute():
        p = _assets_root() / xml_path
    p = p.resolve()
    if not p.is_file():
        raise FileNotFoundError(
            f"unseen-asset xml_path does not exist: {xml_path} (resolved {p})"
        )
    return p


def _rel_to_assets(xml_abs: Path) -> str:
    """The MJCF path relative to the asset root, else the absolute path.

    Either loads, since ``ASSETS_PATH / abs == abs``.
    """
    try:
        return str(xml_abs.relative_to(_assets_root()))
    except (ValueError, RuntimeError):
        # Outside the tree, or a foreign framework refused the RoboEval root.
        return str(xml_abs)


def render_generated_prop_source(class_name: str, xml_abs: Path) -> str:
    """Source of the generated prop class. Pure, no IO.

    The class sets a default ``asset_path`` in ``_parse_kwargs`` and inherits
    ``_model_path`` (``ASSETS_PATH / self.asset_path``). That is the pattern
    ``asset_introspector._resolve_xml_path`` recognizes, so joint and
    affordance discovery read this MJCF."""
    rel = _rel_to_assets(xml_abs)
    # The base class import comes from the active descriptor.
    base_import = "from roboeval.envs.props.articulate import ModularArticulateObject"
    with suppress(Exception):
        from robocommons.core.framework import active_framework
        _imp = active_framework().unseen_base_class_import()
        if _imp and "import" in _imp:
            base_import = _imp.strip()
    base_name = base_import.split("import")[-1].strip()
    return (
        '"""AUTO-GENERATED unseen-asset wrapper. DO NOT EDIT BY HAND.\n'
        "\n"
        f"Machine-written thin prop binding the MJCF at:\n"
        f"    {xml_abs}\n"
        "to the generic articulated wrapper, so a manifest-declared\n"
        "unseen asset (class + xml_path, zero hand-written Python) is a first-class\n"
        "prop — discovery, placement, and codegen all work unchanged.\n"
        '"""\n'
        "from typing import Any\n"
        "\n"
        f"{base_import}\n"
        "\n"
        "\n"
        f"class {class_name}({base_name}):\n"
        "    _CACHE_SITES = True\n"
        "\n"
        "    def _parse_kwargs(self, kwargs: dict[str, Any]):\n"
        "        # Bind this novel asset's MJCF as the default asset_path; the\n"
        "        # inherited _model_path (ASSETS_PATH / self.asset_path) then loads\n"
        "        # it, and _resolve_xml_path reads the same default for discovery.\n"
        f"        kwargs.setdefault(\"asset_path\", {rel!r})\n"
        "        super()._parse_kwargs(kwargs)\n"
    )


def synthesize_unseen_prop(
    class_name: str,
    xml_path: str,
    *,
    generated_dir: Optional[Path] = None,
) -> str:
    """Write the prop class for an unseen asset and return its module path.

    Rewrites the file only when its content would change, and creates the
    ``_generated`` package's ``__init__.py`` if missing. Returns
    ``"<prop package>._generated.<snake_case class name>"``. Raises ValueError
    if ``class_name`` is not a Python identifier and FileNotFoundError if the
    MJCF does not exist.
    """
    if not _CLASS_RE.match(class_name):
        raise ValueError(f"unseen-asset class name is not a valid identifier: {class_name!r}")
    xml_abs = _resolve_xml_abs(xml_path)
    # Resolved per call so a framework activated later writes into its own tree.
    gen_dir = Path(generated_dir) if generated_dir else _generated_dir()
    gen_dir.mkdir(parents=True, exist_ok=True)
    init = gen_dir / "__init__.py"
    if not init.exists():
        init.write_text('"""Machine-written unseen-asset prop wrappers."""\n')
    module_stem = _snake(class_name)
    target = gen_dir / f"{module_stem}.py"
    source = render_generated_prop_source(class_name, xml_abs)
    if not target.exists() or target.read_text() != source:
        target.write_text(source)
    # With a custom generated_dir the returned path may not be importable.
    return f"{_generated_import_root()}.{module_stem}"


def register_unseen_asset(
    registry: Any,
    class_name: str,
    xml_path: str,
    *,
    approx_size: Optional[tuple] = None,
    description: str = "",
    workspace_x: tuple = (0.30, 0.88),
    workspace_y: tuple = (-0.30, 0.30),
) -> str:
    """Generate the prop class and register it in ``registry``; returns ``class_name``.

    ``approx_size`` is a full (x, y, z) size in metres, default a 0.2 m cube. It
    is a placeholder so spacing math has a value before discovery measures the
    asset; a cached measured XY footprint replaces its x and y. Capabilities
    are left empty for discovery to measure.
    """
    from robocommons.assets.types import AssetAPI, AssetCategory, AssetDimensions, AssetInfo

    import_path = synthesize_unseen_prop(class_name, xml_path)
    xml_abs = _resolve_xml_abs(xml_path)
    size = tuple(approx_size) if approx_size else (0.2, 0.2, 0.2)
    # A cached measured XY footprint overrides the hint; cache only, no
    # simulation here. Z keeps the hint.
    with suppress(Exception):
        from robocommons.assets.research.measured_affordances import cached_affordances
        _rec = cached_affordances(class_name) or {}
        _mxy = _rec.get("aabb_half_extents_xy")
        if _rec.get("measured") and _mxy and len(_mxy) == 2:
            size = (round(2 * float(_mxy[0]), 4),
                    round(2 * float(_mxy[1]), 4), size[2])
    half = (size[0] / 2.0, size[1] / 2.0, size[2] / 2.0)
    info = AssetInfo(
        name=class_name,
        class_name=class_name,
        import_path=import_path,
        category=AssetCategory.FURNITURE,
        dimensions=AssetDimensions(
            half_extents=half,
            full_size=size,
            base_z=round(0.95 + half[2], 4),
            stacking_z_increment=round(size[2], 4),
            min_spacing=round(max(size[0], size[1]) + 0.02, 4),
            workspace_x=workspace_x,
            workspace_y=workspace_y,
        ),
        api=AssetAPI(
            instantiation_pattern=f"{class_name}(self._mojo)",
            is_factory_coupled=False,
        ),
        description=description or f"Unseen asset auto-registered from {xml_path} (caps MEASURED)",
        notes=[f"AUTO-REGISTERED unseen asset — import {import_path}",
               f"XML: {xml_path}", "capabilities/footprint MEASURED at discovery"],
        capabilities=set(),  # all discovered by measurement
    )
    registry._assets[class_name] = info
    if not hasattr(registry, "_registration_extras"):
        registry._registration_extras = {}
    registry._registration_extras.setdefault(class_name, {})["xml_path"] = str(xml_abs)
    return class_name


def register_unseen_assets_from_manifest(manifest: Any, registry: Any = None) -> List[str]:
    """Generate and register a class for each manifest asset with an
    ``xml_path`` and no registered class. Returns the registered names.

    An entry that fails is skipped silently and the rest still register.
    Called at manifest load and by ``cli.author``.
    """
    if registry is None:
        from robocommons.assets import registry as ar_mod
        registry = ar_mod.get_registry()
    registered: List[str] = []
    for spec in getattr(manifest, "assets", []) or []:
        # The loader schema has xml_path as a field; the CLI schema keeps it in properties.
        xml_path = getattr(spec, "xml_path", None)
        if not xml_path:
            props = getattr(spec, "properties", None)
            if isinstance(props, dict):
                xml_path = props.get("xml_path")
        cls = getattr(spec, "cls", None) or getattr(spec, "class_name", None)
        if not xml_path or not cls:
            continue
        # A registered class wins.
        if cls in getattr(registry, "_assets", {}):
            continue
        try:
            register_unseen_asset(registry, cls, xml_path)
            registered.append(cls)
        except Exception:
            continue  # skip a malformed entry, keep the rest
    return registered


__all__ = [
    "synthesize_unseen_prop",
    "render_generated_prop_source",
    "register_unseen_asset",
    "register_unseen_assets_from_manifest",
]
