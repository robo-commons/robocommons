"""Hydrate a domain's ``DomainConfig`` and ``ValidatorConfig`` from ``manifest.yaml``.

High-level entrypoints (:func:`to_domain_registration`, :func:`synthesize_domain_config`)
turn a declarative :class:`~robocommons.domains.manifest.DomainManifest` into a
runtime :class:`~robocommons.domains.DomainConfig` without requiring a custom
``config.py``. Lower-level helpers resolve framework-scoped asset profiles
(:func:`discover_asset_profile`), domain directories (:func:`_resolve_manifest_dir`),
viewing/workspace validator configuration (:func:`_synthesize_validator_config`),
legacy asset definitions (:func:`_synthesize_asset_definitions`), and domain
predicate side-effects (:func:`_autoimport_predicates_module`).
"""
from __future__ import annotations

from contextlib import suppress
import logging
from pathlib import Path
from typing import Any, Optional

from robocommons.domains.manifest import DomainManifest

logger = logging.getLogger(__name__)


def _active_framework_name() -> str:
    """Return the active framework's name, or empty string when unavailable."""
    with suppress(Exception):
        from robocommons.core.framework import active_framework
        return str(getattr(active_framework(), "name", "") or "")
    return ""


def _manifest_framework_name(manifest: DomainManifest) -> str:
    """Return ``manifest``'s declared framework name, falling back to the active framework."""
    fw = str(getattr(manifest, "framework", None) or "").strip()
    if fw:
        return fw.lower()
    meta = getattr(manifest, "metadata", None) or {}
    if meta.get("framework_env_class"):
        return str(manifest.name or "").lower()
    return _active_framework_name()


def discover_asset_profile(class_name: str) -> Optional[Any]:
    """Look up an asset class name in the active framework's asset registry; None if unregistered."""
    reg = None
    try:
        from robocommons.assets import registry as ar_mod
        if hasattr(ar_mod, "get_registry"):
            reg = ar_mod.get_registry()
    except Exception as exc:
        logger.debug("robocommons.assets import failed: %s", exc)
    if reg is None:
        return None
    # Try getter methods in priority order.
    for attr in ("get_asset", "get_by_class", "get_profile", "get"):
        getter = getattr(reg, attr, None)
        if callable(getter):
            try:
                profile = getter(class_name)
                if profile is not None:
                    return profile
            except Exception:
                continue
    # Last resort: direct dict access
    for dict_attr in ("_assets", "_profiles"):
        d = getattr(reg, dict_attr, None)
        if isinstance(d, dict) and class_name in d:
            return d[class_name]
    return None


def to_domain_registration(manifest: DomainManifest, fallback: Any = None) -> Any:
    """Return the ``DomainConfig`` for ``manifest``.

    Returns ``fallback`` unchanged when one is given; otherwise builds the
    config with :func:`synthesize_domain_config`, so a new domain needs only
    ``manifest.yaml``.
    """
    if fallback is not None:
        return fallback
    return synthesize_domain_config(manifest)


def _resolve_manifest_dir(manifest: DomainManifest) -> Path:
    """``robocommons/domains/<name>/`` for this manifest, returned even if it does not exist."""
    from robocommons.domains import __file__ as _domains_pkg
    domains_root = Path(_domains_pkg).resolve().parent
    candidate = domains_root / manifest.name
    if candidate.is_dir():
        return candidate
    # Downstream code tolerates missing optional dirs under it.
    return candidate


def synthesize_domain_config(manifest: DomainManifest) -> Any:
    """Build a ``DomainConfig`` from a manifest and the asset registry alone.

    Used for domains with a ``manifest.yaml`` and no ``config.py``. Fields the
    manifest does not set take blocks-domain defaults (preset
    ``bimanual_setup``, ``right_shoulder`` viewing geometry). Task library
    and preset directories come from the active framework's
    ``task_library_root``/``preset_root``, else from ``task_library/`` and
    ``presets/`` under the domain directory.
    """
    # Imports local to avoid circular import at module load time.
    from robocommons.domains import DomainConfig

    logger.info(
        "synthesize_domain_config: BUILDING DomainConfig for %s from manifest.yaml",
        manifest.name,
    )
    domain_dir = _resolve_manifest_dir(manifest)
    data_dir = domain_dir / "data"
    prompt_dir = domain_dir / "prompt_fragments"
    # Task library and preset roots come from the active framework; fall back
    # to domain-local dirs.
    def _fw_root(member: str) -> Optional[Path]:
        try:
            from robocommons.core.framework import active_framework
            fn = getattr(active_framework(), member, None)
            r = fn() if callable(fn) else None
            return Path(r) if r is not None else None
        except Exception:
            return None

    _tl_root = _fw_root("task_library_root")
    candidate_task_library = (_tl_root / manifest.name) if _tl_root else None
    task_library_dir = (
        candidate_task_library if candidate_task_library and candidate_task_library.is_dir()
        else domain_dir / "task_library"
    )
    presets_dir = _fw_root("preset_root") or (domain_dir / "presets")

    # Load *.txt and *.json files from prompt_fragments/ when it exists.
    prompt_fragments: dict[str, str] = {}
    if prompt_dir.is_dir():
        import json as _json
        for p in prompt_dir.glob("*.txt"):
            try:
                prompt_fragments[p.stem] = p.read_text(encoding="utf-8")
            except Exception:
                continue
        for p in prompt_dir.glob("*.json"):
            try:
                data = _json.loads(p.read_text(encoding="utf-8"))
                prompt_fragments[p.stem] = _json.dumps(data)
            except Exception:
                continue

    # Import the domain's predicates.py first: it registers conditionals and
    # Prop classes that the steps below read from the registry.
    _autoimport_predicates_module(manifest.name)

    # Reads the registry singleton, so the props registered above are visible.
    validator_config = _synthesize_validator_config(manifest)

    # Typed asset definitions from the domain's own assets module, if any.
    asset_definitions = _synthesize_asset_definitions(manifest)

    is_roboeval = _manifest_framework_name(manifest) == "roboeval"
    default_preset = (
        manifest.preset or ("bimanual_setup" if is_roboeval else "")
    )
    available_presets = (
        list(manifest.available_presets)
        if manifest.available_presets
        else ([default_preset] if default_preset else [])
    )

    cfg = DomainConfig(
        name=manifest.name,
        display_name=manifest.display_name or manifest.name.replace("_", " ").title(),
        domain_root=domain_dir,
        data_dir=data_dir,
        prompt_fragments_dir=prompt_dir,
        task_library_dir=task_library_dir,
        presets_dir=presets_dir,
        asset_definitions=asset_definitions,
        task_categories={c: c for c in manifest.task_categories},
        structure_types={s: s for s in manifest.structure_types},
        asset_categories={a.cls: a.role for a in manifest.assets},
        goal_condition_extensions=manifest.goal_condition_extensions,
        asset_capability_extensions=manifest.asset_capability_extensions,
        prompt_fragments=prompt_fragments,
        category_guidance=manifest.category_guidance,
        default_preset=default_preset,
        available_presets=available_presets,
        validator_config=validator_config,
        success_guidance_map=dict(manifest.success_guidance_map),
        utility_modules=list(manifest.utility_modules or []),
    )
    logger.info(
        "synthesize_domain_config: %s DONE — assets=%d task_library=%s "
        "prompt_fragments=%d default_preset=%s validator_config=%s "
        "success_guidance_categories=%d",
        manifest.name, len(asset_definitions), task_library_dir.is_dir(),
        len(prompt_fragments), cfg.default_preset,
        "present" if validator_config else "none",
        len(cfg.success_guidance_map),
    )
    return cfg


def _synthesize_validator_config(manifest: DomainManifest) -> Any:
    """Build a ValidatorConfig from the manifest and the asset registry singleton.

    ``asset_dimensions`` comes from each manifest asset's registry entry;
    unregistered assets are skipped with a warning.
    """
    from robocommons.domains import ValidatorConfig
    # The same singleton codegen hydration reads.
    from robocommons.assets.registry import get_registry

    is_roboeval = _manifest_framework_name(manifest) == "roboeval"
    if is_roboeval:
        vg = {
            "camera_position": "right_shoulder",
            "visible_faces": ["back", "top", "right"],
            "primary_visible_face": "back",
            "primary_face_dir": manifest.view.primary_face_dir,
            "flat_layout_face": "top",
            "flat_layout_face_dir": [0, 0, 1],
        }
    else:
        rig_cam = ""
        with suppress(Exception):
            from robocommons.core.framework import active_framework
            _rc = getattr(active_framework(), "rig_camera", None)
            rig_cam = str(_rc() or "") if callable(_rc) else ""
        vg = {
            "camera_position": rig_cam,
            "primary_face_dir": manifest.view.primary_face_dir,
            "flat_layout_face": "top",
            "flat_layout_face_dir": [0, 0, 1],
        }

    # The framework-scoped registry, so registrations from _autoimport_predicates_module
    # are visible without leaking assets across frameworks.
    asset_dimensions: dict = {}
    _reg = get_registry()
    for spec in manifest.assets:
        info = _reg.get_asset(spec.cls)
        if info is None:
            if spec.xml_path:
                with suppress(Exception):
                    from robocommons.assets.asset_introspector import _introspect_xml
                    from robocommons.core.scene_assembly import _resolve_donor_path
                    xml_file = Path(_resolve_donor_path(spec.xml_path))
                    if xml_file.is_file():
                        *_, aabb_he = _introspect_xml(xml_file)
                        if aabb_he:
                            hx, hy, hz = aabb_he
                            asset_dimensions[spec.cls] = {
                                "half_extents": (hx, hy, hz),
                                "full_size": (round(2 * hx, 4), round(2 * hy, 4), round(2 * hz, 4)),
                            }
                            continue
                logger.debug(
                    "synthesize_validator_config: %s donor asset %s measured at runtime",
                    manifest.name, spec.cls,
                )
            elif is_roboeval and _reg.get_all_assets():
                logger.warning(
                    "synthesize_validator_config: %s asset %s not in registry "
                    "(skipping dimensions)", manifest.name, spec.cls,
                )
            else:
                logger.debug(
                    "synthesize_validator_config: %s scene-native asset %s measured at runtime",
                    manifest.name, spec.cls,
                )
            continue
        dims = getattr(info, "dimensions", None)
        if dims is None:
            continue
        # dimensions is an AssetDimensions dataclass or a dict; store a dict.
        if hasattr(dims, "__dataclass_fields__"):
            import dataclasses as _dc
            asset_dimensions[spec.cls] = _dc.asdict(dims)
        elif isinstance(dims, dict):
            asset_dimensions[spec.cls] = dict(dims)
        else:
            asset_dimensions[spec.cls] = {}

    _msg = (
        f"synthesize_validator_config: {manifest.name} populated "
        f"asset_dimensions for {len(asset_dimensions)}/{len(manifest.assets)} assets"
    )
    logger.info(_msg)
    import sys
    print(f"[hydration] {_msg}", file=sys.stderr, flush=True)

    ws_x = (
        tuple(manifest.workspace.x_range)
        if manifest.workspace.x_range is not None
        else (-10.0, 10.0)
    )
    ws_y = (
        tuple(manifest.workspace.y_range)
        if manifest.workspace.y_range is not None
        else (-10.0, 10.0)
    )
    return ValidatorConfig(
        asset_dimensions=asset_dimensions,
        workspace_bounds={
            "x": ws_x,
            "y": ws_y,
            "z_min": 0.0,
            "z_max": 10.0,
        },
        viewing_geometry=vg,
        valid_api_signatures={},
        import_path_map={},
        error_patterns={},
        fix_prompt_templates={},
        valid_predicates=[],
        active_stages=[],
    )


def _synthesize_asset_definitions(manifest: DomainManifest) -> list:
    """Asset definitions from ``<domain>.assets.get_<name>_asset_definitions()``, else [].

    The manifest alone cannot produce typed per-domain AssetInfo entries, so
    they come from the domain's own assets module when it has one.
    """
    name = manifest.name
    import importlib
    for module_path in (
        f"robocommons.domains.{name}.assets",
        f"domains.{name}.assets",
    ):
        try:
            mod = importlib.import_module(module_path)
            getter = getattr(mod, f"get_{name}_asset_definitions", None)
            if callable(getter):
                defs = getter()
                logger.info(
                    "synthesize_domain_config: %s loaded %d asset_definitions "
                    "via legacy fallback %s.get_%s_asset_definitions()",
                    name, len(defs), module_path, name,
                )
                return list(defs)
        except ModuleNotFoundError:
            continue
        except Exception as exc:
            logger.warning(
                "synthesize_domain_config: %s asset_definitions fallback "
                "failed at %s: %s",
                name, module_path, exc,
            )
            continue
    logger.info(
        "synthesize_domain_config: %s has no legacy asset_definitions module — "
        "downstream pipeline relies on @register_asset side-effects only",
        name,
    )
    return []


def _autoimport_predicates_module(domain_name: str) -> None:
    """Import ``robocommons.domains.<name>.predicates`` for its registrations; skip if absent."""
    import importlib
    mod_name = f"robocommons.domains.{domain_name}.predicates"
    try:
        mod = importlib.import_module(mod_name)
        n_pred = sum(
            1 for attr in dir(mod)
            if not attr.startswith("_") and callable(getattr(mod, attr, None))
        )
        logger.info(
            "synthesize_domain_config: imported predicates module %s "
            "(%d top-level callables — @register_conditional decorators fired)",
            mod_name, n_pred,
        )
    except ModuleNotFoundError:
        logger.debug(
            "synthesize_domain_config: no predicates module at %s (OK for "
            "framework-only domains)",
            mod_name,
        )
    except Exception as exc:
        logger.warning(
            "synthesize_domain_config: failed to import %s: %s",
            mod_name, exc,
        )
