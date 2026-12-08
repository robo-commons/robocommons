"""Domain manifest YAML loading, framework activation, and preflight validation.

High-level role:
  Parses ``manifest.yaml`` into a validated ``DomainManifest``, activates its
  explicit or auto-discovered ``FrameworkDescriptor``, populates optional
  reference corpora, and runs preflight asset/predicate grounding checks.

Low-level layout:
  1. Path & framework helpers: ``resolve_manifest_path``,
     ``activate_framework_for_manifest``, ``_autodiscover_reference_corpus``.
  2. Asset/YAML normalization: ``_resolve_asset_classes``, ``read_manifest_yaml``
     (resolving relative ``xml_path`` and ``framework_example_roots``).
  3. Public entrypoints: ``load_manifest`` (activating explicit ``framework`` or
     calling ``ensure_framework_descriptor`` when ``metadata.framework_env_class``
     is set) and ``validate_manifest`` (returning ``ValidationReport``).
"""
from __future__ import annotations

from contextlib import suppress
import logging
from dataclasses import dataclass
from pathlib import Path
from typing import List, Union

import yaml

from robocommons.domains.manifest.schema import DomainManifest

logger = logging.getLogger(__name__)


def _task_library_candidates() -> List[Path]:
    """The active framework's task_library root, if any.

    :func:`load_manifest` fills an empty reference_corpus from it; corpora are
    optional, so no root means no corpus."""
    cands: List[Path] = []
    with suppress(Exception):
        from robocommons.core.framework import active_framework
        root = active_framework().task_library_root()
        if root is not None:
            cands.append(Path(root))
    return cands


def resolve_manifest_path(domain: str) -> Union[Path, None]:
    """The manifest file for ``domain``; None when the domain has no manifest.

    The file this session loaded (ROBOCOMMONS_MANIFEST_PATH, set by
    ``load_authoring_domain``) wins when its name matches, so a domain file
    passed by path is found, even one that reuses a shipped domain's name.
    Otherwise ``domains/<domain>/manifest.yaml`` under the nearest ancestor of
    this file that has one."""
    from robocommons.core.env import genv
    loaded = genv("MANIFEST_PATH")
    if loaded:
        with suppress(Exception):
            data = yaml.safe_load(Path(loaded).read_text()) or {}
            # Same precedence as the schema's AliasChoices("domain", "name").
            if str(data.get("domain") or data.get("name") or "") == domain:
                return Path(loaded)
    here = Path(__file__).resolve()
    for ancestor in here.parents:
        cand = ancestor / "domains" / domain / "manifest.yaml"
        if cand.is_file():
            return cand
    return None


def activate_framework_for_manifest(spec) -> bool:
    """Activate an explicit framework; unresolved selections cannot author tasks."""
    if not spec:
        return False
    from robocommons.core.framework import set_framework_by_name
    if not set_framework_by_name(str(spec)):
        raise ValueError(f"Cannot activate explicitly selected framework {spec!r}")
    return True


def _autodiscover_reference_corpus(domain_name: str) -> List[str]:
    """Task names (file stems) in ``<task_library>/<domain_name>/*.py``; [] when none."""
    for root in _task_library_candidates():
        domain_dir = root / domain_name
        if domain_dir.is_dir():
            return sorted(
                p.stem for p in domain_dir.glob("*.py")
                if p.stem != "__init__"
            )
    return []


def _resolve_asset_classes(manifest: DomainManifest, errors: List[str]) -> None:
    """Normalize human-spelled ``assets[].class`` names to registered classes, in place.

    Exact names pass; misses go through match_asset, and unresolved names add
    an error with close matches to ``errors``. Specs with xml_path are
    deliberately unregistered and skipped. No registry means no check.
    """
    try:
        from robocommons.assets.registry import get_registry
        registered = get_registry().get_all_assets()
    except Exception:
        return
    if not registered:
        return
    from types import SimpleNamespace

    from robocommons.core.compiler.constraint_templates import match_asset
    candidates = [SimpleNamespace(cls=name) for name in registered]
    for spec in manifest.assets:
        if spec.cls in registered:
            continue  # exact name — resolves as-is
        if spec.xml_path:
            continue  # unseen asset: intentionally unregistered
        try:
            hit = match_asset(spec.cls, candidates)
        except Exception:
            hit = None
        if hit is not None:
            logger.info(
                "manifest %s: assets[].class %r normalized to registered "
                "class %r", manifest.name, spec.cls, hit.cls,
            )
            spec.cls = hit.cls
            continue
        import difflib
        close = difflib.get_close_matches(spec.cls, list(registered), n=3)
        hint = (
            f" — did you mean {close[0]!r}? (close matches: {close})"
            if close else ""
        )
        errors.append(
            f"assets[].class {spec.cls!r} matches no registered asset{hint}"
        )


@dataclass
class ValidationReport:
    """Result of preflight manifest validation."""

    manifest: DomainManifest | None
    errors: List[str]
    warnings: List[str]

    @property
    def ok(self) -> bool:
        return self.manifest is not None and not self.errors


def read_manifest_yaml(path: Union[str, Path]) -> dict:
    """Read a manifest YAML into a dict, resolving its relative paths.

    ``xml_path`` values and ``metadata.framework_example_roots`` entries that
    start with ``./`` or ``../`` resolve against the manifest's directory, and
    ``~/`` against the home directory. Bare names are left for the
    framework's asset root. Raises FileNotFoundError for a missing file and
    ValueError when the YAML root is not a mapping.
    """
    path = Path(path).expanduser().resolve()
    if not path.is_file():
        raise FileNotFoundError(f"manifest not found: {path}")
    raw = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(raw, dict):
        raise ValueError(f"manifest YAML must be a mapping at the root, got {type(raw).__name__}")

    def local(value):
        if isinstance(value, str) and value.startswith(("./", "../")):
            return str((path.parent / value).resolve())
        if isinstance(value, str) and value.startswith("~/"):
            return str(Path(value).expanduser().resolve())
        return value

    for asset in raw.get("assets", []) if isinstance(raw.get("assets"), list) else []:
        if not isinstance(asset, dict):
            continue
        for fields in (asset, asset.get("properties")):
            if isinstance(fields, dict) and "xml_path" in fields:
                fields["xml_path"] = local(fields["xml_path"])
    metadata = raw.get("metadata")
    if isinstance(metadata, dict) and isinstance(metadata.get("framework_example_roots"), list):
        metadata["framework_example_roots"] = [local(p) for p in metadata["framework_example_roots"]]
    return raw


def load_manifest(path: Union[str, Path], *,
                  activate_framework: bool = True) -> DomainManifest:
    """Load and schema-validate a domain manifest YAML.

    Raises FileNotFoundError for a missing file and ValueError on schema
    violations or a framework that cannot be activated. Does not check
    assets against the registry; :func:`validate_manifest` does, and returns
    a report instead of raising.

    Side effects: activates ``manifest.framework``, fills an empty
    ``reference_corpus`` from the framework's task library, and registers
    ``xml_path`` assets as generated props.

    Pass ``activate_framework=False`` when scanning many manifests, as
    ``DomainRegistry.auto_discover`` does. Activation is process-wide and
    sandbox children inherit it, so a scan would leave the last manifest's
    framework active.
    """
    path = Path(path).expanduser().resolve()
    logger.info("load_manifest: opening %s", path)
    manifest = DomainManifest.model_validate(read_manifest_yaml(path))
    logger.info(
        "load_manifest: %s parsed — assets=%d constraints=%d explicit_ref_corpus=%d",
        manifest.name, len(manifest.assets), len(manifest.constraints),
        len(manifest.reference_corpus),
    )
    # Activate manifest.framework, or auto-register when framework_env_class is set.
    if activate_framework:
        if manifest.framework:
            if activate_framework_for_manifest(manifest.framework):
                logger.info("manifest %s: framework=%s activated",
                            manifest.name, manifest.framework)
        elif manifest.metadata.get("framework_env_class"):
            from robocommons.frameworks.onboarding.auto_register import (
                ensure_framework_descriptor,
            )
            activated = ensure_framework_descriptor(
                path.parent, manifest.metadata, domain=manifest.name,
            )
            if activated:
                logger.info("manifest %s: auto-registered descriptor %s activated",
                            manifest.name, activated)
    # Fill an empty reference_corpus from the live task_library.
    if not manifest.reference_corpus:
        discovered = _autodiscover_reference_corpus(manifest.name)
        if discovered:
            manifest = manifest.model_copy(update={"reference_corpus": discovered})
            logger.info(
                "manifest %s: auto-discovered %d reference tasks from task_library/%s/",
                manifest.name, len(discovered), manifest.name,
            )
    # Register unseen assets (xml_path, no class) as generated props; a failure
    # never blocks loading.
    try:
        if any(getattr(a, "xml_path", None) for a in manifest.assets):
            from robocommons.frameworks.roboeval.unseen_assets import register_unseen_assets_from_manifest
            wrapped = register_unseen_assets_from_manifest(manifest)
            if wrapped:
                logger.info("manifest %s: auto-registered unseen assets %s",
                            manifest.name, wrapped)
    except Exception as exc:
        logger.debug("manifest %s: unseen-asset auto-register skipped (%s)",
                     manifest.name, exc)
    return manifest


def validate_manifest(path: Union[str, Path]) -> ValidationReport:
    """Preflight: schema check + asset-registry resolution + predicate grounding.

    Returns a report rather than raising — caller can render the full list of issues.
    """
    errors: List[str] = []
    warnings: List[str] = []
    manifest: DomainManifest | None = None

    try:
        manifest = load_manifest(path)
    except FileNotFoundError as exc:
        errors.append(str(exc))
        return ValidationReport(None, errors, warnings)
    except Exception as exc:  # pydantic ValidationError or YAML parse error
        errors.append(f"schema: {exc}")
        return ValidationReport(None, errors, warnings)

    # Flag constraint targets that name no declared asset class. `declared` keeps
    # the original spellings too, so constraints using either still match.
    declared = set(manifest.asset_classes())
    _resolve_asset_classes(manifest, errors)
    declared |= set(manifest.asset_classes())
    for c in manifest.constraints:
        if not hasattr(c, "requires"):
            continue  # Template declarations are grounded by ManifestExpander.
        for pred in list(c.requires) + list(c.forbids) + list(c.allows):
            ref_assets: List[str] = []
            kind = getattr(pred, "kind", None)
            if kind == "state" or kind == "touch":
                ref_assets.append(getattr(pred, "asset", ""))
            elif kind == "on":
                ref_assets.extend([getattr(pred, "top", ""), getattr(pred, "bottom", "")])
            elif kind == "adjacent":
                ref_assets.extend([getattr(pred, "a", ""), getattr(pred, "b", "")])
            elif kind == "support_count":
                # 'any_block' / 'any_block_above_surface' are universal, not specific assets.
                continue
            for r in ref_assets:
                if not r:
                    continue
                # Universal targets (containing "any_") pass.
                if r.startswith("any_"):
                    continue
                if r not in declared:
                    errors.append(
                        f"constraint {c.id!r} references asset {r!r} not in manifest.assets"
                    )

    return ValidationReport(manifest, errors, warnings)
