"""Domain configuration contracts and runtime discovery registry.

High-level orchestration and validation consume :class:`DomainConfig` and
:class:`ValidatorConfig` to resolve presets, prompt fragments, asset categories,
workspace bounds, and domain-specific validation rules without hard-coding a
benchmark. :class:`DomainRegistry` discovers packaged domains from either a
declarative ``manifest.yaml`` (hydrated via :mod:`robocommons.domains.hydration`)
or a legacy ``config.py``, and tracks the currently selected active domain.
"""
from __future__ import annotations

from robocommons.core.env import genv

import importlib.util
import logging
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class ValidatorConfig:
    """Domain-specific validation configuration.

    Contains all data the validation pipeline needs to perform domain-aware
    checks: asset dimensions, workspace bounds, API signatures, import paths,
    error patterns with fixes, predicate lists, and active validation stages.
    """
    asset_dimensions: Dict[str, Dict[str, Any]] = field(default_factory=dict)
    workspace_bounds: Dict[str, Any] = field(default_factory=dict)
    viewing_geometry: Dict[str, Any] = field(default_factory=lambda: {
        "camera_position": "right_shoulder",
        "visible_faces": ["back", "top", "right"],
        "primary_visible_face": "back",
        "primary_face_dir": [-1, 0, 0],
        "flat_layout_face": "top",
        "flat_layout_face_dir": [0, 0, 1],
    })
    valid_api_signatures: Dict[str, Dict] = field(default_factory=dict)
    import_path_map: Dict[str, str] = field(default_factory=dict)
    error_patterns: Dict[str, Dict] = field(default_factory=dict)
    fix_prompt_templates: Dict[str, str] = field(default_factory=dict)
    valid_predicates: List[str] = field(default_factory=list)
    active_stages: List[str] = field(default_factory=list)
    container_surface_offsets: Dict[str, float] = field(default_factory=dict)


@dataclass(frozen=True)
class DomainConfig:
    """Domain plugin interface. Pure data, no methods.

    A domain either defines a module-level ``DOMAIN_CONFIG`` in its
    ``config.py`` or gets one built from its ``manifest.yaml`` by
    ``hydration.adapter.synthesize_domain_config``.
    """

    # Identity
    name: str
    display_name: str

    # Paths
    domain_root: Path
    data_dir: Path
    prompt_fragments_dir: Path
    task_library_dir: Path
    presets_dir: Path

    # Asset registry entries
    asset_definitions: List[Any] = field(default_factory=list)

    # Domain-specific enum types as dicts (name -> value)
    task_categories: Dict[str, str] = field(default_factory=dict)
    structure_types: Dict[str, str] = field(default_factory=dict)
    asset_categories: Dict[str, str] = field(default_factory=dict)

    # Goal condition and capability extensions (beyond shared core)
    goal_condition_extensions: Dict[str, str] = field(default_factory=dict)
    asset_capability_extensions: Dict[str, str] = field(default_factory=dict)

    # Prompt fragments, loaded as text
    prompt_fragments: Dict[str, str] = field(default_factory=dict)

    # Category guidance for task generation
    category_guidance: Dict[str, str] = field(default_factory=dict)

    # Reference data file names (relative to data_dir)
    base_tasks_file: str = "base_tasks.json"
    base_assets_file: str = "base_assets.json"
    base_task_codes_file: str = "base_task_codes.json"

    # Preset references
    default_preset: str = ""
    available_presets: List[str] = field(default_factory=list)

    # Validation pipeline configuration (optional, populated per-domain)
    validator_config: Optional['ValidatorConfig'] = None

    # Per-category success-check guidance from manifest.success_guidance_map.
    # Set by manifest-only domains.
    success_guidance_map: Dict[str, Any] = field(default_factory=dict)

    # Native modules listed to the author; it fetches signatures with
    # inspect_framework_module. Set by manifest-only domains.
    utility_modules: List[str] = field(default_factory=list)


_global_registry: Optional['DomainRegistry'] = None


class DomainRegistry:
    """Discovers and manages domain plugins.

    Usage:
        registry = DomainRegistry.auto_discover(domains_dir)
        config = registry.select(cfg["domain"])
        active = registry.active
    """

    def __init__(self) -> None:
        self._domains: Dict[str, DomainConfig] = {}
        self._active: Optional[DomainConfig] = None

    @classmethod
    def auto_discover(cls, domains_dir: Path) -> DomainRegistry:
        """Register every domain found under ``domains_dir``.

        A subdirectory with ``config.py`` registers its ``DOMAIN_CONFIG``; one
        with only ``manifest.yaml`` gets a config built from the manifest.
        With ``ROBOCOMMONS_DOMAIN_MANIFEST_ONLY=1`` the manifest wins when both
        exist. A broken ``config.py`` raises; a broken manifest is logged and
        skipped.
        """
        registry = cls()
        if not domains_dir.is_dir():
            raise FileNotFoundError(f"Domains directory not found: {domains_dir}")

        # Sibling infrastructure packages that are not domains.
        _INFRA_DIRS = {"manifest", "hydration"}

        # Prefer manifest.yaml over config.py when both exist (default: config.py wins).
        import os as _os
        _prefer_manifest = genv('DOMAIN_MANIFEST_ONLY', "", environ=_os.environ).strip() in {"1", "true", "True", "yes"}

        logger.info(
            "DomainRegistry.auto_discover: scanning %s (prefer_manifest=%s)",
            domains_dir, _prefer_manifest,
        )
        print(
            f"[hydration] DomainRegistry.auto_discover: scanning "
            f"{domains_dir} (prefer_manifest={_prefer_manifest})",
            file=sys.stderr,
            flush=True,
        )
        _hydration_telemetry: Dict[str, str] = {}

        for candidate in sorted(domains_dir.iterdir()):
            if not candidate.is_dir() or candidate.name.startswith("_"):
                continue
            if candidate.name in _INFRA_DIRS:
                logger.debug("auto_discover: skip infra subpackage %s", candidate.name)
                continue

            config_file = candidate / "config.py"
            manifest_file = candidate / "manifest.yaml"

            # A missing sentinel path routes this domain through the manifest branch.
            if _prefer_manifest and manifest_file.exists():
                config_file = candidate / "_force_manifest_only_sentinel.no"

            if not config_file.exists():
                # Manifest-only domain: build the DomainConfig from manifest.yaml.
                if manifest_file.exists():
                    try:
                        from robocommons.domains.manifest import load_manifest
                        from robocommons.domains.hydration.adapter import (
                            to_domain_registration as _manifest_to_registration,
                        )
                        # Do not activate frameworks while scanning; the run
                        # activates its own domain's framework.
                        manifest = load_manifest(
                            manifest_file, activate_framework=False)
                        registry._domains[manifest.name] = _manifest_to_registration(
                            manifest, fallback=None,
                        )
                        _hydration_telemetry[manifest.name] = "manifest_only"
                        logger.info(
                            "auto_discover: hydrated %s via MANIFEST-ONLY path "
                            "(assets=%d, constraints=%d, reference_corpus=%d)",
                            manifest.name,
                            len(manifest.assets),
                            len(manifest.constraints),
                            len(manifest.reference_corpus),
                        )
                        print(
                            f"[hydration] {manifest.name}: MANIFEST-ONLY  "
                            f"assets={len(manifest.assets)}  "
                            f"constraints={len(manifest.constraints)}  "
                            f"reference_corpus={len(manifest.reference_corpus)}",
                            file=sys.stderr,
                            flush=True,
                        )
                        continue
                    except NotImplementedError:
                        # No config can be built without config.py; skip below.
                        pass
                    except Exception as _exc:
                        logger.warning(
                            "domain %s: manifest.yaml present but failed to "
                            "register as manifest-only (%s); skipping.",
                            candidate.name, _exc,
                        )
                        _hydration_telemetry[candidate.name] = f"manifest_failed:{_exc!r}"
                        continue
                logger.debug(
                    "auto_discover: skip %s (no config.py, no manifest.yaml)",
                    candidate.name,
                )
                continue

            module_name = f"domains.{candidate.name}.config"
            spec = importlib.util.spec_from_file_location(module_name, config_file)
            if spec is None or spec.loader is None:
                raise ImportError(
                    f"Domain '{candidate.name}' config.py could not be loaded"
                )
            module = importlib.util.module_from_spec(spec)
            sys.modules[module_name] = module
            spec.loader.exec_module(module)

            domain_config = getattr(module, "DOMAIN_CONFIG", None)
            if domain_config is None:
                raise ImportError(
                    f"Domain '{candidate.name}' config.py has no DOMAIN_CONFIG"
                )
            if not isinstance(domain_config, DomainConfig):
                raise TypeError(
                    f"Domain '{candidate.name}' DOMAIN_CONFIG is not a DomainConfig instance"
                )

            registry._domains[domain_config.name] = domain_config
            _hydration_telemetry[domain_config.name] = "legacy_config_py"
            logger.info(
                "auto_discover: hydrated %s via LEGACY config.py path "
                "(asset_definitions=%d, prompt_fragments=%d, default_preset=%s)",
                domain_config.name,
                len(domain_config.asset_definitions or []),
                len(domain_config.prompt_fragments or {}),
                domain_config.default_preset or "(none)",
            )
            print(
                f"[hydration] {domain_config.name}: LEGACY config.py  "
                f"asset_definitions={len(domain_config.asset_definitions or [])}  "
                f"prompt_fragments={len(domain_config.prompt_fragments or {})}  "
                f"default_preset={domain_config.default_preset or '(none)'}",
                file=sys.stderr,
                flush=True,
            )

        # One summary line per registry.
        if _hydration_telemetry:
            logger.info(
                "auto_discover: %d domain(s) registered — %s",
                len(_hydration_telemetry),
                ", ".join(f"{n}={src}" for n, src in sorted(_hydration_telemetry.items())),
            )
            print(
                f"[hydration] SUMMARY: {len(_hydration_telemetry)} domain(s) — "
                + ", ".join(f"{n}={src}" for n, src in sorted(_hydration_telemetry.items())),
                file=sys.stderr,
                flush=True,
            )
        else:
            logger.warning("auto_discover: NO domains registered from %s", domains_dir)
            print(f"[hydration] WARN: NO domains registered from {domains_dir}", file=sys.stderr, flush=True)

        return registry

    def select(self, domain_name: str) -> DomainConfig:
        """Select active domain by name. Raises KeyError if not found."""
        global _global_registry
        if domain_name not in self._domains:
            available = list(self._domains.keys())
            raise KeyError(
                f"Domain '{domain_name}' not found. Available: {available}"
            )
        self._active = self._domains[domain_name]
        _global_registry = self
        return self._active

    @classmethod
    def get_active(cls) -> DomainConfig:
        """Return the active DomainConfig from the global singleton.

        Raises RuntimeError if no domain has been selected yet.
        """
        if _global_registry is None or _global_registry._active is None:
            raise RuntimeError(
                "No domain selected. Call DomainRegistry.auto_discover() "
                "and registry.select() before using fix/validation pipeline."
            )
        return _global_registry._active

    @property
    def active(self) -> DomainConfig:
        """Return the active domain config. Raises RuntimeError if none selected."""
        if self._active is None:
            raise RuntimeError("No domain selected. Call select() first.")
        return self._active
