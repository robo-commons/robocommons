"""
Domain manifest schema, loading and registration.

Public API:
- load_manifest(path) -> DomainManifest
- validate_manifest(path) -> ValidationReport
- register_domain_from_manifest(path, registry=None) -> DomainConfig
- DomainManifest, AssetSpec, Constraint, Predicate, Expr: the Pydantic models
  that define the YAML format (``schema`` and ``constraints``).

docs/task_generation.md ("Writing a domain file") lists the fields; examples/manifests/ has examples.
"""
from robocommons.domains.manifest.schema import (
    DomainManifest,
    AssetSpec,
    WorkspaceSpec,
    ViewSpec,
    LandmarkSpec,
    RobotPoseSpec,
)
from robocommons.domains.manifest.constraints import (
    Constraint,
    Predicate,
    Expr,
    AlwaysExpr,
    AndExpr,
    OrExpr,
    NotExpr,
    UntilExpr,
    StatePredicate,
    TouchPredicate,
    OnPredicate,
    AdjacentPredicate,
    SupportCountPredicate,
)
from robocommons.domains.manifest.loader import load_manifest, validate_manifest

__all__ = [
    # Schemas
    "DomainManifest",
    "AssetSpec",
    "WorkspaceSpec",
    "ViewSpec",
    "LandmarkSpec",
    "RobotPoseSpec",
    # Constraints
    "Constraint",
    "Predicate",
    "Expr",
    "AlwaysExpr",
    "AndExpr",
    "OrExpr",
    "NotExpr",
    "UntilExpr",
    "StatePredicate",
    "TouchPredicate",
    "OnPredicate",
    "AdjacentPredicate",
    "SupportCountPredicate",
    # Loader
    "load_manifest",
    "validate_manifest",
    # Canonical registration entrypoint
    "register_domain_from_manifest",
]


def register_domain_from_manifest(
    path,
    registry=None,
):
    """Load a manifest, build its DomainConfig and add it to a DomainRegistry.

    Loading also activates the manifest's framework (see
    :func:`load_manifest`). Registering the same ``manifest.name`` again
    replaces the earlier entry. The domain is registered, not selected: call
    ``select`` on the registry to make it active.

    Args:
        path: Path to manifest.yaml.
        registry: The DomainRegistry to add to. When None, uses the
            module-global registry that ``DomainRegistry.get_active`` reads,
            creating it if needed.

    Returns:
        The DomainConfig built from the manifest.

    Raises:
        FileNotFoundError: manifest file missing.
        ValueError: schema validation failure (propagated from Pydantic).
    """
    # Local import: hydration.adapter imports this package, so importing it at
    # module level would be circular.
    from pathlib import Path as _Path

    import robocommons.domains as _domains_pkg
    from robocommons.domains.hydration.adapter import synthesize_domain_config

    manifest = load_manifest(_Path(path))
    config = synthesize_domain_config(manifest)

    if registry is None:
        registry = _domains_pkg._global_registry
        if registry is None:
            registry = _domains_pkg.DomainRegistry()
            _domains_pkg._global_registry = registry

    registry._domains[config.name] = config
    return config
