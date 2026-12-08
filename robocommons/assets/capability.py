"""Open set of asset capability flags, and asset idiom-role discovery.

:func:`register_capability` adds a :class:`CapabilityFlag` from any module, so
a domain can add a flag without editing core. The built-ins are the six values
of the ``AssetCapability`` enum in ``assets/types.py`` plus ``CONTAINABLE``.
:func:`idiom_roles` reads an asset class's ``@authoring_idiom`` marks.
"""
from __future__ import annotations

import logging
from dataclasses import dataclass

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class CapabilityFlag:
    """Open string-based capability identifier.

    Compared by `name`. Created via register_capability() or by importing
    one of the module-level built-in instances below. Frozen so flags are
    hashable and safe to use as dict keys / set members.
    """
    name: str
    description: str = ""
    inferred_constraints: tuple[str, ...] = ()  # references to constraint-factory keys

    def __str__(self) -> str:
        return self.name


_REGISTRY: dict[str, CapabilityFlag] = {}


def register_capability(
    *,
    name: str,
    description: str,
    inferred_constraints: list[str] | None = None,
) -> CapabilityFlag:
    """Register a capability flag, or return the existing flag with that name.

    Domain modules call this to add flags (e.g. POURABLE, OPENABLE) without
    editing core.
    """
    if name in _REGISTRY:
        logger.debug("CapabilityFlag %r already registered; returning existing", name)
        return _REGISTRY[name]
    flag = CapabilityFlag(
        name=name,
        description=description,
        inferred_constraints=tuple(inferred_constraints or ()),
    )
    _REGISTRY[name] = flag
    return flag


def idiom_roles(cls: type) -> dict[str, str]:
    """Map each ``@authoring_idiom`` role on ``cls`` to the public method that declares it.

    Lets core use an asset's idioms (orientation, identity, identity_check, ...)
    without naming any class's methods. The asset declares a role with
    ``@authoring_idiom("orientation", ...)``; this reads the mark dict stored on
    the function as ``_robocommons_measured`` (or ``_roboeval_measured``), so no
    framework module is imported. The MRO is walked most-derived first, and the
    first method per role wins. Returns ``{}`` on any error; callers treat a
    missing role as an idiom the asset does not offer."""
    roles: dict[str, str] = {}
    seen: set[str] = set()
    try:
        for klass in getattr(cls, "__mro__", [cls]):
            for method_name, fn in vars(klass).items():
                if method_name in seen or method_name.startswith("_"):
                    continue
                mark = (getattr(fn, "_robocommons_measured", None)
                        or getattr(fn, "_roboeval_measured", None))
                if not isinstance(mark, dict):
                    continue
                seen.add(method_name)
                role = mark.get("role")
                if (mark.get("kind") == "authoring_idiom" and role
                        and role not in roles):
                    roles[str(role)] = method_name
    except Exception:
        return {}
    return roles


# ---------------------------------------------------------------------------
# Built-in capability flags: the six AssetCapability values plus CONTAINABLE
# ---------------------------------------------------------------------------
STACKABLE       = register_capability(name="STACKABLE",       description="Can be stacked vertically")
COLORABLE       = register_capability(name="COLORABLE",       description="Has set_color/get_color")
READABLE_LABELS = register_capability(name="READABLE_LABELS", description="Has semantic face labels")
GRASPABLE       = register_capability(name="GRASPABLE",       description="Can be picked up by gripper")
TARGET_ZONE     = register_capability(name="TARGET_ZONE",     description="Marks goal regions")
ROTATABLE       = register_capability(name="ROTATABLE",       description="Orientation matters for task")
CONTAINABLE     = register_capability(name="CONTAINABLE",     description="Can hold other objects")
