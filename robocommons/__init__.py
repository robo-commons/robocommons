"""robocommons — framework-agnostic MuJoCo task-generation pipeline.

Importing the package locates native framework checkouts (RoboEval, plus any
listed in ``ROBOCOMMONS_FRAMEWORK_PKGS``) without importing their simulation
packages and adds them to ``sys.path``. For each framework an explicit
``<PKG>_REPO_ROOT`` wins, then a checkout in or above this package, then the
installed package. The generator workspace is resolved separately by
:mod:`robocommons.core.env`.
"""
from __future__ import annotations

from robocommons.core.env import genv

from contextlib import suppress
import os
import sys
from pathlib import Path


# Import names, checkout names and override names are not always identical.
# Markers identify real packages without executing native import-time setup.
_NATIVE_LAYOUTS = {
    "roboeval": ("ROBOEVAL_REPO_ROOT", ("thirdparty/RoboEval",), "roboeval/__init__.py"),
    "libero": ("LIBERO_REPO_ROOT", ("thirdparty/LIBERO",),
               "libero/libero/__init__.py"),
    "molmo_spaces": ("MOLMOSPACES_REPO_ROOT", ("thirdparty/molmospaces",),
                     "molmo_spaces/__init__.py"),
}


def _detect_pkg_root(pkg: str) -> Path | None:
    """Resolve a native package's import anchor without importing the package.

    Tries a valid ``<PKG>_REPO_ROOT`` override, then a checkout in or above this
    package, then the installed package. Every candidate must contain the
    package's marker file, so a stray directory named ``libero`` cannot shadow
    the real framework.
    """
    env_name, checkouts, marker = _NATIVE_LAYOUTS.get(pkg, (
        f"{pkg.upper()}_REPO_ROOT", (f"thirdparty/{pkg}",), f"{pkg}/__init__.py"))

    def checked(value):
        root = Path(value).expanduser().resolve()
        return root if (root / marker).is_file() else None

    # Also accept the spelling derived from the package name
    # (MOLMO_SPACES_REPO_ROOT alongside MOLMOSPACES_REPO_ROOT).
    for name in dict.fromkeys((env_name, f"{pkg.upper()}_REPO_ROOT")):
        explicit = os.environ.get(name)
        if explicit:
            root = checked(explicit)
            if root is not None:
                return root
    here = Path(__file__).resolve().parent
    for ancestor in (here, *here.parents):
        for candidate in (*[ancestor / path for path in checkouts], ancestor):
            root = checked(candidate)
            if root is not None:
                return root
    with suppress(ImportError, ValueError):
        import importlib.util
        spec = importlib.util.find_spec(pkg)
        if spec:
            # Search locations cover both ordinary packages and PEP 420
            # namespaces; no parent-package import is needed for these names.
            for location in spec.submodule_search_locations or ():
                root = checked(Path(location).parent)
                if root is not None:
                    return root
    return None


# FRAMEWORK_PKGS (read through genv, e.g. ROBOCOMMONS_FRAMEWORK_PKGS) lists extra
# host packages to resolve, comma-separated. Each root found goes on sys.path and
# is exported as its <PKG>_REPO_ROOT.
_ROBOEVAL_ROOT = _detect_pkg_root("roboeval")
for _extra_pkg in genv('FRAMEWORK_PKGS', "", environ=os.environ).split(","):
    _extra_pkg = _extra_pkg.strip()
    if not _extra_pkg or _extra_pkg == "roboeval":
        continue
    _key = _NATIVE_LAYOUTS.get(_extra_pkg, (f"{_extra_pkg.upper()}_REPO_ROOT",))[0]
    _root = _detect_pkg_root(_extra_pkg)
    if _root:
        _rs = str(_root)
        if _rs not in sys.path:
            sys.path.insert(0, _rs)
        os.environ[_key] = _rs

if _ROBOEVAL_ROOT is not None:
    root_str = str(_ROBOEVAL_ROOT)
    repo_root = str(Path(__file__).resolve().parents[1])

    # Make `roboeval.*` and `robocommons.*` resolve without polluting top-level names.
    # Append, never prepend: the host environment keeps precedence.
    for p in (root_str, repo_root):
        if p not in sys.path:
            sys.path.append(p)

    # Publish for subprocess inheritance (additive, de-duplicated, host first).
    existing = os.environ.get("PYTHONPATH", "")
    existing_parts = [x for x in existing.split(os.pathsep) if x]
    merged = []
    for p in (*existing_parts, root_str, repo_root):
        if p and p not in merged:
            merged.append(p)
    os.environ["PYTHONPATH"] = os.pathsep.join(merged)
    # Keep a ROBOEVAL_REPO_ROOT that points at an existing directory; replace a
    # missing or stale one so child processes see the resolved root.
    legacy_root = os.environ.get("ROBOEVAL_REPO_ROOT")
    if not legacy_root or not Path(legacy_root).expanduser().is_dir():
        os.environ["ROBOEVAL_REPO_ROOT"] = root_str


__all__ = ["_ROBOEVAL_ROOT"]
