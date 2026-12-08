"""Runtime settings and workspace paths.

Settings are environment variables read by genv() under ROBOCOMMONS_ (with
ROBOEVAL_ fallback where applicable).
"""
from __future__ import annotations

import os
import re
import sys
from pathlib import Path
from typing import Optional

# The MCP launch script marks the repo root.
_REPO_MARKER = "scripts/start_mcp.sh"
TASK_PLAN_ENV = "ROBOCOMMONS_AUTHOR_TASK_PLAN"

# Default wall-clock budgets in seconds: a whole task, and one author round
# within it.
TASK_WALL_S = 900.0
AUTHOR_WALL_S = 650.0


def task_wall_cap() -> float:
    """Task wall-clock cap in seconds; ROBOCOMMONS_TASK_WALL_CAP overrides 900."""
    return float(genv("TASK_WALL_CAP", "") or TASK_WALL_S)


def genv(name: str, default: Optional[str] = None, *, environ=None) -> Optional[str]:
    """Read ROBOCOMMONS_<name>, else ROBOEVAL_<name>.

    With the process environment, REPO_ROOT always returns repo_root().
    An explicit environ mapping is read as is, for configuring a subprocess.
    """
    if name == "REPO_ROOT" and environ is None:
        return str(repo_root())
    values = os.environ if environ is None else environ
    for prefix in ("ROBOCOMMONS_", "ROBOEVAL_"):
        if prefix + name in values:
            return values[prefix + name]
    return default


def set_runtime_env(name: str, value: str, environ=None) -> None:
    """Set ROBOCOMMONS_<name> for child processes."""
    values = os.environ if environ is None else environ
    values["ROBOCOMMONS_" + name] = value


def clear_runtime_env(name: str, environ=None) -> None:
    """Remove a setting under all prefixes, so children do not inherit it."""
    values = os.environ if environ is None else environ
    for prefix in ("ROBOCOMMONS_", "ROBOEVAL_"):
        values.pop(prefix + name, None)


def state_dir() -> Path:
    """State directory: state_root()/.robocommons."""
    return state_root() / ".robocommons"


def cache_dir(root=None) -> Path:
    """Cache directory under root (default state_root())."""
    results = Path(root if root is not None else state_root()) / "results"
    return results / ".robocommons_cache"


def validation_gate_enabled(name: str, default: bool) -> bool:
    value = genv(name.upper() + "_GATE", "1" if default else "0").strip().lower()
    if value not in {"0", "1", "true", "false", "yes", "no", "on", "off"}:
        raise ValueError(f"Invalid {name} validation gate: {value!r}")
    return value in {"1", "true", "yes", "on"}


def role_agents_enabled() -> bool:
    """Whether the primary author may dispatch native model specialists.

    ROBOCOMMONS_ROLE_AGENTS defaults to enabled."""
    return (genv("ROLE_AGENTS", "1") or "1").strip().lower() not in (
        "0", "false", "no", "off")


def repo_root(marker: str = _REPO_MARKER) -> Path:
    """Find the RoboCommons checkout (not the simulation framework's).

    ROBOCOMMONS_REPO_ROOT naming a missing directory raises ValueError.
    ROBOEVAL_REPO_ROOT is used only when it is an existing directory that is not
    a RoboEval checkout. Otherwise the nearest ancestor containing marker, else
    the installed package's parent."""
    env = os.environ.get("ROBOCOMMONS_REPO_ROOT")
    if env:
        path = Path(env).expanduser().resolve()
        if not path.is_dir():
            raise ValueError(f"ROBOCOMMONS_REPO_ROOT must name an existing directory: {path}")
        return path
    legacy = os.environ.get("ROBOEVAL_REPO_ROOT")
    if legacy:
        path = Path(legacy).expanduser().resolve()
        if path.is_dir() and not (path / "roboeval" / "__init__.py").is_file():
            return path
    here = Path(__file__).resolve()
    for ancestor in (here, *here.parents):
        if (ancestor / marker).is_file():
            return ancestor
    # No checkout marker (installed package): anchor on the package location.
    return here.parents[2]


def host_root():
    """Find the RoboEval checkout, else the enclosing Git repository, else None.

    ROBOCOMMONS_HOST_ROOT overrides discovery. A RoboEval checkout is
    recognized by roboeval/__init__.py rather than .git, so a checkout whose
    .git is a file still counts."""
    env = genv("HOST_ROOT")
    if env:
        return Path(env).expanduser().resolve()
    native = os.environ.get("ROBOEVAL_REPO_ROOT")
    if native:
        root = Path(native).expanduser().resolve()
        if (root / "roboeval" / "__init__.py").is_file():
            return root
    start = Path(repo_root() or Path(__file__).resolve().parents[2]).resolve()
    for anc in (start, *start.parents):
        for root in (anc / "thirdparty" / "RoboEval", anc):
            if (root / "roboeval" / "__init__.py").is_file():
                return root
    for anc in (start, *start.parents):
        if (anc / ".git").is_dir():
            return anc
    return None


def conda_env_python(name: str) -> Optional[str]:
    """Find a named environment under the running interpreter's Conda root.

    Uses CONDA_PREFIX when set, otherwise sys.prefix; returns None if absent.
    Checks both POSIX (bin/python) and Windows (python.exe, Scripts/python.exe) layouts."""
    prefix = Path(os.environ.get("CONDA_PREFIX") or sys.prefix)
    envs = prefix.parent if prefix.parent.name == "envs" else prefix / "envs"
    for cand in (name, f"{name}_taskgen"):
        env_dir = envs / cand
        for rel in (Path("bin") / "python", Path("python.exe"), Path("Scripts") / "python.exe"):
            p = env_dir / rel
            if p.exists():
                return str(p)
    return None


def state_root() -> Path:
    """Resolve writable session, cache and research state.

    ROBOCOMMONS_STATE_ROOT overrides the generator checkout."""
    env = genv("STATE_ROOT")
    return Path(env).expanduser().resolve() if env else Path(repo_root())


def draft_stash_dir() -> Path:
    """Resolve the shared stash used by authoring, salvage and handoff.

    ROBOCOMMONS_DRAFT_STASH overrides discovery. Otherwise
    cache_dir(repo_root())/validated_drafts/<framework>, without the framework
    directory when no framework is active."""
    env = genv("DRAFT_STASH")
    if env:
        return Path(env)
    # Namespaced by framework so a draft is never reused across frameworks.
    try:
        from robocommons.core.framework import active_framework
        fw = str(active_framework().name or "").strip()
    except Exception:
        fw = ""
    root = repo_root()
    rel = cache_dir(root) / "validated_drafts"
    if fw:
        rel = rel / fw
    return rel


# Match the RNG call regardless of how the result is assigned.
_BAKED_RNG = re.compile(r"default_rng\(\s*-?\d+\s*\)")


def draft_is_adoptable(code: str) -> bool:
    """Reject drafts matching known patterns that make every reset the same.

    Rejects a literal default_rng seed, and a line that filters on
    "if not (... is_on(" without mentioning restage. This is a text
    heuristic; it does not prove that resets vary."""
    if not code:
        return False
    if _BAKED_RNG.search(code):
        return False
    return not any(
        "is_on(" in ln and "if not (" in ln and "restage" not in ln
        for ln in code.splitlines()
    )


def draft_matches_plan_assets(draft: dict, assets) -> bool:
    """Whether a stashed draft preserves the current plan's asset bill."""
    expected = {}
    bound_bodies = []
    for asset in assets:
        cls = getattr(asset, "cls", None) or (
            asset.get("cls") if isinstance(asset, dict) else None)
        if cls:
            expected[str(cls)] = expected.get(str(cls), 0) + int(
                getattr(asset, "count", 1) if not isinstance(asset, dict)
                else asset.get("count") or 1)
        properties = (getattr(asset, "properties", None)
                      if not isinstance(asset, dict)
                      else asset.get("properties")) or {}
        if properties.get("body"):
            bound_bodies.append(str(properties["body"]))
    if not expected:
        return True
    schema = draft.get("schema") if isinstance(draft, dict) else None
    rows = ((schema or {}).get("assets_used") or (schema or {}).get("assets")
            or []) if isinstance(schema, dict) else []
    actual = {}
    for row in rows:
        if not isinstance(row, dict):
            continue
        cls = str(row.get("cls") or row.get("class_name") or "")
        if cls:
            actual[cls] = actual.get(cls, 0) + int(row.get("count") or 1)
    code = str(draft.get("code") or "")
    return actual == expected and all(body in code for body in bound_bodies)
