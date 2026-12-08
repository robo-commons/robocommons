"""Preflight checks for ``author --check``: runtime imports, declared files and MCP startup."""
from __future__ import annotations

import shutil
from pathlib import Path

from robocommons.core.env import repo_root, state_root
from robocommons.core.framework import active_framework, optional_capabilities
from robocommons.core.sandbox import framework_runtime_environment, run_in_framework_runtime

_IMPORT_CHECK = '''
import importlib.metadata, json, pathlib, sys
from robocommons.core.framework import active_framework
fw = active_framework()
root = fw.asset_root()  # Includes the adapter's native config bootstrap.
for statement in fw.framework_imports():
    exec(statement, {})
import mujoco
versions = {}
for package in ("mujoco", "numpy", "pydantic", "mcp"):
    versions[package] = importlib.metadata.version(package)
print(json.dumps({"python": sys.executable, "versions": versions,
                  "asset_root": str(root) if root else None}))
'''

# The preset path authoring boots through (any framework with scene_for_preset),
# uncached so a stale composed scene cannot hide a missing native scene file.
# It returns scene paths unchecked, so a missing file would surface only at boot.
_PRESET_CHECK = '''
import json, os, sys
os.environ["ROBOCOMMONS_SCENE_CACHE"] = "0"
from robocommons.core.scene_assembly import build_preset_env_kwargs
job = json.load(sys.stdin)
kw = build_preset_env_kwargs(job["preset"], robot=job["robot"])
paths = {v for k, v in (kw or {}).items() if isinstance(v, str)
         and (k.endswith("_path") or (k == "scene_xml" and not v.lstrip().startswith("<")))}
problems = [f"native scene file not found: {p}" for p in sorted(paths) if not os.path.isfile(p)]
if not kw:  # None: the framework found no scene XML for this preset
    problems.append("no native scene for this preset; download it or fix the preset")
print(json.dumps({"problems": problems}))
'''

# Frameworks that boot presets from their own files (RoboEval) read them through
# preset_asset_types, which raises FileNotFoundError for a preset that does not resolve.
_PRESET_FILE_CHECK = '''
import json, sys
from robocommons.core.framework import active_framework
job = json.load(sys.stdin)
try:
    active_framework().preset_asset_types(job["preset"])
    problems = []
except FileNotFoundError as exc:
    problems = [f"native preset file not found: {exc}"]
print(json.dumps({"problems": problems}))
'''


def check_setup(domain) -> dict:
    """Check the selected runtime, declared files and MCP; no simulation/Claude."""
    from robocommons.authoring.claude.agent import _preflight_mcp_server
    from robocommons.core.scene_assembly import _resolve_donor_path

    fw = active_framework()
    python, env = framework_runtime_environment()
    report = {"ok": False, "domain": domain.domain, "framework": fw.name,
              "preset": getattr(domain, "preset", None) or domain.metadata.get("preset"),
              "robot": domain.metadata.get("robot"),
              "assets": [
                  {
                      "class": a.cls,
                      "role": a.role,
                      "count": a.count,
                      **({"variants": a.properties["variants"]} if a.properties.get("variants") else {}),
                      **({"xml_path": a.properties["xml_path"]} if a.properties.get("xml_path") else {}),
                  }
                  for a in getattr(domain, "assets", ())
              ],
              "generator_root": str(repo_root()), "state_root": str(state_root()),
              "python": python, "native_root": str(getattr(fw, "sandbox_pythonpath", lambda: None)() or ""),
              "claude": shutil.which("claude", path=env.get("PATH")), "errors": [],
              "optional_capabilities": optional_capabilities(fw),
              "scope": "Native imports, declared asset files and MCP startup; "
                       "not authentication, scene feasibility or policy execution."}
    errors = report["errors"]
    try:
        report["runtime"] = run_in_framework_runtime(_IMPORT_CHECK, {}, timeout_s=60)
    except Exception as exc:
        errors.append(str(exc))
    if not errors:
        asset_root = report["runtime"].get("asset_root")
        missing = []
        for asset in domain.assets:
            value = asset.properties.get("xml_path")
            if not value:
                continue
            path = Path(value)
            candidates = [path] if path.is_absolute() else [
                *([Path(asset_root) / path] if asset_root else []), _resolve_donor_path(value)]
            if not any(p.is_file() for p in candidates):
                missing.append({"asset": asset.cls, "xml_path": value})
        report["missing_asset_files"] = missing
        if missing:
            errors.append("Declared MJCF assets are missing; install native assets or fix xml_path.")
        preset = getattr(domain, "preset", None) or domain.metadata.get("preset")
        snippet = (_PRESET_CHECK if callable(getattr(fw, "scene_for_preset", None))
                   else _PRESET_FILE_CHECK if callable(getattr(fw, "preset_asset_types", None))
                   else None)
        if preset and snippet:
            try:
                problems = run_in_framework_runtime(
                    snippet, {"preset": preset, "robot": domain.metadata.get("robot")},
                    timeout_s=300)["problems"]
            except Exception as exc:
                problems = [str(exc)]
            report["preset"] = {"name": preset, "problems": problems}
            if problems:
                errors.append(f"Preset {preset!r} does not resolve: {problems}")
        try:
            _preflight_mcp_server(env, repo_root=repo_root())
            report["mcp"] = "ready"
        except Exception as exc:
            errors.append(str(exc))
    if not report["claude"]:
        errors.append("Claude Code is not on PATH; install it and authenticate before authoring.")
    report["ok"] = not errors
    return report
