"""Call the authoring agent's MCP tools natively on one task bundle, then run the six phases.

Usage (from the framework's interpreter, with its *_REPO_ROOT variables set):
    python scripts/check_native_tools.py FRAMEWORK BUNDLE_DIR

FRAMEWORK is a framework name (roboeval, libero, molmospaces) or an adapter's
module:Class spec. BUNDLE_DIR is a saved task folder holding code/task.py and
code/task.schema.json. The task's domain file (recorded in the task, or given
with --domain) is loaded first, as during authoring. Prints one JSON line and
exits non-zero if any tool call or validation phase fails. No model calls.
"""
import argparse
import asyncio
import json
import os
import sys
import time
from pathlib import Path

parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
parser.add_argument("framework", help="framework name or adapter module:Class spec")
parser.add_argument("bundle", type=Path, help="saved task folder, e.g. results/sessions/SESSION_ID/TASK_NAME")
parser.add_argument("--domain", help="domain name or file the task was generated from "
                    "(default: the file recorded in the task)")
args = parser.parse_args()
framework, bundle = args.framework, args.bundle
for required in ("code/task.py", "code/task.schema.json"):
    if not (bundle / required).is_file():
        parser.error(f"{bundle / required} not found; BUNDLE_DIR must be a saved task folder")
os.environ["ROBOCOMMONS_FRAMEWORK"] = framework
os.environ.setdefault("ROBOCOMMONS_MCP_HEADLESS_AUTHOR", "1")  # the author's tool surface
os.environ["ROBOCOMMONS_DRAFT_VERDICT_REUSE"] = "0"  # run all six phases live, never a cached pass

from robocommons.cli.author import load_authoring_domain  # noqa: E402
from robocommons.tools.server import _bootstrap_default_registry  # noqa: E402
from robocommons.validation.runner import run_validation_pipeline  # noqa: E402

code = (bundle / "code" / "task.py").read_text()
schema = json.loads((bundle / "code" / "task.schema.json").read_text())
task = schema["task_name"]
# Load the task's domain as authoring did, so objects loaded from MJCF files are registered.
domain = args.domain or (schema.get("metadata") or {}).get("manifest_source") or ""
if not args.domain and not Path(domain).is_file():
    domain = schema.get("domain") or ""  # moved bundle: fall back to a shipped domain name
# The scene the task was generated in: an explicit --preset is repeated, and the
# effective preset is what the scene inventory reads.
preset = str((schema.get("metadata") or {}).get("preset") or "")
preset_override = str((schema.get("metadata") or {}).get("preset_override") or "")
# Objects added with --asset during authoring are in the task's assets but not the domain file.
saved = []
for asset in [*((schema.get("metadata") or {}).get("domain_assets") or []), *(schema.get("assets") or [])]:
    if isinstance(asset, dict):
        cls = str(asset.get("cls") or asset.get("class") or "")
        xml = str((asset.get("properties") or {}).get("xml_path") or asset.get("xml_path") or "")
        if cls and xml and (cls, xml) not in saved:
            saved.append((cls, xml))
try:
    from robocommons.cli.author import _resolve_domain_arg
    from robocommons.domains.manifest.loader import read_manifest_yaml
    # Classes the domain file already loads from an MJCF file. Matched by class, not
    # path, so a moved domain file whose ./ paths now resolve elsewhere adds nothing.
    declared = {str(a.get("class") or a.get("cls")) for a in
                read_manifest_yaml(_resolve_domain_arg(domain)).get("assets") or []
                if isinstance(a, dict)
                and (a.get("xml_path") or (a.get("properties") or {}).get("xml_path"))}
    extra = tuple(f"{cls}={xml}" for cls, xml in saved if cls not in declared)
    load_authoring_domain(domain, preset=preset_override, extra_assets=extra, onboard=False)
except (SystemExit, Exception) as exc:
    sys.exit(f"cannot load the task's domain {domain!r} ({exc}); pass --domain NAME_OR_FILE")

from robocommons.core.framework import active_framework, resolve_framework  # noqa: E402
requested = resolve_framework(framework)
if requested is None or type(requested) is not type(active_framework()):
    sys.exit(f"the task's domain uses framework {type(active_framework()).__name__}, "
             f"not {framework!r}; pass the matching FRAMEWORK")
registry = _bootstrap_default_registry()
calls = []


def call(tool, **args):
    started = time.time()
    try:
        out = asyncio.run(registry.ainvoke(tool, args))
        ok = bool(out.get("ok", "error" not in out)) if isinstance(out, dict) else out is not None
        error = out.get("error") if isinstance(out, dict) else None
    except Exception as exc:
        out, ok, error = None, False, repr(exc)
    calls.append({"tool": tool, "ok": ok, "s": round(time.time() - started, 2),
                  "error": str(error)[:300] if error else None})
    return out if isinstance(out, dict) else {}


scene = call("mujoco_spawn_scene", code=code, task_name=task).get("scene_id")
if scene:
    state = call("mujoco_scene_state", scene_id=scene, work_surfaces=True)
    props = state.get("props") or []
    props = list(props) if isinstance(props, dict) else [p.get("name") for p in props if isinstance(p, dict)]
    call("query_scene_inventory", preset=preset)
    call("mujoco_robot_state", scene_id=scene)
    call("mujoco_camera_state", scene_id=scene)
    if len(props) >= 2:
        call("mujoco_classify_prop_role", scene_id=scene, prop=props[0])
        call("mujoco_check_collision", scene_id=scene, prop_a=props[0], prop_b=props[1])
        call("mujoco_sample_placements", scene_id=scene, prop=props[0], relation="beside",
             targets=[props[1]], n=3, seed=0)
    call("mujoco_settle", scene_id=scene)
    call("mujoco_eval_success", scene_id=scene)
    call("mujoco_render_snapshot", scene_id=scene, label="check")
    call("mujoco_close_scene", scene_id=scene)
call("probe_predicate_scenarios", task_code=code, task_name=task)

from robocommons.authoring.orchestrator.config import OrchestrationConfig  # noqa: E402
limits = OrchestrationConfig()  # the same validation limits authoring starts with
outcome = asyncio.run(run_validation_pipeline(code, schema, task_name=task,
                                              cpu_seconds=limits.cpu_seconds,
                                              wall_timeout_seconds=limits.wall_seconds,
                                              phase_timeout_seconds=600))
phases = [[str(getattr(p.phase, "value", p.phase)), p.ok] for p in outcome.phases]
ok = all(c["ok"] for c in calls) and bool(outcome.ok)
print(json.dumps({"framework": framework, "task": task, "ok": ok, "calls": calls, "phases": phases}))
sys.exit(0 if ok else 1)
