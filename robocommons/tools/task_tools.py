"""Core MCP tools: introspection, draft validation, IR compilation and session recall.

:func:`register_all` adds them to the ToolRegistry the MCP server exposes;
``server._bootstrap_default_registry`` calls it. Most handlers need no live
MuJoCo scene. Every tool takes typed arguments; draft code given to
``validate_task_draft`` runs only inside the validation sandbox.

Sections, in order: looking up registered assets and installing native ones;
inspecting framework modules, domain manifests and the preset scene;
validating a draft with ``run_validation_pipeline``; stashing draft entries;
compiling goal and init declarations to task code through the IR; reading the
session's original proposal and prompt; registering the tools.
"""
from __future__ import annotations

from robocommons.core.env import genv

import ast
from contextlib import suppress
import importlib
import inspect
import json
import os
import tempfile
from pathlib import Path
from typing import Any, Optional

from robocommons.core.tool_registry import ToolDefinition, ToolRegistry
from robocommons.validation.feedback import (
    draft_review_evidence as _draft_review_evidence,
    validation_experiment as _validation_experiment,
)


# ── Looking up assets ────────────────────────────────────────────────────────


def _list_assets_handler(domain: str = "") -> dict:
    """Registered assets for ``domain`` (all domains when empty).

    Imports the registry lazily so server startup does not pull in MuJoCo.
    """
    try:
        from robocommons.assets import registry as asset_registry
    except ImportError as exc:
        return {"error": f"AssetRegistry not importable: {exc}"}

    out = {}
    reg = asset_registry.get_registry() if hasattr(asset_registry, "get_registry") else asset_registry
    profiles = getattr(reg, "_assets", {}) or getattr(reg, "_profiles", {})
    for name, profile in profiles.items():
        prof_domain = getattr(profile, "domain", "") or ""
        if domain and prof_domain and prof_domain != domain:
            continue
        out[name] = {
            "name": name,
            "domain": prof_domain,
            "capabilities": list(getattr(profile, "capabilities", []) or []),
            "affordance_sites": list(getattr(profile, "affordance_sites", []) or []),
        }
    return {"domain": domain or "<all>", "assets": out, "count": len(out)}


def _query_asset_properties_handler(name: str) -> dict:
    """Return the registry entry + introspected method/property surface for one asset."""
    try:
        from robocommons.assets import registry as asset_registry
    except ImportError as exc:
        return {"error": f"AssetRegistry not importable: {exc}"}

    reg = asset_registry.get_registry() if hasattr(asset_registry, "get_registry") else asset_registry
    profiles = getattr(reg, "_assets", {}) or getattr(reg, "_profiles", {})
    if name not in profiles:
        return {
            "error": f"asset {name!r} not registered",
            "known_assets": sorted(profiles.keys())[:20],
        }
    profile = profiles[name]
    # dimensions may be a pydantic model, a plain object or a dict.
    dims_obj = getattr(profile, "dimensions", None)
    if dims_obj is None:
        dims = {}
    elif hasattr(dims_obj, "model_dump"):
        dims = dims_obj.model_dump()
    elif hasattr(dims_obj, "__dict__"):
        dims = {k: v for k, v in dims_obj.__dict__.items() if not k.startswith("_")}
    elif isinstance(dims_obj, dict):
        dims = dict(dims_obj)
    else:
        try:
            dims = dict(dims_obj)
        except (TypeError, ValueError):
            dims = {"repr": str(dims_obj)}
    # Factory kwargs derived from the class (e.g. a glyph cube's `label`), so a
    # reviewer does not reject them when __init__ lists only post-bind kwargs.
    mod_path = (
        getattr(profile, "import_path", "")
        or getattr(profile, "module_path", "")
        or ""
    )
    cls_name = getattr(profile, "class_name", "") or name
    construction: dict = {}
    try:
        if mod_path:
            import importlib
            _cls = getattr(importlib.import_module(mod_path), cls_name, None)
            if _cls is not None:
                from robocommons.assets.construction_recipe import extract_construction_recipe
                construction = extract_construction_recipe(_cls).to_dict()
    except Exception as exc:  # tool must never crash the reviewer loop
        construction = {"error": f"recipe introspection failed: {exc}"}
    return {
        "name": name,
        "domain": getattr(profile, "domain", ""),
        "capabilities": list(getattr(profile, "capabilities", []) or []),
        "affordance_sites": list(getattr(profile, "affordance_sites", []) or []),
        "dimensions": dims,
        "module": mod_path,
        "construction": construction,
    }


def _discover_asset_handler(class_name: str, module: str = "") -> dict:
    """The AssetIntrospectionReport dict for a Prop subclass, plus ``resolved_module``.

    Looks for ``class_name`` in ``module`` if given, then the asset registry,
    then the active framework's prop package. Returns an error dict when the
    class is not found or introspection fails.
    """
    cls = None
    resolved_module = ""
    # Path 1: explicit module
    if module:
        with suppress(ImportError):
            mod = importlib.import_module(module)
            cand = getattr(mod, class_name, None)
            if cand is not None:
                cls = cand
                resolved_module = module
    # Path 2: registry lookup (registered assets have an import_path on profile)
    if cls is None:
        with suppress(Exception):
            from robocommons.assets import get_registry
            reg = get_registry()
            if hasattr(reg, "get_all_assets"):
                info = reg.get_all_assets().get(class_name)
                if info is not None and getattr(info, "import_path", ""):
                    with suppress(ImportError):
                        mod = importlib.import_module(info.import_path)
                        cls = getattr(mod, class_name, None)
                        resolved_module = info.import_path
    # Path 3: scan the active framework's prop package (fail-open)
    if cls is None:
        with suppress(Exception):
            import pkgutil
            from robocommons.core.framework import active_framework
            pkg = active_framework().prop_package()
            if pkg is not None:
                for _m in pkgutil.iter_modules(
                    pkg.__path__, prefix=pkg.__name__ + "."
                ):
                    try:
                        mod = importlib.import_module(_m.name)
                    except ImportError:
                        continue
                    cand = getattr(mod, class_name, None)
                    if cand is not None:
                        cls = cand
                        resolved_module = _m.name
                        break
    if cls is None:
        return {
            "error": f"class {class_name!r} not found in any prop module",
            "class_name": class_name,
            "module_hint": module,
        }
    try:
        from robocommons.assets.asset_introspector import introspect_asset
        report = introspect_asset(cls)
    except Exception as exc:
        return {
            "error": f"introspect_asset failed: {type(exc).__name__}: {exc}",
            "class_name": class_name,
            "resolved_module": resolved_module,
        }
    out = report.to_dict()
    out["resolved_module"] = resolved_module
    return out


def _install_native_asset_handler(uid: str) -> dict:
    """Run the active framework's asset installer in this unsandboxed server process.

    Sandboxed agent code stays network-denied, so installs go through here."""
    import re
    if not isinstance(uid, str) or not re.fullmatch(r"[\w.-]{1,128}", uid):
        return {"error": "uid must be 1-128 chars of letters, digits, '_', '.', '-'"}
    from robocommons.core.framework import active_framework
    fw = active_framework()
    install = getattr(fw, "install_asset", None)
    if not callable(install):
        return {"error": f"{getattr(fw, 'name', fw)!r} provides no native asset installer"}
    try:
        return install(uid)
    except Exception as exc:  # noqa: BLE001 — tool surface: errors are data
        return {"error": f"{type(exc).__name__}: {exc}", "uid": uid}


# ── Inspecting frameworks, domains and scenes ────────────────────────────────


def _inspect_framework_module_handler(module: str, class_name: str = "") -> dict:
    """Inspect a module, class, callable or property contract on demand."""
    try:
        mod = importlib.import_module(module)
    except ImportError as exc:
        return {"error": f"import failed: {exc}", "module": module}

    out: dict[str, Any] = {"module": module, "kind": "module"}
    if class_name:
        cls = mod
        for part in class_name.split("."):
            cls = getattr(cls, part, None)
            if cls is None:
                break
        if cls is None:
            return {
                "error": f"{class_name!r} not in module {module!r}",
                "module": module,
                "module_attrs": sorted([a for a in dir(mod) if not a.startswith("_")])[:30],
            }
        if isinstance(cls, property):
            # Native state APIs often expose setters; inspect each accessor.
            out.update(kind="property", member=class_name,
                       docstring=inspect.getdoc(cls) or "",
                       accessors={name: _inspect_framework_module_handler(
                           module, f"{class_name}.{name}")
                           for name in ("fget", "fset", "fdel")
                           if getattr(cls, name) is not None})
            return out
        if inspect.isroutine(cls):
            out.update(kind="callable", member=class_name,
                       docstring=inspect.getdoc(cls) or "")
            with suppress(TypeError, ValueError):
                out["signature"] = str(inspect.signature(cls))
            with suppress(OSError, TypeError):
                out["source_path"] = inspect.getsourcefile(cls)
                out["source_line"] = inspect.getsourcelines(cls)[1]
            return out
        if not inspect.isclass(cls):
            return {
                "error": (
                    f"{class_name!r} in module {module!r} is not a class or callable "
                    f"(resolved to {type(cls).__name__}). Pass a class name "
                    f"from module_attrs below, or omit class_name to inspect "
                    f"the module surface."
                ),
                "module": module,
                "resolved_type": type(cls).__name__,
                "module_attrs": sorted([a for a in dir(mod) if not a.startswith("_")])[:30],
            }
        out["kind"] = "class"
        out["class"] = class_name
        out["docstring"] = inspect.getdoc(cls) or ""
        out["methods"] = {}
        for name, method in inspect.getmembers(cls, predicate=callable):
            if name.startswith("_"):
                continue
            try:
                signature = str(inspect.signature(method))
            except (TypeError, ValueError):
                signature = None  # extension API with no inspectable signature
            out["methods"][name] = signature
        out["properties"] = sorted(
            n for n, v in inspect.getmembers(cls)
            if isinstance(v, property)
        )
        out["bases"] = [b.__name__ for b in cls.__bases__]
        out["member_hint"] = "Query class_name='<Class>.<method_or_property>' for its exact contract; property accessors include setter/getter signatures and source locations."
    else:
        out["docstring"] = inspect.getdoc(mod) or ""
        out["public_attrs"] = sorted(a for a in dir(mod) if not a.startswith("_"))[:50]
        from robocommons.frameworks.onboarding.module_introspector import introspect_utility_modules
        function_api = introspect_utility_modules([module], max_chars=6000)
        if function_api:
            out["function_api"] = function_api
    target = cls if class_name else mod
    out["source_path"] = getattr(mod, "__file__", None)
    with suppress(OSError, TypeError, ValueError):  # builtins/extensions may expose no Python source
        out["source_path"] = inspect.getsourcefile(target) or out["source_path"]
        if class_name:
            out["source_line"] = inspect.getsourcelines(target)[1]
            out["signature"] = str(inspect.signature(target))
    return out


def _load_domain_manifest_handler(path: str) -> dict:
    """Load and validate a domain manifest YAML, registering the domain.

    Loading activates the manifest's framework and registers its assets."""
    try:
        from robocommons.core.framework import framework_name
        from robocommons.domains.manifest.loader import load_manifest
        m = load_manifest(path)
        return {
            "ok": True,
            "domain": m.name,
            "framework": getattr(m, "framework", None) or framework_name(),
            "assets": [a.cls for a in m.assets],
            "asset_count": len(m.assets),
            "constraint_count": len(m.constraints),
        }
    except FileNotFoundError as exc:
        return {"ok": False, "error": str(exc)}
    except Exception as exc:
        return {"ok": False, "error": f"{type(exc).__name__}: {exc}"}


def _query_scene_inventory_handler(preset: str = "") -> dict:
    """Inventory the bodies in the active framework's preset scene, without a live scene.

    Reports each fixed, free or articulated body, its assembly root, alias
    matches and whether it can be cloned, so an author knows what the scene
    provides before planning instances."""
    try:
        from robocommons.core.framework import active_framework
        fw = active_framework()
    except Exception as exc:
        return {"error": f"no active framework: {type(exc).__name__}: {exc}"}
    clone_capable = callable(getattr(fw, "clone_native_subtree", None))
    gen = getattr(fw, "scene_for_preset", None)
    if not callable(gen):
        return {"aliases": {}, "clone_capable": clone_capable,
                "note": "active framework has no scene_for_preset — no "
                        "native scene inventory to census"}
    try:
        import mujoco
        scene = gen(preset or None)
        base = (scene.get("base_xml") or scene.get("scene_xml")
                or scene.get("scene_xml_path") or "")
        b = str(base)
        if not b:
            return {"aliases": {}, "clone_capable": clone_capable,
                    "note": "scene_for_preset returned no scene document"}
        if len(b) < 4096 and "<" not in b and os.path.exists(b):
            model = mujoco.MjModel.from_xml_path(b)
        else:
            model = mujoco.MjModel.from_xml_string(b)
        # All jointed bodies, not just free ones: a hinged cabinet cannot be
        # cloned but intents still bind to it.
        bodies: dict = {}  # body name -> "fixed" | "free" | "articulated"
        assembly_roots: dict = {}  # body -> native assembly root
        for j in range(int(model.njnt)):
            bid = int(model.jnt_bodyid[j])
            nm = mujoco.mj_id2name(
                model, mujoco.mjtObj.mjOBJ_BODY, bid)
            if not nm:
                continue
            root = mujoco.mj_id2name(
                model, mujoco.mjtObj.mjOBJ_BODY,
                int(model.body_rootid[bid]))
            assembly_roots[nm] = root or nm
            if model.jnt_type[j] == mujoco.mjtJoint.mjJNT_FREE:
                bodies[nm] = "free"   # a free root wins: the body is placeable
            else:
                bodies.setdefault(nm, "articulated")
        # Include static geometry-bearing bodies, excluding welded children
        # of moving objects/robots. Assembly roots retain their native identity.
        for bid in range(1, int(model.nbody)):
            if not int(model.body_geomnum[bid]):
                continue
            ancestor = bid
            while ancestor and not int(model.body_jntnum[ancestor]):
                ancestor = int(model.body_parentid[ancestor])
            if ancestor:
                continue
            nm = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_BODY, bid)
            if nm:
                bodies.setdefault(nm, "fixed")
                root = int(model.body_rootid[bid])
                assembly_roots[nm] = mujoco.mj_id2name(
                    model, mujoco.mjtObj.mjOBJ_BODY, root) or nm
        names = list(bodies)
        free = [nm for nm, kind in bodies.items() if kind == "free"]
        counts = {nm: 1 for nm in names}  # body names are unique per model
        # Count and list the bodies each alias word matches, so the session can
        # spot and override a wrong match.
        # Substring match, as in bind_placeable_aliases; a framework
        # needing smarter grouping brings its own aliases.
        matches: dict = {}
        for word, target in dict(scene.get("aliases") or {}).items():
            hit = [nm for nm in names
                   if str(word).lower() in nm.lower() or str(target) == nm]
            if hit:
                counts[str(word)] = len(hit)
                matches[str(word)] = hit[:8]
        # Likely referents first: bodies matching the concrete assets the
        # interpreter pruned when it kept an abstract role.
        semantic_candidates = {}
        with suppress(TypeError, ValueError):
            plan = json.loads(genv('AUTHOR_TASK_PLAN', "{}", environ=__import__("os").environ))
            dropped = ((plan.get("metadata") or {})
                       .get("minimized_dropped_assets") or ())
            semantic_candidates = {
                str(word): [nm for nm in names
                            if str(word).lower() in nm.lower()][:8]
                for word in dropped
                if any(str(word).lower() in nm.lower() for nm in names)
            }
        return {"preset": preset or None,
                "scene_source": b if len(b) < 4096 and "<" not in b else None,
                "semantic_candidates": semantic_candidates,
                "aliases": counts,
                "alias_matches": matches, "bodies": bodies,
                "assembly_roots": assembly_roots,
                "free_body_count": len(free),
                "articulated_body_count": sum(kind == "articulated" for kind in bodies.values()),
                "fixed_body_count": sum(kind == "fixed" for kind in bodies.values()),
                "entries": {name: {"body": name, "kind": kind,
                                    "assembly_root": assembly_roots[name],
                                    "source": "preset", "spawnable": kind == "free" and clone_capable}
                            for name, kind in bodies.items()},
                "clone_capable": clone_capable}
    except Exception as exc:
        return {"error": f"{type(exc).__name__}: {exc}",
                "clone_capable": clone_capable}


# ── Validating a draft ───────────────────────────────────────────────────────


async def _validate_task_draft_handler(
    code: str = "", task_name: str = "", schema: Optional[dict] = None,
    code_path: str = "", packet_path: str = "", schema_path: str = "",
) -> dict:
    """MCP entry for validate_task_draft; the session task plan, when set, is the contract."""
    try:
        schema = _resolve_schema_input(schema, schema_path)
        plan = _session_task_plan()
        if plan is None and genv('MCP_HEADLESS_AUTHOR', environ=os.environ) == "1":
            raise ValueError("author session task plan is missing")
        if packet_path:
            from robocommons.core.task_runtime import read_candidate_packet, candidate_execution
            packet = read_candidate_packet(packet_path, task_name=task_name)
            current = candidate_execution(packet["code"], task_name, packet["schema"])
            if packet["execution"]["framework"] != current["framework"]:
                raise ValueError("candidate packet belongs to another framework")
            if schema is None:
                schema = packet["schema"]
            if not code and not code_path:
                code = packet["code"]
    except (OSError, KeyError, ValueError, TypeError) as exc:
        result = {"ok": False, "verdict": "bad_args", "error_kind": "task_plan_invalid",
                  "error": str(exc), "phases": [], "failed_at": None}
        if packet_path:
            result["hint"] = (
                "Saved candidate packets are immutable. Use an unchanged packet from "
                "the active framework with edited code_path and an explicit complete "
                "schema override; or omit packet_path and submit code_path + schema. "
                "Validation creates the revised candidate's execution metadata. "
                "Do not edit or delete the packet's execution record. Nothing was booted.")
        return result
    result = await validate_task_draft(
        code=code, task_name=task_name, schema=schema, code_path=code_path,
        task_plan=plan if plan is not None else schema,
    )
    result["contract_source"] = "session" if plan is not None else "submitted_schema"
    return result


async def validate_task_draft(
    *, task_plan: dict, code: str = "", task_name: str = "",
    schema: Optional[dict] = None, code_path: str = "",
) -> dict:
    """Run the validation pipeline on a draft once and return per-phase verdicts.

    Calls ``run_validation_pipeline``, the checks acceptance runs, with a
    300 s per-phase cap; repairs are left to the calling author. Malformed
    arguments, a task-identity mismatch or an invalid ``task_plan`` are
    rejected before any sandbox boots, and nothing starts once the wall
    deadline (``WALL_DEADLINE_EPOCH``) has passed. The draft is stashed
    (unjudged first, then judged) so it can be salvaged if the author is
    killed. Acceptance re-runs the same checks, so a pass here is advisory."""
    from robocommons.validation.pipeline import run_validation_pipeline
    from robocommons.tools.probing_tools import _resolve_task_code
    # Check every argument before a sandbox boots, so errors name the field.
    _bad = _bad_validate_args(code, code_path, schema)
    if _bad:
        return {"ok": False, "verdict": "bad_args", "error_kind": "bad_args",
                "error": _bad, "phases": [], "failed_at": None,
                "hint": "Nothing was booted — fix the call and retry."}
    code = _resolve_task_code(code, code_path)
    identity_error = _task_identity_error(task_name, schema, task_plan, code)
    if identity_error:
        return {"ok": False, "verdict": "bad_args", "error_kind": "task_identity_mismatch",
                "error": identity_error, "phases": [], "failed_at": None,
                "hint": "Nothing was booted — align code and contract, then retry."}
    # Bind before preflight and stashing so every artifact carries the same contract.
    from robocommons.validation.checks_static import schema_shape_error
    from robocommons.core.compiler.task_plan import bind_authored_schema_to_plan
    try:
        _plan_error = schema_shape_error(task_plan)
        if _plan_error:
            raise ValueError("task_plan: " + _plan_error)
        sch = bind_authored_schema_to_plan(dict(schema), task_plan)
    except (ValueError, TypeError) as exc:
        return {"ok": False, "verdict": "bad_args",
                "error_kind": ("schema_role_conflict" if "schema_role_conflict:" in str(exc)
                               else "task_plan_invalid"),
                "error": str(exc), "phases": [], "failed_at": None,
                "hint": "Nothing was booted — align code and contract, then retry."}
    # A sandbox that cannot import the framework fails every phase; refuse up
    # front (cached, about 1 s once per process).
    from robocommons.core.sandbox import preflight_sandbox_python
    try:
        preflight_sandbox_python()
    except RuntimeError as _pf_exc:
        return {"ok": False, "verdict": "infra_blocked",
                "error_kind": "environment_error", "error": str(_pf_exc),
                "phases": []}
    # Splice first: acceptance grades the spliced code, so the verdict cache key
    # must hash it. Idempotent and fail-open.
    with suppress(Exception):
        from robocommons.core.compiler.scene_compiler import splice_companions
        code = splice_companions(code, task_name)
    # Only the real deadline refuses work: sandboxes clip to it and the pipeline
    # checks it between phases. The draft is stashed even when it has passed.
    import os as _os
    _dl = genv('WALL_DEADLINE_EPOCH', "", environ=_os.environ)
    _deadline = None
    if _dl and genv('WALL_REFUSAL', "1", environ=_os.environ) not in (
            "0", "false", "off"):
        with suppress(TypeError, ValueError):
            import time as _t_wr
            _remaining = float(_dl) - _t_wr.time()
            import math as _math_wr
            if not _math_wr.isfinite(_remaining):
                raise ValueError("non-finite deadline")
            _deadline = _t_wr.monotonic() + _remaining
            if _remaining <= 0:
                with suppress(Exception):
                    _stash_write(task_name, code, sch,
                                 ok=None, suffix="unjudged", task_plan=task_plan)
                return {
                    "ok": False, "error_kind": "wall_too_close",
                    "verdict": "unjudged",
                    "wall_remaining_s": round(_remaining, 1),
                    "failed_at": None, "phases": [],
                    "hint": (
                        "Validation could not start within the remaining "
                        "budget. This draft is saved as UNVERIFIED, not "
                        "accepted. Report verification incomplete with its "
                        "path and outstanding checks; resume validation and "
                        "exact-evidence review before claiming success. "
                        "This timeout is not physical infeasibility."),
                }
    # Stash unjudged first so a SIGKILL mid-validate keeps the draft; the
    # judged stash below supersedes it. Best-effort.
    with suppress(Exception):
        if len(code or "") >= 500:
            _stash_write(task_name, code, sch, ok=None, suffix="unjudged",
                         task_plan=task_plan)
    outcome = await run_validation_pipeline(
        code=code,
        schema=sch,
        task_name=task_name,
        # Pipeline probe defaults (30/60, asset-scaled); the 300 s
        # phase cap keeps one call well inside the author's wall budget.
        phase_timeout_seconds=300.0,
        deadline_monotonic=_deadline,
    )
    code = getattr(outcome, "final_code", "") or code
    sch = dict(getattr(outcome, "final_schema", {}) or sch)
    review_evidence = _draft_review_evidence(
        code, task_name, sch, outcome, render=bool(outcome.ok))
    # Stash every judged draft so the orchestrator can salvage it if the author
    # is killed; acceptance re-runs the checks. Best-effort.
    _validated_draft = ""
    with suppress(Exception):
        if len(code or "") < 500 and not outcome.ok:
            raise RuntimeError("skip stash: trivial failed draft")
        _validated_draft = _stash_write(
            task_name, code, sch,
            ok=bool(outcome.ok),
            suffix="ok" if outcome.ok else "fail",
            failed_at=(outcome.failed_at.value
                       if outcome.failed_at else None),
            # so an author reusing a failed stash sees why it failed
            failed_phase_error=next(
                (((p.error or "")[:1500] or None)
                 for p in (outcome.phases or []) if not p.ok), None),
            review_evidence=review_evidence,
            task_plan=task_plan,
        )
    response = {
        "ok": bool(outcome.ok),
        "verdict": str(getattr(outcome, "verdict", "") or ""),
        "failed_at": (outcome.failed_at.value if outcome.failed_at else None),
        "phases": [
            {
                "phase": p.phase.value,
                "ok": p.ok,
                "error_kind": (getattr(p.error_kind, "value", None)
                               if not p.ok else None),
                "error": (p.error or "")[:1500] or None,
                "trace_tail": ((p.trace or "").strip().splitlines() or [""])[-1][:300]
                              if not p.ok else None,
                # Static guards put the predicate, reason and repair hint in
                # the trace; its last line is only a closing tag.
                **({"trace": p.trace} if not p.ok and
                   p.phase.value == "phase1_compile" and p.trace else {}),
                # The randomization phase's seed-probe verdict (seeds A/B/A),
                # shown even when it passes; absent for other phases.
                **({"seed_probe": _sp} if (_sp := _seed_probe_summary(p)) else {}),
                **({"semantic_review_obligations": _ob} if (_ob := (
                    getattr(p, "raw_probe", None) or {}).get("semantic_review_obligations")) else {}),
            }
            for p in (outcome.phases or [])
        ],
        "hint": (_phase_hint(outcome)),
        **({"evidence_path": review_evidence["privileged_state"]}
           if review_evidence.get("privileged_state") else {}),
        **({"review_evidence_complete": review_evidence["complete"]}
           if review_evidence is not None else {}),
        **({"validated_draft": _validated_draft} if _validated_draft else {}),
        **({"validated_code_path": review_evidence["code_path"]}
           if review_evidence.get("code_path") else {}),
        **({"experiment": _experiment} if (_experiment := _validation_experiment(
            outcome, _validated_draft, review_evidence)) else {}),
    }
    from robocommons.validation.feedback import bounded_validation_response
    # Leave room for transport metadata added by the MCP handler.
    return bounded_validation_response(response, review_evidence, max_bytes=7900)


def _bad_validate_args(code: str, code_path: str, schema) -> str:
    """'' when validate_task_draft's arguments are well-formed, else an error naming the field."""
    from robocommons.tools.probing_tools import _resolve_task_code
    try:
        _resolve_task_code(code, code_path)
    except ValueError as exc:
        return str(exc)
    from robocommons.validation.checks_static import schema_shape_error
    return schema_shape_error(schema)


def _seed_probe_summary(p) -> dict:
    """A phase's seed-probe verdict without the raw pose ``captures``; {} if none ran."""
    sp = (getattr(p, "raw_probe", None) or {}).get("seed_probe") or {}
    return {k: v for k, v in sp.items() if k != "captures"}


def _phase_hint(outcome) -> str:
    """Point to evidence, not a presumed cause or the entire guard roster."""
    if getattr(outcome, "ok", False):
        return ("Mechanical phases green. Return validated_draft as packet_path for the exact pair. "
                "Independent review runs after export with its own deadline; "
                "do not wait for it in the author session.")
    return ("Read evidence_path when present: these probes already ran. Resolve "
            "the earliest unsupported assumption explaining the first failure, "
            "then validate the revised bytes. Missing attribution is not "
            "physical infeasibility. Independent review follows export, not this timeout.")


def _session_task_plan() -> Optional[dict]:
    """Read the trusted session contract; malformed is never an empty plan."""
    raw = genv('AUTHOR_TASK_PLAN', environ=os.environ)
    if raw is None:
        return None
    plan = json.loads(raw)
    if not isinstance(plan, dict):
        raise ValueError("session task plan must be an object")
    return plan


def _resolve_schema_input(schema: Optional[dict], schema_path: str) -> Optional[dict]:
    """Read a complete authored schema without rebuilding it in tool arguments."""
    if not schema_path:
        return schema
    if schema is not None:
        raise ValueError("Use schema or schema_path, not both")
    value = json.loads(Path(schema_path).read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise ValueError("schema_path must contain a JSON object")
    return value


def _task_identity_error(task_name: str, schema: dict, plan: Optional[dict], code: str) -> str:
    """Apply the same task identity at validation, checkpointing and handoff."""
    expected = plan.get("task_name") if isinstance(plan, dict) else None
    expected = expected or task_name
    observed = schema.get("task_name")
    if task_name != expected or observed not in (None, "", expected):
        return (f"task_name contract mismatch: expected {expected!r}; "
                f"task_name={task_name!r}, schema.task_name={observed!r}. "
                f"Rename the Python task class and schema.task_name to {expected!r}, "
                "then validate/stash the revised code and schema together.")
    try:
        classes = [node.name for node in ast.walk(ast.parse(code)) if isinstance(node, ast.ClassDef)]
    except SyntaxError:
        return ""  # The existing static validator reports the syntax error.
    if expected and expected not in classes:
        return (f"task_name contract mismatch: expected Python class {expected!r}; "
                f"defined classes={classes!r}. Rename the task class to {expected!r}, "
                "then validate/stash the revised code and schema together.")
    return ""


# ── Stashing drafts ──────────────────────────────────────────────────────────


def _stash_draft_handler(task_name: str = "", code: str = "",
                         schema: Optional[dict] = None,
                         code_path: str = "", packet_path: str = "",
                         schema_path: str = "") -> dict:
    """Checkpoint the author's chosen code and schema as an author_pick stash entry.

    Lets an author near the deadline register a draft without validating it;
    salvage prefers it over unjudged entries and acceptance still re-validates."""
    from robocommons.tools.probing_tools import _resolve_task_code
    packet = None
    try:
        if packet_path:
            if code or code_path or schema is not None or schema_path:
                raise ValueError("packet_path selects an exact candidate; do not override code/schema")
            from robocommons.core.env import draft_stash_dir
            from robocommons.core.task_runtime import read_candidate_packet, candidate_execution
            if not Path(packet_path).resolve().is_relative_to(draft_stash_dir().resolve()):
                raise ValueError("select a candidate returned by compile/validate/stash in this session")
            packet = read_candidate_packet(packet_path, task_name=task_name)
            code, schema = packet["code"], packet["schema"]
            if packet["execution"] != candidate_execution(code, task_name, schema):
                raise ValueError("candidate runtime changed; validate it again before selecting")
        schema = _resolve_schema_input(schema, schema_path)
        code = _resolve_task_code(code, code_path)
    except (OSError, KeyError, ValueError, TypeError) as exc:
        return {"ok": False, "error": str(exc)}
    if not task_name:
        return {"ok": False, "error": "stash_draft needs task_name"}
    schema_error = ""
    plan = {}  # Retain code as non-adoptable even if the trusted plan cannot parse.
    try:
        plan = _session_task_plan()
        if isinstance(schema, dict):
            identity_error = _task_identity_error(task_name, schema, plan, code)
            if identity_error:
                return {"ok": False, "error_kind": "task_identity_mismatch", "error": identity_error,
                        "hint": "Nothing was checkpointed. Repair the task identity and retry."}
        if plan and (plan.get("metadata") or {}).get("authoring_mode") == "session":
            from robocommons.core.compiler.task_plan import bind_authored_schema_to_plan
            normalized = bind_authored_schema_to_plan(dict(schema or {}), plan)
            if packet and normalized != schema:
                raise ValueError("candidate contract changed; validate it again before selecting")
            schema = normalized
    except (ValueError, TypeError) as exc:
        schema_error = str(exc)
    try:
        path = _stash_write(task_name, code, schema,
                            ok=packet.get("ok") if packet and not schema_error else None,
                            suffix="partial_schema" if schema_error else "author_pick",
                            author_pick=not schema_error,
                            failed_at="schema" if schema_error else (packet or {}).get("failed_at"),
                            failed_phase_error=schema_error or (packet or {}).get("failed_phase_error"),
                            review_evidence=(packet or {}).get("review_evidence"),
                            task_plan=plan)
    except Exception as exc:
        return {"ok": False,
                "error": f"stash write failed: {type(exc).__name__}: {exc}"}
    if schema_error:
        return {"ok": False, "stashed": path, "error_kind": "task_plan_invalid",
                "error": schema_error,
                "hint": "Code retained, but this schema cannot be handed off. Reuse your complete candidate schema, including goal_state.strategy; then validate/stash again. No physics was run."}
    return {"ok": True, "stashed": path, "candidate_packet": path,
            "validation_pending": not (packet and packet.get("ok") is True),
            "hint": "Code and schema checkpointed together. Return packet_path in final JSON. "
                    "Registration is not acceptance; the outer pipeline validates this exact pair."}


def _stash_write(task_name: str, code: str, schema: Optional[dict], *,
                 ok, suffix: str, failed_at=None, failed_phase_error=None,
                 author_pick: bool = False, review_evidence=None,
                 task_plan: Optional[dict] = None) -> str:
    """Write one draft stash entry and return its path.

    Every stash writer uses this shape; author_loop._load_salvaged_draft reads it."""
    import time as _t
    # Same directory salvage and the prompt pointer resolve.
    from robocommons.core.env import draft_stash_dir
    _st = draft_stash_dir()
    _st.mkdir(parents=True, exist_ok=True)
    _epoch = _t.time()
    entry = {
        "epoch": _epoch, "task_name": task_name,
        "framework": _stash_framework(), "ok": ok,
        "failed_at": failed_at, "failed_phase_error": failed_phase_error,
        "code": code, "schema": dict(schema or {}),
    }
    from robocommons.core.task_runtime import candidate_execution
    entry["execution"] = candidate_execution(code, task_name, entry["schema"])
    plan = task_plan if task_plan is not None else _session_task_plan()
    if plan is not None:
        import hashlib
        entry["task_plan"] = plan
        entry["task_plan_sha256"] = hashlib.sha256(
            json.dumps(plan, sort_keys=True).encode()).hexdigest()
    # Stamp at write time: a SIGKILL can land before the post-tool hook sees it.
    from robocommons.core.env import role_agents_enabled
    if genv('WALL_DEADLINE_EPOCH', environ=os.environ) and role_agents_enabled():
        entry.update(adversarial_required=False, adversarial_ok=False,
                     review_status="pending")
    if author_pick:
        entry["author_pick"] = True
    if review_evidence is not None:
        entry["review_evidence"] = review_evidence
    # Repeated checkpoints in the same second must not replace observed evidence.
    fd, name = tempfile.mkstemp(prefix=f"{task_name}_{int(_epoch)}_",
                                suffix=f"_{suffix}.json", dir=_st)
    with os.fdopen(fd, "w") as stream:
        json.dump(entry, stream)
    return name


def _stash_framework() -> str:
    try:
        from robocommons.core.framework import active_framework
        return str(active_framework().name or "")
    except Exception:
        return ""


# ── Compiling a TaskSpec to task code ──────────────────────────────────────────


def _compile_task_ir_handler(
    domain: str = "", natural_language: str = "", goal_decls: list = None,
    init_decls: Optional[list] = None,
    invariant_decls: Optional[list] = None,
    seed: int = 0, intent: str = "",
    asset_bindings: Optional[dict] = None,
) -> dict:
    """Compile goal/init declarations to task code via the harness's deterministic IR path.

    Same domain, declarations, seed and measured workspaces give identical
    code. Never raises: failures return ok=False, with infeasible=True for an
    InfeasibleTaskError or the compiler's ir_expressibility reason."""
    from robocommons.core.compiler.task_spec import InfeasibleTaskError

    # Sessions naturally pass intent=; accept it as an alias.
    natural_language = natural_language or intent

    def _fail(reason: str, *, infeasible: bool = False,
              expressible: Optional[bool] = None) -> dict:
        out = {"ok": False, "code": None, "reason": reason,
               "infeasible": infeasible}
        if expressible is not None:
            out["ir_expressibility"] = {
                "expressible": bool(expressible), "reason": reason,
                "source": "compile_task_ir",
            }
        return out

    if not domain or not goal_decls:
        return _fail("domain and goal_decls are required "
                     "(natural_language or intent recommended)")
    if asset_bindings and not isinstance(asset_bindings, dict):
        return _fail("asset_bindings must be an object")
    try:
        # Same domain loader as the CLI; yields the manifest the orchestrator expands.
        from robocommons.tools.authoring_tools import _resolve_domain
        dom, err = _resolve_domain(domain)
        if err:
            return _fail(err["error"])
        from robocommons.core.intake.manifest_expander import (
            ManifestExpander,
            TaskRequest,
        )
        from robocommons.core.intake.manifest_input import ConstraintDecl

        def _decls(entries, *, invariants: bool = False) -> tuple:
            # Entries are {kind, params}. Unknown kinds pass through; the IR
            # lane declines them with a named reason.
            from robocommons.core.compiler.invariant_templates import is_invariant_kind
            out = []
            for entry in (entries or []):
                if not isinstance(entry, dict):
                    continue
                kind = str(entry.get("kind", "") or "")
                params = dict(entry.get("params", {}) or {})
                if invariants and not is_invariant_kind(kind):
                    params.setdefault("novel", True)
                out.append(ConstraintDecl(kind=kind, params=params))
            return tuple(out)

        req = TaskRequest(
            natural_language=natural_language,
            goal_decls=_decls(goal_decls),
            init_decls=_decls(init_decls),
            invariant_decls=_decls(invariant_decls, invariants=True),
        )
        plan = ManifestExpander().expand(dom, task_request=req)
        from robocommons.core.compiler.task_plan import (
            bind_plan_assets, minimize_plan_to_intent,
        )
        from robocommons.core.compiler.constraint_templates import canon_ref
        bindings = {canon_ref(key): value
                    for key, value in (asset_bindings or {}).items()}
        # Bind a state-change target only when exactly one articulated body
        # matches; ambiguous matches are left to the author.
        state_refs = {
            canon_ref((entry.get("params") or {}).get("articulated") or "")
            for entry in (goal_decls or []) + (init_decls or [])
            if isinstance(entry, dict)
            and str(entry.get("kind") or "") in {"state_open", "state_closed"}
        } - {""}
        if state_refs:
            inventory = _query_scene_inventory_handler(
                str(getattr(dom, "preset", "") or ""))
            kinds = inventory.get("bodies") or {}
            matches = inventory.get("alias_matches") or {}
            roots = inventory.get("assembly_roots") or {}
            for ref in state_refs - set(bindings):
                names = (matches.get(ref) or
                         [name for name in kinds
                          if ref.lower() in str(name).lower()])
                candidates = [name for name in names
                              if kinds.get(name) == "articulated"]
                if len(candidates) == 1:
                    body = roots.get(candidates[0], candidates[0])
                    bindings[ref] = {
                        "body": body,
                        "scene_fixture": kinds.get(body) != "free",
                    }
        plan = bind_plan_assets(plan, bindings)
        plan = minimize_plan_to_intent(plan)
        # Interactive edits the user approved (workspace, pre-completed steps)
        # are in the session's contract, not in the domain this call reloaded.
        with suppress(Exception):
            _contract = json.loads(genv("AUTHOR_TASK_PLAN", "", environ=os.environ) or "{}")
            _approved = (_contract.get("metadata") or {}).get("approved_field_edits") or {}
            if _approved and _contract.get("domain") == plan.domain:
                import dataclasses as _dc_fe
                if "workspace_binding" in _approved:
                    plan.metadata["workspace_binding"] = _approved["workspace_binding"]
                if "initial_state.subgoals_satisfied" in _approved:
                    plan = _dc_fe.replace(plan, initial_state=_dc_fe.replace(
                        plan.initial_state,
                        subgoals_satisfied=list(_approved["initial_state.subgoals_satisfied"])))
        # Stamp the live scene's reachable workspaces (the rows placement uses)
        # so the compiler's seat clip is plain arithmetic. With no scene or
        # robot nothing is stamped and the output is unchanged.
        with suppress(Exception):
            import robocommons.tools.mujoco_scene_tools as mst
            _sids = list(mst._MANAGER.list_ids())
            if _sids:
                _h = mst._MANAGER.get(_sids[-1])
                from robocommons.core.framework import active_framework as _afw
                _fw = _afw()
                _rbfn = getattr(_fw, "robot_base_body_id", None)
                _rbid = _rbfn(_h.env) if callable(_rbfn) else None
                if _rbid is not None:
                    _m = _d = None
                    try:  # same (m, d) resolution as _robot_state_handler
                        _ph = _fw.physics_handle(_h.env)
                        _m = getattr(_ph.model, "ptr", _ph.model)
                        _d = getattr(_ph.data, "ptr", _ph.data)
                    except Exception:
                        _m = _d = None
                    if _m is None or _d is None:
                        from robocommons.core.measured_prop import (_raw_data,
                                                               _raw_model)
                        _m, _d = _raw_model(_fw, _h.env), _raw_data(_fw, _h.env)
                    _rows = mst._surfaces_reach(_h.env, _m, _d, int(_rbid))
                    if _rows:
                        import mujoco as _mj

                        from robocommons.core.control import body_world_aabb
                        for _r in _rows:
                            _b = _mj.mj_name2id(_m, _mj.mjtObj.mjOBJ_BODY,
                                                str(_r.get("body")))
                            _ab = (body_world_aabb(_m, _d, int(_b))
                                   if _b >= 0 else None)
                            if _ab is not None:
                                _r["surface_rect_xy"] = [
                                    [float(_ab[0][0]), float(_ab[1][0])],
                                    [float(_ab[0][1]), float(_ab[1][1])]]
                        # alias -> body XY, so anchor words ('sink') resolve by geometry
                        _bodies = {}
                        for _w, _bn in dict(getattr(
                                getattr(_h.env, "object_manager", None),
                                "_aliases", None) or {}).items():
                            _b = _mj.mj_name2id(_m, _mj.mjtObj.mjOBJ_BODY,
                                                str(_bn))
                            if _b >= 0:
                                _bodies[str(_w)] = [float(_d.xpos[_b][0]),
                                                    float(_d.xpos[_b][1])]
                        plan.metadata["measured_workspaces"] = _rows
                        plan.metadata["measured_bodies"] = _bodies
        from robocommons.core.compiler.spec_builder import compile_plan_to_code
        code = compile_plan_to_code(plan, seed=int(seed))
    except InfeasibleTaskError as inf:
        # The session decides: copy this decline verbatim or re-plan with
        # other declarations. Coding around an infeasibility is forbidden.
        out = _fail(str(inf), infeasible=True, expressible=True)
        out["decline"] = {
            "reason": str(inf),
            "evidence": f"domain:{domain}: {inf}",
            "alternatives": list(getattr(inf, "alternatives", None) or ()),
        }
        return out
    except Exception as exc:  # noqa: BLE001 — tool surface: errors are data
        return _fail(f"{type(exc).__name__}: {exc}")
    if code is None:
        iex = (getattr(plan, "metadata", {}) or {}).get(
            "ir_expressibility") or {}
        reason = str(iex.get("reason") or "not IR-expressible")
        # Mixed task: keep the predicates that compile alone as a scaffold.
        # Its bindings and layout are candidates, not proof.
        scaffold = None
        scaffold_error = None
        try:
            from dataclasses import replace
            keep = []
            for pred in plan.predicates:
                one = replace(
                    plan, predicates=[pred], invariant_predicates=[],
                    metadata=dict(getattr(plan, "metadata", {}) or {}),
                )
                if compile_plan_to_code(one, seed=int(seed)) is not None:
                    keep.append(pred)
            if keep:
                partial = replace(
                    plan, predicates=keep, invariant_predicates=[],
                    metadata=dict(getattr(plan, "metadata", {}) or {}),
                )
                from robocommons.core.compiler.spec_builder import build_sources
                from robocommons.core.compiler.layout_solver import derive_layout
                layout = derive_layout(partial, build_sources(partial))
                scaffold = compile_plan_to_code(
                    partial, seed=int(seed), layout=layout)
            else:
                # No compilable goal: still emit the native lifecycle shell,
                # explicitly incomplete.
                from robocommons.core.compiler.spec_builder import build_spec
                from robocommons.core.compiler.scene_compiler import emit_class
                partial = replace(plan, predicates=[], invariant_predicates=[])
                scaffold = emit_class(build_spec(
                    partial, seed=int(seed), validate=False), validate=False).code
            if scaffold:
                from robocommons.core.framework import lifecycle_entrypoints
                tree = ast.parse(scaffold)
                task_cls = next(n for n in tree.body
                                if isinstance(n, ast.ClassDef)
                                and n.name == plan.task_name)
                success = next(n for n in task_cls.body
                               if isinstance(n, ast.FunctionDef)
                               and n.name == lifecycle_entrypoints()["success_entrypoint"])
                success.body[:0] = ast.parse(
                    "if not self._check_uncompiled_intent(): return False").body
                task_cls.body.append(ast.parse(
                    "def _check_uncompiled_intent(self):\n"
                    "    # Replace with measured checks for every missing goal/history clause.\n"
                    "    return False\n").body[0])
                scaffold = ast.unparse(ast.fix_missing_locations(tree)) + "\n"
        except Exception as exc:
            scaffold = None
            scaffold_error = f"{type(exc).__name__}: {exc}"
        if scaffold is None:
            # A missing native shell is not a missing success relation.
            from robocommons.core.framework import active_framework
            fw = active_framework()
            out = _fail(reason, expressible=False)
            out["scaffold_error"] = scaffold_error
            out["schema"] = plan.to_dict()
            out["next_action"] = {
                "skills": ["resolving-native-contracts"],
                "tool": "inspect_framework_module",
                "arguments": {"module": type(fw).__module__,
                              "class_name": type(fw).__name__},
                "instruction": (
                    "Use the registered-framework repair workflow: inspect this "
                    "descriptor and its native construction examples, then author "
                    "one compatible scratch task. The compiler produced no shell; "
                    "this is not evidence of physical infeasibility. Preserve all "
                    "intent clauses. Do not modify the framework/registry merely "
                    "to satisfy compiler coverage. Spawn the draft for a live "
                    "census, then probe and validate it in this session."),
            }
            return out
        # A missing relation is semantic authoring work, never decline
        # evidence. Keep the decision in the primary session.
        out = _fail(reason, expressible=False)
        out["schema"] = plan.to_dict()
        if scaffold_error:
            out["scaffold_error"] = scaffold_error
        out["next_action"] = {
            "skills": ["selecting-scenes-and-assets", "composing-predicates"],
            "instruction": (
                "The scaffold is unvalidated. Reuse working native lifecycle code, "
                "but revise bindings, layout and checks when measured evidence "
                "contradicts them. Resolve referent qualifiers before dependent "
                "part/reach work; compilation did not verify those qualifiers. "
                "The owner skills describe binding refinement and authoring "
                "missing goal/history clauses. Replace _check_uncompiled_intent "
                "with those real checks, never a constant True."
            ),
        }
        if scaffold:
            with suppress(Exception):
                fd, name = tempfile.mkstemp(
                    prefix="robocommons-scaffold-", suffix=".py")
                os.close(fd)
                _p = Path(name)
                _p.write_text(scaffold, encoding="utf-8")
                out["code_path"] = out["scaffold_code_path"] = str(_p)
                out["candidate_packet"] = _stash_write(
                    plan.task_name, scaffold, plan.to_dict(), ok=None, suffix="compiled")
                out["scaffold_predicate_kinds"] = [p.kind for p in keep]
                out["uncompiled_predicates"] = [
                    {"name": p.name, "kind": p.kind, "params": p.params}
                    for p in list(plan.predicates) + list(plan.invariant_predicates)
                    if p not in keep]
        return out
    out = {"ok": True, "code": code, "schema": plan.to_dict(),
           "reason": None, "infeasible": False,
           "task_name": getattr(plan, "task_name", ""),
           "ir_expressibility": {
               "expressible": True, "reason": None,
               "source": "compile_task_ir",
           }}
    # One editable source plus its full typed input packet. This is unjudged;
    # validation, not compilation, produces measured evidence.
    with suppress(Exception):
        fd, name = tempfile.mkstemp(prefix="robocommons-scaffold-", suffix=".py")
        os.close(fd)
        _scratch = Path(name)
        _scratch.write_text(code, encoding="utf-8")
        out["code_path"] = out["scaffold_code_path"] = str(_scratch)
        out["candidate_packet"] = _stash_write(
            plan.task_name, code, plan.to_dict(), ok=None, suffix="compiled")
    return out


# ── Recalling the original intent ────────────────────────────────────────────


def _recall_original_intent_handler(session_id: str = "") -> dict:
    """Read the immutable original_proposal.json from the latest (or named) session."""
    from robocommons.core.session.session_store import _get_root, list_sessions

    root = _get_root()
    if not root.exists():
        return {
            "error": "no sessions on disk yet",
            "sessions_root": str(root),
            "hint": "run /new-task to create a session",
        }
    if session_id:
        target = session_id
    else:
        sessions = list_sessions(root=root)
        if not sessions:
            return {"error": "no sessions yet", "sessions_root": str(root)}
        target = sessions[-1]
    op_path = root / target / "original_proposal.json"
    if not op_path.exists():
        return {
            "error": f"session {target!r} has no original_proposal.json",
            "session_id": target,
        }
    proposal = json.loads(op_path.read_text())
    # Read manifest for context
    mf = root / target / "manifest.json"
    manifest = json.loads(mf.read_text()) if mf.exists() else {}
    return {
        "session_id": target,
        "original_user_prompt": _read_original_prompt(root / target),
        "original_proposal": proposal,
        "domain": manifest.get("domain", ""),
        "created_at": manifest.get("created_at"),
    }


def _read_original_prompt(session_dir: Path) -> str:
    """Read the original_user_prompt from session_started event."""
    events_path = session_dir / "events.jsonl"
    if not events_path.exists():
        return ""
    for line in events_path.read_text().splitlines():
        try:
            e = json.loads(line)
        except json.JSONDecodeError:
            continue
        if e.get("event") == "session_started":
            return e.get("original_user_prompt", "")
    return ""


# ── Registering the tools ────────────────────────────────────────────────────


def register_all(reg: ToolRegistry) -> list[str]:
    """Register the core tools into ``reg`` and return their names.

    A tool already registered under the same name is replaced.
    ``server._bootstrap_default_registry`` calls this.
    """
    specs = [
        ToolDefinition(
            name="validate_task_draft",
            description=(
                "Run the AUTHORITATIVE deterministic 6-phase validation on a "
                "task-code draft (single-shot, no fix agents) → per-phase "
                "verdicts + precise error text. This is the exact "
                "judge the acceptance harness runs — validate BEFORE "
                "returning. Use failed evidence to investigate its causal dependency "
                "and validate revised code/schema. "
                "A static failure returns in milliseconds."
            ),
            handler=_validate_task_draft_handler,
            json_schema={
                "type": "object",
                "properties": {
                    "code": {"type": "string",
                             "description": "Task module source; prefer "
                                            "code_path."},
                    "code_path": {"type": "string",
                                  "description": "Editable task source path; may override the code in packet_path."},
                    "packet_path": {"type": "string", "description":
                        "Original immutable candidate_packet or validated_draft from this session. "
                        "Do not edit its bytes or execution metadata. Use with edited code_path; "
                        "pass an explicit complete schema override when revising the contract."},
                    "task_name": {"type": "string",
                                  "description": "Task class name; must match the session task_plan.task_name and schema.task_name"},
                    "schema_path": {"type": "string", "description":
                        "Path to the complete revised schema JSON object; mutually exclusive with schema."},
                    "schema": {
                        "type": "object",
                        "description": (
                            "Omit when reusing packet_path. Otherwise reuse compile_task_ir's returned schema, revising it alongside code; "
                            "do not reconstruct a second contract. Full TaskPlan: task_name, domain, intent; assets[] "
                            "{cls,count,role,handle_name,properties:{}}; predicates[] "
                            "{name,kind,spatial_class:'none'|'articulated_state'|'orientation'"
                            "|'surface_contact'|'containment'|'centroid_spread'|'centroid_distance',"
                            "references:[],params:{}}; goal_state:{strategy:'on_reset_stage'"
                            "|'set_goal_state'|'none'}. Witness boolean belongs inside "
                            "params.interaction_witness. params.interaction_required=true adds "
                            "an exact part-reach obligation, not contact history. Ordinary movable "
                            "prop-centroid reach is already checked without this flag. "
                            "false marks an observation-only "
                            "condition. A part selector alone does not require robot contact. "
                            "Donors (manifest "
                            "xml_path): properties.xml_path here + "
                            "donor_sources, never scene_props."
                        ),
                    },
                },
                "required": ["task_name"],
            },
            tags=("validation",),
        ),
        ToolDefinition(
            name="stash_draft",
            description=(
                "Checkpoint the latest complete code/schema pair for final validation. "
                "Use code_path + schema_path after edits, or packet_path for an unchanged "
                "candidate. Do this before a near-budget handoff, including pending repairs. "
                "Return the resulting packet_path. Checkpointing never grants acceptance."
            ),
            handler=_stash_draft_handler,
            json_schema={
                "type": "object",
                "properties": {
                    "task_name": {"type": "string",
                                  "description": "Task class name; must match the session task_plan.task_name and schema.task_name"},
                    "code": {"type": "string",
                             "description": "The chosen draft's source. "
                                            "Prefer code_path."},
                    "code_path": {"type": "string",
                                  "description": "compile_task_ir code_path "
                                                 "or an edited scratch .py file"},
                    "packet_path": {"type": "string", "description":
                        "Select the exact candidate_packet or validated_draft, preserving schema and evidence. "
                        "Do not combine with code, code_path or schema. Selection grants no acceptance."},
                    "schema_path": {"type": "string", "description":
                        "Path to the complete revised schema JSON object; mutually exclusive with schema."},
                    "schema": {"type": "object",
                               "description": "The task_schema dict you "
                                              "would have returned"},
                },
                "required": ["task_name"],
            },
            tags=("validation",),
        ),
        ToolDefinition(
            name="compile_task_ir",
            description=(
                "Deterministically compile an interpreted task (goal_decls + "
                "optional invariant_decls) "
                "to a task-class module and its typed schema. Optional deterministic "
                "tool inside this session, not a separate authoring lane. On ok=true "
                "use returned code_path for edits and validate with candidate_packet as packet_path to preserve its full schema; "
                "scaffold_code_path is the same writable source. Byte-identical "
                "for the same inputs; boot, placement and seed-replay are "
                "judged by validate_task_draft, not here. "
                "ok=false: add missing relation using scaffold_code_path "
                "when given. "
                "infeasible=true reports a contradiction in this declared plan/domain "
                "contract, not impossibility for every native realization. Investigate "
                "its evidence; revise only assumptions the request permits, never "
                "bypass a demonstrated physical constraint or weaken the task."
                " After a live exact-body probe, asset_bindings pins that "
                "measured body; set scene_fixture=true only when it is welded."
            ),
            handler=_compile_task_ir_handler,
            json_schema={
                "type": "object",
                "properties": {
                    "domain": {
                        "type": "string",
                        "description": "Domain name (e.g. blocks) or "
                                       "manifest YAML path",
                    },
                    "natural_language": {
                        "type": "string",
                        "description": "The end-user's task request, verbatim",
                    },
                    "intent": {
                        "type": "string",
                        "description": "Alias of natural_language.",
                    },
                    "goal_decls": {
                        "type": "array", "items": {"type": "object"},
                        "description": (
                            "Interpreted goal decls, the interpreter's shape: "
                            "[{kind, params}]"
                        ),
                    },
                    "init_decls": {
                        "type": "array", "items": {"type": "object"},
                        "description": (
                            "Optional initial-arrangement decls (the "
                            "'given that…' clause), same shape"
                        ),
                    },
                    "invariant_decls": {
                        "type": "array", "items": {"type": "object"},
                        "description": (
                            "Episode constraints [{kind, params}]. Unsupported "
                            "scopes/kinds return a free-form scaffold."
                        ),
                    },
                    "seed": {
                        "type": "integer",
                        "description": "Layout seed (default 0). Re-draw = "
                                       "same decls, different seed.",
                    },
                    "asset_bindings": {
                        "type": "object",
                        "description": "Live-probed exact body overrides, keyed "
                                       "by asset handle/role/class.",
                        "additionalProperties": {
                            "type": "object",
                            "properties": {
                                "body": {"type": "string"},
                                "scene_fixture": {"type": "boolean"},
                            },
                            "required": ["body"],
                            "additionalProperties": False,
                        },
                    },
                },
                "required": ["domain", "goal_decls"],
            },
            tags=("codegen",),
        ),
        ToolDefinition(
            name="list_assets",
            description=(
                "List registered assets for a domain. Returns name + capabilities "
                "+ affordance_sites for each. Pass empty domain to list all."
            ),
            handler=_list_assets_handler,
            json_schema={
                "type": "object",
                "properties": {
                    "domain": {
                        "type": "string",
                        "description": "Filter by registered domain. Empty = all.",
                    },
                },
                "required": [],
            },
            tags=("introspection",),
        ),
        ToolDefinition(
            name="query_asset_properties",
            description=(
                "Return full AssetProfile for one asset: capabilities, "
                "affordance_sites, dimensions, module path."
            ),
            handler=_query_asset_properties_handler,
            json_schema={
                "type": "object",
                "properties": {
                    "name": {"type": "string", "description": "Asset class name (as list_assets reports it)"},
                },
                "required": ["name"],
            },
            tags=("introspection",),
        ),
        ToolDefinition(
            name="inspect_framework_module",
            description=(
                "Reflective inspection of a framework module, class, callable or property — "
                "exact owned-function signatures, method-name→signature map, properties, base "
                "classes, and docstring. Query a dotted class_name for one "
                "member's signature and source pointer, including property getters/setters."
            ),
            handler=_inspect_framework_module_handler,
            json_schema={
                "type": "object",
                "properties": {
                    "module": {"type": "string", "description": "Dotted module path"},
                    "class_name": {"type": "string", "description": "Optional class, function, or Class.method to introspect"},
                },
                "required": ["module"],
            },
            tags=("introspection",),
        ),
        ToolDefinition(
            name="install_native_asset",
            description=(
                "Download and install one native framework asset (MolmoSpaces object uid, "
                "plus its grasps) into the framework's asset cache using the framework's own "
                "installer; returns the installed xml_path. Use this for an uninstalled library "
                "object instead of Bash or task code: sandboxed code has no network access."
            ),
            handler=_install_native_asset_handler,
            json_schema={
                "type": "object",
                "properties": {
                    "uid": {"type": "string", "description": "Native object uid (e.g. an objaverse hash)"},
                },
                "required": ["uid"],
            },
            tags=("assets",),
        ),
        ToolDefinition(
            name="discover_asset",
            description=(
                "Returns the FULL "
                "AssetIntrospectionReport for any registered Prop subclass — "
                "bases, registered capabilities, XML structure "
                "(bodies/geoms/sites/joints), novel methods (categorized), "
                "constructor kwargs, runtime attrs, AABB half-extents from "
                "primitive geoms, and per-site semantic roles with "
                "consumed_by methods + naming hints. Use this for any "
                "foreign/unfamiliar asset where the session-init asset_facts "
                "block doesn't surface enough detail. Resolves the class via "
                "AssetRegistry first, then scans known prop modules."
            ),
            handler=_discover_asset_handler,
            json_schema={
                "type": "object",
                "properties": {
                    "class_name": {
                        "type": "string",
                        "description": "Prop subclass name (see list_assets / the domain manifest)",
                    },
                    "module": {
                        "type": "string",
                        "description": "Optional dotted module path (skip the scan when known)",
                    },
                },
                "required": ["class_name"],
            },
            tags=("introspection", "auto_discovery"),
        ),
        # probe_predicate_scenarios is registered by probing_tools.register_probing_tools.
        ToolDefinition(
            name="recall_original_intent",
            description=(
                "Return the immutable original_proposal for a session. "
                "Empty session_id resolves to the most recent."
            ),
            handler=_recall_original_intent_handler,
            json_schema={
                "type": "object",
                "properties": {
                    "session_id": {
                        "type": "string",
                        "description": "Optional — defaults to most recent session.",
                    },
                },
                "required": [],
            },
            tags=("session",),
        ),
        ToolDefinition(
            name="query_scene_inventory",
            description=(
                "AUTHOR-TIME census of the active framework's native preset "
                "scene: which fixed and jointed bodies the scene itself provides "
                "(aliases: name -> count; bodies: name -> 'fixed' | 'free' | "
                "'articulated' — welded hinged FIXTURES such as ovens, "
                "fridges, cabinets and drawers are 'articulated' and are "
                "listed) and whether the framework can CLONE them for 'N "
                "instances of a scene-native prop' requests (clone_capable = "
                "the clone_native_subtree capability probe; only 'free' "
                "bodies are clonable). Use BEFORE "
                "planning multiple instances of a prop the scene owns."
            ),
            handler=_query_scene_inventory_handler,
            json_schema={
                "type": "object",
                "properties": {
                    "preset": {
                        "type": "string",
                        "description": (
                            "Framework-defined preset spec string, in the "
                            "active framework's own preset naming; empty = "
                            "the framework's default scene route."
                        ),
                    },
                },
                "required": [],
            },
            tags=("introspection", "scene"),
        ),
        ToolDefinition(
            name="load_domain_manifest",
            description=(
                "REGISTER a domain from its manifest YAML: validates the "
                "schema, activates the manifest's `framework:` descriptor, "
                "auto-registers unseen xml_path assets (machine-written "
                "wrappers), and discovers the reference corpus. Use this to "
                "bring a NEW domain/framework into the session before "
                "spawning scenes or authoring tasks against it."
            ),
            handler=_load_domain_manifest_handler,
            json_schema={
                "type": "object",
                "properties": {
                    "path": {
                        "type": "string",
                        "description": "Path to the domain manifest YAML.",
                    },
                },
                "required": ["path"],
            },
            tags=("registration", "domain"),
        ),
    ]
    names: list[str] = []
    for td in specs:
        if reg.has(td.name):
            reg.unregister(td.name)  # idempotent re-registration
        reg.register(td)
        names.append(td.name)
    return names


__all__ = ["register_all"]
