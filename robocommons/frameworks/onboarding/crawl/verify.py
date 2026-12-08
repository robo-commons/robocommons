"""Check drafted recipes by running them, and cache the boot recipe that works.

Boots envs from recipes, finds the physics handle on a live env
(``research_control_seam``) and the robot root in a compiled model
(``discover_robot_base_body``), and runs throwaway checks of the eval-dispatch
companion and native-body cloning. ``validate_and_cache_construction`` records
results in the research ledger.
"""
from __future__ import annotations

from robocommons.core.env import genv

from contextlib import suppress
from typing import Optional

from robocommons.frameworks.onboarding.crawl.reflect import _import_obj
from robocommons.frameworks.onboarding.crawl.recipes import (
    _default_example_roots,
    discover_construction_recipe,
    discover_make_recipe,
    discover_registry_recipe,
)
from robocommons.frameworks.onboarding.crawl.render import _emit_field


_RECIPE_ERRORS = (ImportError, AttributeError, NameError, TypeError, SyntaxError)


def _boot_from_recipe(recipe, env_cls):
    """Build a real env from a constructor or ``make`` recipe, with seed 0.

    Used by ``_exec_validates`` and ``_verify_native_clone_echo``; closes any
    partially constructed env if ``reset()`` fails mid-boot."""
    src = (
        "def _make(cls, seed=0):\n"
        "    env = None\n"
        "    try:\n"
        + "\n".join("        " + i for i in recipe["imports"]) + "\n"
        + "\n".join("        " + b for b in recipe["body"].splitlines()) + "\n"
        "    except Exception:\n"
        "        if env is not None:\n"
        "            try:\n"
        "                env.close()\n"
        "            except Exception:\n"
        "                pass\n"
        "        raise\n"
    )
    ns: dict = {}
    exec(src, ns)  # noqa: S102 — recipe is derived from the framework's own code
    return ns["_make"](env_cls, 0)


def _resolve_seam_model(env, seam: Optional[str]):
    """Resolve a native ``mujoco.MjModel`` from ``env`` using ``seam`` or standard fallbacks."""
    import mujoco
    if seam:
        cur = env
        for hop in [p for p in seam.split(".") if p and p != "__direct__"]:
            cur = getattr(cur, hop, None)
        if cur is not None:
            for attr in ("mj_model", "model", "_model"):
                m = getattr(cur, attr, None)
                for cand in (m, getattr(m, "ptr", None), getattr(m, "_model", None)):
                    if isinstance(cand, mujoco.MjModel):
                        return cand
    from robocommons.core.measured_prop import _raw_model
    return _raw_model(None, env)


def _resolve_seam_data(env, seam: Optional[str]):
    """Resolve a native ``mujoco.MjData`` from ``env`` using ``seam`` or standard fallbacks."""
    import mujoco
    if seam:
        cur = env
        for hop in [p for p in seam.split(".") if p and p != "__direct__"]:
            cur = getattr(cur, hop, None)
        if cur is not None:
            for attr in ("current_data", "mj_data", "data", "_data"):
                d = getattr(cur, attr, None)
                for cand in (d, getattr(d, "ptr", None), getattr(d, "_data", None)):
                    if isinstance(cand, mujoco.MjData):
                        return cand
    from robocommons.core.measured_prop import _raw_data
    return _raw_data(None, env)


def _exec_validates(recipe, env_cls) -> str:
    """Boot and reset an env from ``recipe``; returns 'ok', 'recipe_error' or 'infra_error'.

    On success also stores the env's ``control_seam``, ``robot_base_body``, and
    ``rig_camera`` on the recipe, so they are cached with it. Always closes the
    booted env before returning."""
    env = None
    try:
        env = _boot_from_recipe(recipe, env_cls)
        if env is None:
            return "recipe_error"
        try:
            recipe["control_seam"] = research_control_seam(env)
        except Exception:
            recipe["control_seam"] = None
        _model = None
        try:
            _model = _resolve_seam_model(env, recipe.get("control_seam"))
            _rb = discover_robot_base_body(_model)
            recipe["robot_base_body"] = (
                {"name": _rb[1], "n_actuated": _rb[2]} if _rb else None)
        except Exception:
            recipe["robot_base_body"] = None
        try:
            recipe["rig_camera"] = (
                discover_rig_camera(_model, robot_base_body=recipe.get("robot_base_body"))
                if _model is not None else None
            )
        except Exception:
            recipe["rig_camera"] = None
        return "ok"
    except _RECIPE_ERRORS:
        return "recipe_error"
    except Exception:
        return "infra_error"
    finally:
        if env is not None:
            with suppress(Exception):
                close = getattr(env, "close", None)
                if callable(close):
                    close()


def research_control_seam(env) -> Optional[str]:
    """Find the physics handle on a booted env, as a dotted path from the env.

    Inspects ``env`` and ``getattr(env, "unwrapped", None)`` (for Gymnasium
    wrappers), detecting dm_control/robosuite physics handles (single- or
    multi-hop, e.g. ``"sim"``, ``"unwrapped.sim"``, ``"_mojo.physics"``) as well
    as direct ``(MjModel, MjData)`` pairs on ``env`` or ``env.unwrapped``
    (returning ``"__direct__"`` or ``"unwrapped.__direct__"``)."""
    import mujoco

    def _is_physics(obj) -> bool:
        return all(hasattr(obj, a) for a in ("model", "data", "step"))

    def _has_mj_pair(obj) -> bool:
        m = getattr(obj, "model", None) or getattr(obj, "mj_model", None)
        d = getattr(obj, "data", None) or getattr(obj, "current_data", None) or getattr(obj, "mj_data", None)
        has_m = any(isinstance(c, mujoco.MjModel)
                    for c in (m, getattr(m, "ptr", None), getattr(m, "_model", None)))
        has_d = any(isinstance(c, mujoco.MjData)
                    for c in (d, getattr(d, "ptr", None), getattr(d, "_data", None)))
        return has_m and has_d

    targets = [("", env)]
    unwrapped = getattr(env, "unwrapped", None)
    if unwrapped is not None and unwrapped is not env:
        targets.append(("unwrapped.", unwrapped))
    inner = getattr(env, "env", None)
    if inner is not None and inner is not env and inner is not unwrapped:
        targets.append(("env.", inner))

    for prefix, target in targets:
        cand_map: dict = {}
        with suppress(TypeError):
            cand_map.update(vars(target))
        for prop_name in ("sim", "physics", "_mojo", "mojo"):
            if prop_name not in cand_map:
                with suppress(Exception):
                    val = getattr(target, prop_name, None)
                    if val is not None:
                        cand_map[prop_name] = val
        for name in sorted(cand_map):
            if name in ("unwrapped", "env", "_env"):
                continue
            val = cand_map[name]
            if val is None:
                continue
            # Prefer the inner .physics: a wrapper (RoboEval's Mojo) also has
            # model/data/step, but the stability service reads the dm_control Physics.
            ph = getattr(val, "physics", None)
            if ph is not None and (_is_physics(ph) or _has_mj_pair(ph)):
                return f"{prefix}{name}.physics"
            if _is_physics(val) or _has_mj_pair(val):
                return f"{prefix}{name}"
        # Direct (MjModel, MjData) attributes on target (e.g. Gymnasium MujocoEnv).
        has_direct_model = any(
            isinstance(getattr(target, a, None), mujoco.MjModel)
            for a in ("mj_model", "model", "_model")
        )
        has_direct_data = any(
            isinstance(getattr(target, a, None), mujoco.MjData)
            for a in ("current_data", "mj_data", "data", "_data")
        )
        if has_direct_model and has_direct_data:
            return f"{prefix}__direct__"
    return None


def _exec_validates_registry(reg) -> str:
    """Check that the registered config name resolves to a class via the framework's getter.

    No env is booted. The registry is consulted first (re-importing could trip
    double registration); otherwise the example is imported from its own
    directory, retried once. Returns 'ok', 'recipe_error' or 'infra_error'."""
    import importlib
    import importlib.util
    import os
    import uuid
    file = reg.get("module_file")
    name = reg.get("config_name")
    getter_mod, getter = reg.get("registry_module"), reg.get("getter")
    if not (file and name and getter_mod and getter):
        return "recipe_error"

    def _resolves() -> bool:
        gfn = getattr(importlib.import_module(getter_mod), getter)
        return isinstance(gfn(name), type)

    with suppress(Exception):  # not yet registered — import the example to fire the decorator
        if _resolves():
            return "ok"
    def _exec_example() -> bool:
        cwd = os.getcwd()
        try:
            os.chdir(os.path.dirname(file))
            spec = importlib.util.spec_from_file_location(
                f"_robocommons_registry_{uuid.uuid4().hex[:6]}", file)
            mod = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(mod)
            return True
        except Exception:
            return False
        finally:
            os.chdir(cwd)

    # Some frameworks (molmospaces) fail the first import per process while
    # provisioning a cache and succeed on the second, so retry once.
    if not _exec_example() and not _exec_example():
        # An environment fault, not a wrong recipe; do not cache it.
        return "infra_error"
    try:
        # The example imported cleanly, so a name that does not resolve means
        # a wrong recipe.
        return "ok" if _resolves() else "recipe_error"
    except _RECIPE_ERRORS:
        return "recipe_error"
    except Exception:
        return "infra_error"


def _tier2_echo_episode(recipe, config_cls) -> str:
    """Run one minimal episode from the registered echo config.

    Boots through the discovered config->sampler->env chain in
    ``recipe['boot']``, resets, steps a few no-op actions and calls the judge
    entrypoint if it takes no arguments. Returns 'ok', 'fail: why' (caller
    demotes) or 'skip: why' (caller keeps the tier-1 verdict); missing framework
    deps or assets are a skip. Never raises.

    Minimal episode, not the full both-polarity spec ladder; upgrade
    when a dispatch map registers but its bare-config episode misreports viability.
    """
    import os
    if genv('CRAWL_TIER2_EPISODE', "1", environ=os.environ) == "0":
        return "skip: disabled via ROBOCOMMONS_CRAWL_TIER2_EPISODE=0"
    boot = recipe.get("boot") or {}
    if not all(boot.get(k) for k in ("sampler_field", "sampler_kwarg",
                                     "sampler_build", "sampler_env_attr")):
        return ("skip: no discovered config→sampler→env boot chain "
                "(build_from_config recipe absent)")
    try:
        cfg = config_cls()
    except Exception as exc:
        # A bare config may need fields even on a healthy framework;
        # skip rather than blame the recipe.
        return (f"skip: bare echo config not constructible "
                f"({type(exc).__name__}: {exc})")
    env = None
    try:
        with suppress(Exception):
            cfg.seed = 0
        sampler = getattr(
            getattr(cfg, boot["sampler_field"]), boot["sampler_kwarg"])(cfg)
        getattr(sampler, boot["sampler_build"])()
        env = getattr(sampler, boot["sampler_env_attr"])
        if env is None:
            return "fail: boot chain produced no env"
        if callable(getattr(env, "reset", None)):
            env.reset()
        # Zero actions when the action shape is known, else raw physics steps
        # (unchanged ctrl is the no-op).
        shape = None
        try:
            spec = (env.action_spec()
                    if callable(getattr(env, "action_spec", None))
                    else getattr(env, "action_space", None))
            shape = getattr(spec, "shape", None)
        except Exception:
            shape = None
        if shape and callable(getattr(env, "step", None)):
            import numpy as np
            for _ in range(3):
                env.step(np.zeros(shape))
        else:
            seam = research_control_seam(env)
            if not seam:
                return ("skip: no discoverable action spec or physics handle "
                        "to step")
            ph = env
            for part in [p for p in seam.split(".") if p and p != "__direct__"]:
                ph = getattr(ph, part)
            if callable(getattr(ph, "step", None)):
                for _ in range(3):
                    ph.step()
            else:
                import mujoco
                mujoco.mj_step(
                    _resolve_seam_model(env, seam),
                    _resolve_seam_data(env, seam),
                    nstep=3,
                )
        # The judge must return a truth value without raising; called only if
        # it takes no arguments.
        judge = recipe.get("success_entrypoint")
        if judge:
            fn = (getattr(env, judge, None)
                  or getattr(getattr(env, "task", None), judge, None))
            if callable(fn):
                import inspect as _insp
                try:
                    _insp.signature(fn).bind()
                except TypeError:
                    fn = None
                if fn is not None:
                    bool(fn())
        return "ok"
    except (ImportError, OSError) as exc:
        # Framework deps or scene assets absent: skip, never demote.
        return f"skip: framework env absent ({type(exc).__name__}: {exc})"
    except Exception as exc:
        return f"fail: {type(exc).__name__}: {exc}"
    finally:
        with suppress(Exception):
            close = getattr(env, "close", None)
            if callable(close):
                close()


def _verify_eval_dispatch_echo(recipe) -> str:
    """Verify a drafted eval-dispatch companion; only 'ok' renders the live method.

    The discovery anchors match shape only, so: tier 0 renders the companion
    for a throwaway ``RoboCommonsEchoTask`` and parses it; tier 1 executes it and
    checks the mapping now resolves the echo task to a ``config_base``
    subclass; tier 2 runs ``_tier2_echo_episode``, whose failure demotes and
    whose skip keeps the tier-1 verdict (logged to stderr). Returns 'ok',
    'recipe_error' or 'infra_error' (the import chain crashed; not cached).
    """
    import ast
    import importlib
    gate = recipe.get("gate_module")
    mp = recipe.get("mapping_name")
    cbm = recipe.get("config_base_module")
    cb = recipe.get("config_base")
    if not (gate and mp and cbm and cb):
        return "recipe_error"

    # Tier 0: render through the real render branch and parse; failure is a recipe error.
    try:
        holder = "class _V:\n" + "\n".join(
            _emit_field("emit_companions", recipe, "echo-verify"))
        _hns: dict = {}
        exec(compile(holder, "<echo-holder>", "exec"), _hns)  # noqa: S102
        companion = _hns["_V"]().emit_companions("RoboCommonsEchoTask")
        ast.parse(companion)
    except _RECIPE_ERRORS:
        return "recipe_error"

    # Tier 1: the companion swallows its own exceptions, so check the mapping
    # independently after executing it.
    _resolved: list = []      # the registered config class, for the Tier-2 boot

    def _registers() -> bool:
        mapping = getattr(importlib.import_module(gate), mp)
        base = getattr(importlib.import_module(cbm), cb)
        _cns: dict = {}
        try:
            exec(compile(companion, "<echo>", "exec"), _cns)  # noqa: S102
            got = mapping.get("RoboCommonsEchoTask")
            ok = isinstance(got, type) and issubclass(got, base)
            if ok:
                _resolved[:] = [got]
            return ok
        finally:
            # The probe must leave no trace in the framework's registry.
            with suppress(Exception):
                mapping.pop("RoboCommonsEchoTask", None)

    def _promote() -> str:
        # Tier 2: fail demotes; skip keeps the tier-1 verdict, logged.
        import sys
        t2 = _tier2_echo_episode(recipe, _resolved[0])
        if t2 == "ok":
            return "ok"
        why = t2.split(": ", 1)[-1]
        if t2.startswith("skip"):
            print(f"[robocommons.crawl] Tier-2 echo episode SKIPPED — {why} "
                  f"(promoting on the Tier-1 verdict)", file=sys.stderr)
            return "ok"
        print(f"[robocommons.crawl] Tier-2 echo episode FAILED — {why} "
              f"(demoting to the NotImplementedError stub)", file=sys.stderr)
        return "recipe_error"

    with suppress(Exception):  # first import may fail while provisioning; retry below
        if _registers():
            return _promote()
    try:
        # Imported clean — a non-resolving map is genuinely a wrong recipe.
        return _promote() if _registers() else "recipe_error"
    except _RECIPE_ERRORS:
        return "recipe_error"
    except Exception:
        return "infra_error"


def _pick_free_body(model):
    """Name of the first non-robot free body in a compiled model, or None.

    Robot bodies are the ancestors of actuated joints, so a passive
    articulated fixture is not skipped and a mobile-base robot is; the evidence
    names the pick so a human can re-point it."""
    import mujoco
    robot: set = set()
    for a in range(int(model.nu)):
        if model.actuator_trntype[a] != mujoco.mjtTrn.mjTRN_JOINT:
            continue
        j = int(model.actuator_trnid[a, 0])
        if not (0 <= j < int(model.njnt)):
            continue
        b = int(model.jnt_bodyid[j])
        while b > 0:
            robot.add(b)
            b = int(model.body_parentid[b])
    for j in range(int(model.njnt)):
        if model.jnt_type[j] != mujoco.mjtJoint.mjJNT_FREE:
            continue
        b = int(model.jnt_bodyid[j])
        if b in robot:
            continue
        nm = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_BODY, b)
        if nm:
            return nm
    return None


def discover_robot_base_body(model):
    """The robot's root body in a compiled model, as ``(body_id, name, n_actuated)``, or None.

    Counts joint actuators under each topmost non-world ancestor body and
    picks the root with the most. It needs at least 3, so a fixture with one
    or two actuated joints (a cabinet hinge, a lever) does not qualify. For a
    mobile robot the result is the body carrying the planar base
    (``scene_context.planar_base``). Used only when drafting; the drafted
    ``robot_base_body_id`` carries a comment asking a human to confirm it."""
    import mujoco
    roots: dict = {}
    for a in range(int(model.nu)):
        if model.actuator_trntype[a] != mujoco.mjtTrn.mjTRN_JOINT:
            continue
        j = int(model.actuator_trnid[a, 0])
        if not (0 <= j < int(model.njnt)):
            continue
        top = int(model.jnt_bodyid[j])
        while int(model.body_parentid[top]) > 0:
            top = int(model.body_parentid[top])
        if top > 0:
            roots[top] = roots.get(top, 0) + 1
    if not roots:
        return None
    top, n = max(roots.items(), key=lambda kv: kv[1])
    if n < 3:
        return None
    # A mobile robot's static root is not where the robot is.
    from robocommons.core.scene_context import planar_base
    top = planar_base(model, top)
    nm = mujoco.mj_id2name(
        model, mujoco.mjtObj.mjOBJ_BODY, top) or f"body{top}"
    return int(top), nm, int(n)


def discover_rig_camera(model, robot_base_body: Optional[dict] = None) -> Optional[str]:
    """Discover the best third-person/agent camera name on ``model``, or None.

    Excludes wrist/hand/eye_in_hand cameras. When a planar mobile base exists,
    prefers robot-associated ``agentview_center`` / ``agentview`` cameras;
    otherwise prefers ``agentview`` / ``external`` / ``exo`` / ``frontview``."""
    import mujoco
    ncam = int(getattr(model, "ncam", 0) or 0)
    if ncam <= 0:
        return None
    ego_tokens = ("eye_in_hand", "wrist", "hand", "gripper", "in_hand", "eef")
    robot_bodies: set[int] = set()
    has_mobile_base = False
    rb_name = str((robot_base_body or {}).get("name") or "")
    if rb_name:
        bid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, rb_name)
        if bid > 0:
            with suppress(Exception):
                from robocommons.core.robot_attach import _is_planar_mobile_base
                has_mobile_base = bool(_is_planar_mobile_base(model, int(bid)))
            if not has_mobile_base and "mobilebase" in rb_name.lower():
                has_mobile_base = True
            for b in range(1, int(model.nbody)):
                cur = b
                while cur > 0:
                    if cur == bid:
                        robot_bodies.add(b)
                        break
                    cur = int(model.body_parentid[cur])

    cams: list[tuple[str, str, bool]] = []
    for idx in range(ncam):
        nm = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_CAMERA, idx)
        if not nm:
            continue
        low = nm.lower()
        if any(tok in low for tok in ego_tokens):
            continue
        cam_bid = int(model.cam_bodyid[idx]) if hasattr(model, "cam_bodyid") else 0
        is_robot_cam = ("robot" in low) or (cam_bid in robot_bodies)
        cams.append((nm, low, is_robot_cam))
    if not cams:
        return None

    if has_mobile_base:
        for pred in (
            lambda low, r: r and "agentview_center" in low,
            lambda low, r: r and "agentview" in low and "left" not in low and "right" not in low,
            lambda low, _r: "agentview_center" in low,
            lambda low, r: r and "agentview" in low,
            lambda low, r: r and "frontview" in low,
        ):
            for nm, low, is_r in cams:
                if pred(low, is_r):
                    return nm

    exact_order = (
        "agentview",
        "agentview_center",
        "external",
        "exo",
        "exo_camera",
        "frontview",
        "third_person",
        "front_overhead",
        "overhead",
    )
    by_low = {low: nm for nm, low, _ in cams}
    for target in exact_order:
        if target in by_low:
            return by_low[target]

    for pred in (
        lambda low: "agentview_center" in low,
        lambda low: "agentview" in low and "left" not in low and "right" not in low,
        lambda low: "agentview" in low,
        lambda low: "external" in low,
        lambda low: "exo" in low,
        lambda low: "frontview" in low,
        lambda low: "third_person" in low or "overhead" in low,
    ):
        for nm, low, _ in cams:
            if pred(low):
                return nm
    return cams[0][0]


def _verify_native_clone_echo(recipe, env_cls, *, env_class_path=None,
                              ledger_root=None, detail=None) -> str:
    """Check that a free body in the framework's scene can be cloned.

    Boots a throwaway env from the ctor-shaped recipe, extracts its scene XML,
    clones one non-robot free body, recompiles and returns 'ok' if both exist.
    No recipe, missing deps or missing assets give 'infra_error' (not cached);
    fixture-only scenes record 'no_free_bodies' in the ledger so they are not
    re-booted; failure on a clonable scene gives 'recipe_error'. ``detail``
    (optional dict) receives ``body`` and ``clone``."""
    import hashlib
    import json
    if not (recipe and env_cls and recipe.get("body")
            and recipe.get("imports") is not None):
        return "infra_error"  # no scene to check; not recorded

    led = rec = shash = None
    if env_class_path:
        try:
            from robocommons.bank.paths import framework_state_root
            from robocommons.bank.research_ledger import ResearchLedger, MEASURED, UNMEASURED
            rhash = hashlib.sha256(json.dumps(
                {k: recipe[k] for k in ("imports", "body")},
                sort_keys=True).encode()).hexdigest()[:8]
            shash = f"clone_echo:{rhash}"
            led = ResearchLedger(
                root=ledger_root or framework_state_root("native_clone"))
            rec = led.get(env_class_path, shash)
        except Exception:
            led = rec = None
        if rec is not None and rec.status == MEASURED and rec.findings:
            if rec.findings[0].get("status") == "no_free_bodies":
                return "no_free_bodies"
            if isinstance(detail, dict):
                detail.update(rec.findings[0])
            return "ok"
        if rec is not None and rec.status == UNMEASURED:
            return "recipe_error"

    env = None
    status = "recipe_error"
    findings: list = []
    try:
        import mujoco

        from robocommons.core.scene_assembly import (clone_native_subtree,
                                                extract_scene_xml)
        env = _boot_from_recipe(recipe, env_cls)
        if env is None:
            return "infra_error"
        try:
            xml = extract_scene_xml(env)
        except Exception:
            unwrapped = getattr(env, "unwrapped", None)
            if unwrapped is not None and unwrapped is not env:
                xml = extract_scene_xml(unwrapped)
            else:
                raise
        body = _pick_free_body(mujoco.MjModel.from_xml_string(xml))
        if body is None:
            # Nothing clonable in a reachable scene — persist so we do not re-boot.
            status = "no_free_bodies"
            findings = [{"status": "no_free_bodies"}]
        else:
            clone = f"{body}_robocommons_echo2"
            out = clone_native_subtree(xml, body, [clone])
            m2 = mujoco.MjModel.from_xml_string(out)
            if all(mujoco.mj_name2id(m2, mujoco.mjtObj.mjOBJ_BODY, n) >= 0
                   for n in (body, clone)):
                status = "ok"
                findings = [{"body": body, "clone": clone}]
                if isinstance(detail, dict):
                    detail.update(findings[0])
    except (ImportError, OSError):
        return "infra_error"
    except Exception:
        status = "recipe_error"
    finally:
        if env is not None:
            with suppress(Exception):
                close = getattr(env, "close", None)
                if callable(close):
                    close()
    if led is not None:  # infra_error returned above, so it is never recorded
        with suppress(Exception):
            led.record_attempt(env_class_path, shash, findings)
    return status


def validate_and_cache_construction(env_class_path, example_roots,
                                    *, task_class_path=None, ledger_root=None):
    """Discover a boot recipe from the framework's examples, check it, and cache it.

    Tries a constructor call, then a registered config, then a gym-style
    ``make``. A constructor or ``make`` recipe is checked by booting and
    resetting an env, which also records its ``control_seam`` and
    ``robot_base_body``; a registry recipe is checked by resolving its config
    name. The result is cached in the research ledger, keyed by the env class
    path and a hash of its surface, constructor signature and recipe, so a
    second onboarding skips the boot. A known-bad recipe is not retried; an
    infrastructure error is not recorded, so the next call tries again. No
    model is called.

    Returns ``{"recipe", "validated", "source"}`` with ``source`` one of
    ``"cached"``, ``"discovered"`` or ``"none"``."""
    import hashlib
    import inspect
    env_cls = _import_obj(env_class_path)
    if env_cls is None:
        return {"recipe": None, "validated": False, "source": "none"}
    from robocommons.assets.fingerprint import surface_hash
    from robocommons.bank.paths import framework_state_root
    from robocommons.bank.research_ledger import ResearchLedger, MEASURED, UNMEASURED
    try:
        shash = surface_hash(env_cls)
    except Exception:
        shash = hashlib.sha256(env_class_path.encode()).hexdigest()[:16]
    # surface_hash ignores __init__, so key on the ctor signature too.
    with suppress(TypeError, ValueError):
        ctor = str(inspect.signature(env_cls.__init__))
        shash = f"{shash}:{hashlib.sha256(ctor.encode()).hexdigest()[:8]}"

    # Discovery is a cheap AST walk; key on the recipe content too, since it
    # comes from example files surface_hash never sees.
    if example_roots == "auto":     # derive roots from the package
        example_roots = _default_example_roots(env_class_path)
    recipe = discover_construction_recipe(env_class_path, example_roots,
                                          task_class_path=task_class_path)
    if recipe is None:
        # No constructor: try a config-registry boot (MolmoSpaces).
        recipe = discover_registry_recipe(example_roots)
    if recipe is None:
        # Then a gym-style entrypoint; its recipe is ctor-shaped.
        recipe = discover_make_recipe(example_roots)
    if recipe is None:
        return {"recipe": None, "validated": False, "source": "none"}
    import json
    rhash = hashlib.sha256(
        json.dumps(recipe, sort_keys=True).encode()).hexdigest()[:8]
    shash = f"{shash}:{rhash}"

    led = None
    rec = None
    try:
        led = ResearchLedger(root=ledger_root or framework_state_root("construction"))
        rec = led.get(env_class_path, shash)
    except Exception:
        led, rec = None, None

    # A validated recipe skips the exec (re-validate once if pre-rig_camera cache).
    if (rec is not None and rec.status == MEASURED and rec.findings
            and (recipe.get("mode") == "registry" or "rig_camera" in rec.findings[0])):
        return {"recipe": rec.findings[0], "validated": True, "source": "cached"}
    # A recipe already proven broken: stop.
    if rec is not None and rec.status == UNMEASURED:
        return {"recipe": None, "validated": False, "source": "none"}

    status = (_exec_validates_registry(recipe)
              if recipe.get("mode") == "registry"
              else _exec_validates(recipe, env_cls))
    findings = [recipe] if status == "ok" else []
    # ok caches the recipe; recipe_error records a failed attempt; infra_error
    # is not recorded, so it is retried next time.
    if led is not None and status != "infra_error":
        with suppress(Exception):
            led.record_attempt(env_class_path, shash, findings)
    return {"recipe": recipe if status == "ok" else None,
            "validated": status == "ok",
            "source": "discovered" if status == "ok" else "none"}


