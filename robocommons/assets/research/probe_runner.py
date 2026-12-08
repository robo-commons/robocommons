"""Automatic probe of an asset's novel API in a scratch MuJoCo scene.

Given a Prop class name, :func:`run_asset_probe` spawns the asset into a
scratch env built by the active framework and calls its novel public methods
in fixed scenarios, with no LLM and no per-asset special cases:

  rest          read every zero-argument novel method (the observers) as
                spawned
  orientations  up to 6 orientations (the asset's ``stable_orientations``,
                then axis-aligned rotations), each placed, settled and
                observed, showing how observer outputs vary with pose
  strategy      for an indexed orientation method and a verifier that takes
  recipe        a direction: set each index, settle, and record which labels
                the verifier reports readable from the live camera
  actuation     each mutator with one numeric parameter (``set_state``),
                swept over 0.0, 0.5 and 1.0 and observed at each
  free space    the interior cavity after the first such mutator is set
                to 1.0
  chaining      strings seen in observer output passed to each one-argument
                predicate, giving a truth table that reveals relations like
                ``is_face_readable(x)`` iff ``get_upward_label() == x``

Methods whose required parameters cannot be filled this way are returned in
``requires_agent_probe`` with their signatures, for the authoring agent to try
with the ``mujoco_exercise_method`` tool. Private methods are never probed.
:func:`cached_asset_probe` caches results on disk and
:func:`promote_agent_cells` adds the agent's findings to that cache.
"""
from __future__ import annotations

from contextlib import suppress
import inspect
from typing import Any, Dict, List, Optional

from robocommons.core.env import genv


def _strings_in(value: Any):
    """Yield every string nested in ``value`` (through dicts, lists and tuples)."""
    if isinstance(value, str):
        yield value
    elif isinstance(value, dict):
        for v in value.values():
            yield from _strings_in(v)
    elif isinstance(value, (list, tuple)):
        for v in value:
            yield from _strings_in(v)


_TRACE = genv("IDIOM_TRACE", "1") != "0"


def _trace(line: str) -> None:
    if _TRACE:
        import sys
        print(f"[idiom][probe] {line}", file=sys.stderr, flush=True)


# ── scratch env ─────────────────────────────────────────────────────────


def _build_scratch_env(prop_class: type):
    """A scratch env with a support fixture and one instance of the asset.

    Built by the active framework, so this module imports no simulator code.
    """
    from robocommons.core.framework import active_framework
    return active_framework().build_probe_env(prop_class)


# ── method classification (structural, via live inspect) ───────────────


def _required_params(fn) -> List[str]:
    try:
        sig = inspect.signature(fn)
    except (TypeError, ValueError):
        return ["<unintrospectable>"]
    out = []
    for name, p in sig.parameters.items():
        if name == "self":
            continue
        if p.default is inspect.Parameter.empty and p.kind in (
            p.POSITIONAL_OR_KEYWORD, p.POSITIONAL_ONLY, p.KEYWORD_ONLY,
        ):
            out.append(name)
    return out


def _param_is_numeric(fn, param_name: str) -> bool:
    """True when the param is annotated numeric, or named like one if unannotated.

    Numeric mutators are swept over {0, 0.5, 1}; others go to the agent."""
    try:
        sig = inspect.signature(fn)
        p = sig.parameters.get(param_name)
        if p is None:
            return False
        ann = str(p.annotation).lower()
        if p.annotation is not inspect.Parameter.empty:
            return "float" in ann or "int" in ann or "number" in ann
    except (TypeError, ValueError):
        return False
    # No annotation — fall back to naming convention.
    return any(
        tok in param_name.lower()
        for tok in ("value", "state", "amount", "fraction", "level")
    )


def _sweepable_numeric_param(fn) -> Optional[str]:
    """The first positional param's name if numeric, required or optional, else None.

    Articulated mutators often take an optional knob
    (``set_state(state: float = None)``) and would otherwise be treated as
    argless observers. Only the first param is checked because the sweep
    passes it positionally."""
    try:
        sig = inspect.signature(fn)
    except (TypeError, ValueError):
        return None
    for pname, p in sig.parameters.items():
        if pname == "self":
            continue
        if p.kind not in (p.POSITIONAL_OR_KEYWORD, p.POSITIONAL_ONLY):
            return None  # first param isn't positionally sweepable
        return pname if _param_is_numeric(fn, pname) else None
    return None


def _has_structured_param(fn) -> bool:
    """True when a param is annotated as a dict, mapping or sequence.

    The numeric sweep cannot build such values (e.g. a per-joint
    ``target_state`` needs joint names), so the method is also left to the
    agent's mujoco_exercise_method probe."""
    try:
        sig = inspect.signature(fn)
    except (TypeError, ValueError):
        return False
    for pname, p in sig.parameters.items():
        if pname == "self" or p.annotation is inspect.Parameter.empty:
            continue
        ann = str(p.annotation).lower()
        if any(t in ann for t in ("dict", "mapping", "list", "sequence", "tuple")):
            return True
    return False


def _safe_call(prop, name: str, *args) -> Dict[str, Any]:
    try:
        result = getattr(prop, name)(*args)
        return {"ok": True, "value": _render_value(result)}
    except Exception as exc:
        return {"ok": False, "error": f"{type(exc).__name__}: {exc}"}


def _safe_call_kw(prop, name: str, args: tuple, kwargs: dict) -> Dict[str, Any]:
    try:
        result = getattr(prop, name)(*args, **kwargs)
        return {"ok": True, "value": _render_value(result)}
    except Exception as exc:
        return {"ok": False, "error": f"{type(exc).__name__}: {exc}"}


_DIR_TOKENS = ("dir", "direction", "axis", "normal")


def _dir_param_of(prop, method: str) -> str:
    """The method's direction-like parameter name from its signature, or ''."""
    fn = getattr(prop, method, None)
    if fn is None or not callable(fn):
        return ""
    try:
        sig = inspect.signature(fn)
    except (TypeError, ValueError):
        return ""
    for pname in sig.parameters:
        if pname != "self" and any(t in pname.lower() for t in _DIR_TOKENS):
            return pname
    return ""


def _orientation_recipe_api(prop, novel: dict) -> List[tuple]:
    """Novel methods that compute an orientation, as ``(method, dir_param, True)``.

    Matches by signature: a direction param plus an index-like first
    required param (face, joint or slot index)."""
    out: List[tuple] = []
    for name in sorted(novel):
        fn = getattr(prop, name, None)
        if fn is None or not callable(fn):
            continue
        dir_param = _dir_param_of(prop, name)
        if not dir_param:
            continue
        req = _required_params(fn)
        if not req or req[0] == "<unintrospectable>":
            continue
        try:
            first = inspect.signature(fn).parameters[req[0]]
            ann = str(first.annotation).lower()
            has_idx = (
                "int" in ann
                or any(t in req[0].lower() for t in ("idx", "index"))
            )
        except Exception:
            has_idx = False
        if has_idx and req[0] != dir_param:
            out.append((name, dir_param, True))
    return out


def _render_value(v: Any, depth: int = 0) -> Any:
    import numpy as np
    if isinstance(v, (str, bool, int, float)) or v is None:
        return round(v, 4) if isinstance(v, float) else v
    if isinstance(v, np.ndarray):
        return [round(float(x), 4) for x in v.flatten()[:8]]
    if depth >= 3:
        return repr(v)[:80]
    if isinstance(v, dict):
        return {
            str(k): _render_value(x, depth + 1)
            for k, x in list(v.items())[:6]
        }
    if isinstance(v, (list, tuple)) or inspect.isgenerator(v):
        try:
            items = list(v)[:6]
        except Exception:
            return repr(v)[:80]
        return [_render_value(x, depth + 1) for x in items]
    return repr(v)[:120]



def _orientation_candidates(prop, report) -> List[tuple]:
    """Up to 6 distinct ``(label, quat_wxyz)`` orientations to sweep.

    The asset's ``stable_orientations`` come first, then fixed axis-aligned
    rotations.
    """
    import numpy as np

    out: List[tuple] = []
    seen = set()

    def _push(label: str, quat) -> None:
        q = tuple(round(float(x), 4) for x in quat)
        if q not in seen and len(out) < 6:
            seen.add(q)
            out.append((label, np.array(q)))

    with suppress(Exception):
        for i, entry in enumerate(
            list(getattr(prop, "stable_orientations", []) or [])[:6]
        ):
            quat = entry.get("quat") if isinstance(entry, dict) else entry
            if quat is None:
                continue
            quat = getattr(quat, "elements", quat)
            _push(f"stable_pose_{i}", quat)

    # Starting rotations, not claimed rest poses: settling finds the real rest
    # pose, so this works for any geometry. s = sin(45 deg).
    s = 0.7071068
    for label, quat in (
        ("attempted_rot_x_90", (s, s, 0, 0)),
        ("attempted_rot_x_neg90", (s, -s, 0, 0)),
        ("attempted_rot_x_180", (0, 1, 0, 0)),
        ("attempted_rot_y_90", (s, 0, s, 0)),
        ("attempted_rot_y_neg90", (s, 0, -s, 0)),
    ):
        _push(label, quat)
    return out


# ── interior free-space measurement (opened-cavity) ─────────────────────


def _measure_interior_free_space(prop) -> Optional[Dict[str, Any]]:
    """The asset's interior cavity in the asset's local frame, or None.

    Uses the same ``interior_cavity_of`` reader as ``place_inside``,
    ``scatter_in`` and ``is_inside``, so the probe agrees with those verbs.
    Adds ``apple_fits`` and ``min_half_extent``.
    """
    import numpy as np

    from robocommons.core.cavity import interior_cavity_of

    cav = interior_cavity_of(prop)
    if cav is None:
        return None
    half = np.asarray(cav["half_extents"], dtype=float)
    center_w = np.asarray(cav["center"], dtype=float)
    # Relative to the body origin, so the offset does not depend on placement.
    body_origin = np.asarray(prop.body.get_position(), dtype=float)
    center_local = center_w - body_origin

    # A small prop needs about 3 cm half-extent of clearance per axis.
    fits = bool(np.all(half > 0.03))
    return {
        "frame": "asset_local",
        "center": [round(float(x), 4) for x in center_local],
        "half_extents": [round(float(x), 4) for x in half],
        "n_interior_cells": cav.get("n_interior_cells"),
        "grid_resolution": cav.get("grid_resolution"),
        "apple_fits": fits,
        "min_half_extent": round(float(half.min()), 4),
    }


# ── the probe ───────────────────────────────────────────────────────────


def run_asset_probe(class_name: str, module: str = "") -> Dict[str, Any]:
    """Empirically exercise ``class_name``'s novel API. Deterministic."""
    from robocommons.assets.asset_introspector import introspect_asset
    from robocommons.assets.resolve import resolve_prop_class
    from robocommons.assets.fingerprint import surface_hash

    cls, resolved_module = resolve_prop_class(class_name, module)
    if cls is None:
        return {"ok": False, "class_name": class_name,
                "error": "class not resolvable"}
    report = introspect_asset(cls)
    novel = {
        m.name: m for m in report.novel_methods
        if not m.name.startswith("_")  # private API is never composed
    }
    if not novel:
        return {"ok": True, "class_name": class_name,
                "novel_methods": [], "scenarios": [],
                "note": "no novel API — standard Prop surface suffices"}

    _trace(f"start class={class_name} novel={sorted(novel)}")
    try:
        env = _build_scratch_env(cls)
    except Exception as exc:
        kwargs_facts = [k.to_dict() for k in report.kwargs]
        _trace(f"instantiate FAILED class={class_name}: {exc}")
        return {
            "ok": False, "class_name": class_name,
            "error": f"scratch instantiation failed: "
                     f"{type(exc).__name__}: {exc}",
            "constructor_kwargs": kwargs_facts,
            "requires_agent_probe": [
                {"name": n, "signature": s.signature}
                for n, s in sorted(novel.items())
            ],
        }

    prop = env.probe_asset
    observers: List[str] = []
    unary_preds: List[str] = []
    mutators_1num: List[str] = []
    requires_agent: List[Dict[str, str]] = []
    for name, spec in novel.items():
        fn = getattr(prop, name, None)
        if fn is None or not callable(fn):
            continue
        req = _required_params(fn)
        # Checked first so set_state(state: float = None) is swept, not
        # treated as an argless observer.
        if spec.category == "mutator" and _sweepable_numeric_param(fn) is not None:
            mutators_1num.append(name)
            # A structured form (e.g. target_state: Dict[str, float]) also
            # goes to the agent.
            if _has_structured_param(fn):
                requires_agent.append(
                    {"name": name, "signature": spec.signature}
                )
        elif not req:
            observers.append(name)
        elif len(req) == 1 and spec.category in ("predicate", "observer"):
            unary_preds.append(name)
        elif len(req) == 1 and spec.category == "mutator" and (
            _param_is_numeric(fn, req[0])
        ):
            mutators_1num.append(name)
        else:
            requires_agent.append(
                {"name": name, "signature": spec.signature}
            )

    scenarios: List[Dict[str, Any]] = []
    # Strings from scalar observer values (a str or small [str, number] pair)
    # go first, so leaves of large dumps do not crowd the truth-table cap.
    priority_strings: List[str] = []
    string_outputs: List[str] = []

    def _observe(label: str) -> None:
        obs = {n: _safe_call(prop, n) for n in sorted(observers)}
        for r in obs.values():
            if not r.get("ok"):
                continue
            v = r.get("value")
            scalar_ish = isinstance(v, str) or (
                isinstance(v, list) and len(v) <= 3
                and any(isinstance(x, str) for x in v)
            )
            (priority_strings if scalar_ish else string_outputs).extend(
                _strings_in(v)
            )
        scenarios.append({"scenario": label, "observations": obs})

    # 1 — rest
    _observe("rest_on_surface")

    # 2 — orientation sweep. place_on() resets the quaternion, so place first,
    # then rotate with set_pose, then settle. Props without placement
    # primitives skip this; the rest scenario covered them.
    import numpy as np
    orientation_candidates = (
        _orientation_candidates(prop, report)
        if hasattr(prop, "place_on") and hasattr(prop, "settle_until_static")
        else []
    )
    for label, quat in orientation_candidates:
        try:
            prop.place_on(env.table, settle=False)
            pos = np.asarray(prop.body.get_position(), dtype=float)
            # Lift by footprint_radius (at least any rotated half-height) so
            # no orientation starts inside the surface.
            pos[2] += float(getattr(prop, "footprint_radius", 0.0) or 0.0)
            prop.set_pose(position=pos, quat=quat)
            prop.settle_until_static()
            _observe(label)
        except Exception as exc:
            scenarios.append({
                "scenario": label,
                "error": f"{type(exc).__name__}: {exc}",
            })

    # 2.5 — strategy recipe: run orient -> settle -> verify against the live
    # camera, so codegen gets a proven sequence with the real direction value.
    # Applies to any asset with an indexed orientation method and a
    # direction-taking verifier.
    camera_view = None
    readable_dir = None
    try:
        # A framework without camera geometry raises here and skips the recipe.
        from robocommons.core.framework import active_framework
        _cg = active_framework().camera_geometry()
        derive_camera_view = _cg.derive_camera_view
        readable_face_dir = _cg.readable_face_dir
        camera_view = derive_camera_view(env)
        # The readable face direction from the live camera; for a camera
        # above the surface this is +Z, since neighbours hide side faces.
        _sz = getattr(prop, "surface_z", None)
        try:
            _sz = float(_sz) if _sz is not None else None
        except (TypeError, ValueError):
            _sz = None
        readable_dir = readable_face_dir(env, grounded=True, surface_z=_sz)
    except Exception:
        camera_view = None
    recipe_results: List[Dict[str, Any]] = []
    if camera_view and readable_dir and hasattr(prop, "settle_until_static"):
        face_dir = list(readable_dir.get("dir") or [])
        for method, dir_param, has_idx in _orientation_recipe_api(
            prop, novel,
        ):
            if not (face_dir and has_idx):
                continue
            verifier_pairs = [
                (v, p) for v, p in (
                    (v, _dir_param_of(prop, v)) for v in sorted(unary_preds)
                ) if p
            ]
            # One index per distinct observed label (the face/position
            # count), capped at 12; 6 when nothing was observed.
            n_idx = min(
                12, len(dict.fromkeys(priority_strings)) or 6,
            )
            for face_idx in range(n_idx):
                cell: Dict[str, Any] = {
                    "face_idx": face_idx, "method": method,
                    "dir_param": dir_param, "face_dir": face_dir,
                }
                try:
                    quat = getattr(prop, method)(
                        face_idx, **{dir_param: face_dir},
                    )
                    quat = getattr(quat, "elements", quat)
                    pos = np.asarray(
                        prop.body.get_position(), dtype=float,
                    )
                    prop.set_pose(position=pos, quat=quat)
                    prop.settle_until_static()
                    obs = {
                        n: _safe_call(prop, n) for n in sorted(observers)
                    }
                    labels = [
                        s for r in obs.values() if r.get("ok")
                        for s in _strings_in(r.get("value"))
                    ]
                    cell["observed"] = list(dict.fromkeys(labels))[:6]
                    # The label the verifier accepts gives the
                    # face_idx -> label mapping without assuming an order.
                    cell["readable"] = {}
                    for v, p in verifier_pairs:
                        for lab in cell["observed"]:
                            res = _safe_call_kw(
                                prop, v, (lab,), {p: face_dir},
                            )
                            if res.get("ok") and res.get("value") is True:
                                cell["readable"][lab] = v
                except Exception as exc:
                    cell["error"] = f"{type(exc).__name__}: {exc}"
                recipe_results.append(cell)
            break  # one orientation method's full sweep is the recipe
    if recipe_results:
        proven = [c for c in recipe_results if c.get("readable")]
        scenarios.append({
            "scenario": "strategy_recipe",
            "camera_view": camera_view,
            "readable_rationale": (readable_dir or {}).get("rationale", ""),
            "cells": recipe_results,
            "proven_faces": [
                {"face_idx": c["face_idx"],
                 "readable": dict(c.get("readable", {}))}
                for c in proven
            ],
        })

    # 3 — actuation sweep (articulated / stateful assets)
    for name in sorted(mutators_1num):
        for setting in (0.0, 0.5, 1.0):
            r = _safe_call(prop, name, setting)
            if not r.get("ok"):
                scenarios.append({
                    "scenario": f"{name}({setting})", "error": r["error"],
                })
                continue
            with suppress(Exception):
                prop.settle_until_static()
            _observe(f"{name}({setting})")

    # 3.5 — interior free space of articulated assets: open fully (1.0),
    # settle, then measure where a small prop fits inside.
    if mutators_1num:
        open_mut = sorted(mutators_1num)[0]
        try:
            _safe_call(prop, open_mut, 1.0)
            with suppress(Exception):
                prop.settle_until_static()
            for _ in range(5):
                try:
                    if getattr(env, "_mojo", None) is not None:
                        env._mojo.physics.forward()
                    else:
                        import mujoco
                        from robocommons.core.framework import active_framework
                        from robocommons.core.measured_prop import _raw_data, _raw_model
                        fw = active_framework()
                        mujoco.mj_forward(_raw_model(fw, env), _raw_data(fw, env))
                except Exception:
                    break
            fs = _measure_interior_free_space(prop)
        except Exception as exc:
            fs = None
            scenarios.append({
                "scenario": "interior_free_space",
                "error": f"{type(exc).__name__}: {exc}",
            })
        if fs is not None:
            import sys as _sys
            print(
                f"[auto_research][free_space] asset={class_name} "
                f"center={fs['center']} half_extents={fs['half_extents']} "
                f"found={fs['apple_fits']}",
                file=_sys.stderr, flush=True,
            )
            scenarios.append({
                "scenario": "interior_free_space", "free_space": fs,
            })
        elif not any(
            s.get("scenario") == "interior_free_space" for s in scenarios
        ):
            import sys as _sys
            print(
                f"[auto_research][free_space] asset={class_name} "
                f"center=None half_extents=None found=False",
                file=_sys.stderr, flush=True,
            )
            scenarios.append({
                "scenario": "interior_free_space",
                "free_space": None,
                "note": "no enclosed interior cavity detected",
            })

    # 4 — chaining: observed strings → unary predicates (truth table)
    distinct_strings = list(
        dict.fromkeys(priority_strings + string_outputs)
    )[:6]
    for pred in sorted(unary_preds):
        table = {s: _safe_call(prop, pred, s) for s in distinct_strings}
        if table:
            scenarios.append({
                "scenario": f"{pred}(<observed values>)",
                "truth_table": table,
            })
        else:
            requires_agent.append({
                "name": pred, "signature": novel[pred].signature,
            })

    with suppress(Exception):
        env.close()

    result = {
        "ok": True,
        "class_name": class_name,
        "resolved_module": resolved_module,
        "camera_view": camera_view,
        "surface_hash": surface_hash(cls),
        # Registered capabilities only; BehavioralModel does not read this key.
        "capabilities": sorted(list(report.capabilities_registered)),
        "behavior_signature": list(report.behavior_signature),
        "novel_methods": sorted(novel),
        "scenarios": scenarios,
        "requires_agent_probe": requires_agent,
    }
    _trace(
        f"done class={class_name} scenarios={len(scenarios)} "
        f"agent_followup={len(requires_agent)}"
    )
    return result


# ── cache (probe cost paid once per asset per API-surface version) ──────


def _probe_cache_root():
    from pathlib import Path
    override = genv("PROBE_CACHE", "")
    if override:
        return Path(override)
    from robocommons.bank.paths import framework_state_root
    return framework_state_root("probe_cache")


def _probe_provenance_tag() -> str:
    """8-hex hash of the framework's probe provenance (robot and camera rig), or ''.

    Part of the cache key, so a rig change invalidates cached probes."""
    try:
        from robocommons.core.framework import active_framework
        prov = active_framework().probe_provenance()
    except Exception:
        prov = None
    if not prov:
        return ""
    import hashlib
    import json
    blob = json.dumps(prov, sort_keys=True, default=str)
    return hashlib.sha256(blob.encode()).hexdigest()[:8]


def cached_asset_probe(class_name: str, module: str = "") -> Dict[str, Any]:
    """``run_asset_probe`` behind a JSON cache on disk.

    The file name includes the class's ``surface_hash`` and the probe
    provenance tag, so a change to the class API or the probe rig re-probes.
    Failed probes are not cached, so the next call retries. A cached result
    carries ``cache_hit=True``.
    """
    import json

    from robocommons.assets.resolve import resolve_prop_class
    from robocommons.assets.fingerprint import surface_hash as _hash

    cls, _ = resolve_prop_class(class_name, module)
    if cls is None:
        return {"ok": False, "class_name": class_name,
                "error": "class not resolvable"}
    try:
        key = _hash(cls)
    except Exception as exc:
        return {"ok": False, "class_name": class_name,
                "error": f"surface_hash failed: {exc}"}
    # Key = API surface hash + probe rig provenance + schema version. Bump _v4
    # when the result shape or how values are measured changes.
    _prov = _probe_provenance_tag()
    cache = _probe_cache_root() / f"{class_name}_{key}{('_' + _prov) if _prov else ''}_v4.json"
    if cache.is_file():
        with suppress(Exception):  # corrupt cache → re-probe
            result = json.loads(cache.read_text())
            _trace(f"cache HIT class={class_name} hash={key}")
            result["cache_hit"] = True
            return result
    result = run_asset_probe(class_name, module)
    if result.get("ok"):
        with suppress(Exception):  # cache write is best-effort, never blocks
            cache.parent.mkdir(parents=True, exist_ok=True)
            cache.write_text(json.dumps(result, default=str))
    return result


def promote_agent_cells(cls: type, method: str, cells: Any) -> bool:
    """Add cells the agent measured with ``mujoco_exercise_method`` to the probe cache.

    Writes into the file :func:`cached_asset_probe` reads, so later sessions
    see the findings instead of researching the method again. Cells attach as
    ``agent_findings`` on the matching ``requires_agent_probe`` entry, else
    under ``result["agent_probe"][method]``, deduplicated by ``(args, kwargs)``
    and capped at 12 per method. Returns False when no cached probe exists, no
    cell is a dict, or anything fails; never raises."""
    import json

    from robocommons.assets.fingerprint import surface_hash

    try:
        key = surface_hash(cls)
        _prov = _probe_provenance_tag()
        class_name = getattr(cls, "__name__", "")
        cache = (_probe_cache_root()
                 / f"{class_name}_{key}{('_' + _prov) if _prov else ''}_v4.json")
        if not cache.is_file():
            return False
        result = json.loads(cache.read_text())
        keep = [c for c in (cells or []) if isinstance(c, dict)]
        if not keep:
            return False

        def _merge(entry_findings: list) -> list:
            seen = {repr((c.get("args"), c.get("kwargs")))
                    for c in entry_findings}
            for c in keep:
                sig = repr((c.get("args"), c.get("kwargs")))
                if sig not in seen and len(entry_findings) < 12:
                    entry_findings.append(c)
                    seen.add(sig)
            return entry_findings

        matched = False
        for entry in (result.get("requires_agent_probe") or []):
            if isinstance(entry, dict) and entry.get("name") == method:
                entry["agent_findings"] = _merge(
                    list(entry.get("agent_findings") or []))
                matched = True
        if not matched:
            bucket = result.setdefault("agent_probe", {})
            bucket[method] = _merge(list(bucket.get(method) or []))
        cache.write_text(json.dumps(result, default=str))
        _trace(f"agent cells promoted class={class_name} method={method} "
               f"n={len(keep)}")
        return True
    except Exception:
        return False


__all__ = [
    "run_asset_probe",
    "cached_asset_probe",
    "promote_agent_cells",
]
