"""Render a domain manifest's assets as an ``<asset_facts>`` block for the authoring prompt.

:func:`render_asset_facts` builds the block. The headless author
(``robocommons.authoring.claude.agent._required_asset_lines``) keeps only its
lines that contain ``REQUIRED``.
"""
from __future__ import annotations

from contextlib import suppress
from typing import Dict, List

from robocommons.domains.manifest import DomainManifest
from robocommons.domains.hydration.adapter import discover_asset_profile


def _format_method_signature(name: str, fn) -> str:
    """Render ``name(arg_names) -> ReturnType  # first doc line`` for a prompt.

    Drops defaults and annotations to save prompt budget; falls back to
    ``name(...)`` when the signature cannot be read.
    """
    import inspect
    sig_str = "(...)"
    ret_str = ""
    with suppress(TypeError, ValueError):
        sig = inspect.signature(fn)
        # Parameter names only, without ``self``.
        param_names = []
        for pname, p in sig.parameters.items():
            if pname == "self":
                continue
            if p.kind == inspect.Parameter.VAR_POSITIONAL:
                param_names.append(f"*{pname}")
            elif p.kind == inspect.Parameter.VAR_KEYWORD:
                param_names.append(f"**{pname}")
            else:
                param_names.append(pname)
        sig_str = f"({', '.join(param_names)})"
        if sig.return_annotation is not inspect.Signature.empty:
            ra = sig.return_annotation
            ra_str = (
                getattr(ra, "__qualname__", None)
                or getattr(ra, "__name__", None)
                or str(ra)
            )
            if isinstance(ra_str, str) and "." in ra_str:
                ra_str = ra_str.rsplit(".", 1)[-1]
            ret_str = f" -> {ra_str}"
    doc_str = ""
    with suppress(Exception):
        doc = inspect.getdoc(fn) or ""
        first = doc.strip().splitlines()[0] if doc.strip() else ""
        if first:
            doc_str = f"  # {first[:80]}"
    return f"{name}{sig_str}{ret_str}{doc_str}"


def _walk_class_surface(import_path: str, class_name: str) -> Dict[str, List[str]]:
    """Reflect an asset class: public properties, method signatures and MRO.

    Returns ``{'properties', 'methods', 'mro'}`` plus ``has_place_on`` when the
    class resolves. Walks the MRO up to ABC/object so inherited members count.
    """
    out = {"properties": [], "methods": [], "mro": []}
    if not import_path or not class_name:
        return out
    with suppress(Exception):
        import importlib
        mod = importlib.import_module(import_path)
        cls = getattr(mod, class_name, None)
        if cls is None:
            return out
        # Record MRO chain for the reflection display (consumed below).
        out["mro"] = [base.__name__ for base in cls.__mro__]
        # Advertise place_on by method presence, not class membership.
        out["has_place_on"] = callable(getattr(cls, "place_on", None))
        props_seen: set = set()
        methods_seen: set = set()
        for base in cls.__mro__:
            if base.__name__ in ("object", "ABC"):
                continue
            for k, v in vars(base).items():
                if k.startswith("_"):
                    continue
                if isinstance(v, property) and k not in props_seen:
                    props_seen.add(k)
                    out["properties"].append(k)
                elif callable(v) and k not in methods_seen and k not in props_seen:
                    methods_seen.add(k)
                    out["methods"].append(_format_method_signature(k, v))
    return out


def _active_framework_name() -> str:
    """Return the active framework's name, or empty string when unavailable."""
    with suppress(Exception):
        from robocommons.core.framework import active_framework
        return str(getattr(active_framework(), "name", "") or "")
    return ""


def _is_module_importable(import_path: str) -> bool:
    """True when ``import_path`` can be located via ``importlib.util.find_spec``."""
    if not import_path:
        return False
    try:
        import importlib.util
        return importlib.util.find_spec(import_path) is not None
    except (ImportError, ValueError, AttributeError):
        return False


def _render_donor_mjcf_asset(spec, profile) -> List[str]:
    """Render an MJCF donor asset cleanly without foreign Python class imports.

    Preserves MJCF-measured dimensions, cavities/affordances, joints, and sites
    while omitting ``REQUIRED import`` and Python class introspection.
    """
    from pathlib import Path

    out: List[str] = []
    line = f"- {spec.cls} (role={spec.role}; donor_mjcf={spec.xml_path}; no Python class"
    if spec.rest_quat is not None:
        line += f"; measured_rest_quat_wxyz={spec.rest_quat}"
    if spec.count > 1:
        line += f"; count={spec.count}"
    if spec.variants:
        line += f"; variants={spec.variants}"

    xml_bodies: List[str] = []
    xml_sites: List[str] = []
    joints = []
    aabb_he = None
    with suppress(Exception):
        from robocommons.assets.asset_introspector import _introspect_xml
        from robocommons.core.scene_assembly import _resolve_donor_path
        xml_file = Path(_resolve_donor_path(spec.xml_path))
        if xml_file.is_file():
            (xml_bodies, _geoms, xml_sites, joints, _geom_specs, aabb_he) = _introspect_xml(xml_file)

    aff = None
    with suppress(Exception):
        from robocommons.assets.research.measured_affordances import cached_affordances
        rec = cached_affordances(spec.cls)
        if isinstance(rec, dict) and rec.get("measured"):
            aff = rec

    dims_obj = getattr(profile, "dimensions", None) if profile is not None else None
    prof_sites = list(getattr(profile, "affordance_sites", None) or []) if profile is not None else []

    has_static_or_cached = bool(aabb_he or joints or xml_sites or xml_bodies or aff or dims_obj or prof_sites)
    if not has_static_or_cached:
        line += (
            " — dimensions/affordances come from the live measured "
            "handle at runtime: measure, don't assume)"
        )
        out.append(line)
        return out

    line += ")"
    out.append(line)

    if joints:
        joint_strs = []
        for j in joints[:4]:
            range_str = ""
            if j.range and j.range != (0.0, 0.0):
                range_str = f" range={j.range}"
            joint_strs.append(f"{j.name}({j.type}{range_str})")
        out.append(f"    joints: {' | '.join(joint_strs)}")

    if aabb_he:
        hx, hy, hz = aabb_he
        out.append(
            f"    aabb_half_extents: ({hx:.4f}, {hy:.4f}, {hz:.4f}) "
            f"# meters — derived from donor MJCF geoms"
        )
    elif dims_obj is not None:
        he = (
            dims_obj.get("half_extents") if isinstance(dims_obj, dict)
            else getattr(dims_obj, "half_extents", None)
        )
        if he and len(he) == 3:
            out.append(
                f"    aabb_half_extents: ({float(he[0]):.4f}, {float(he[1]):.4f}, {float(he[2]):.4f}) "
                f"# meters — measured donor dimensions"
            )

    if aff is not None:
        parts = []
        if aff.get("aabb_half_extents_xy"):
            parts.append(f"aabb_half_extents_xy={aff['aabb_half_extents_xy']}")
        if aff.get("placement_kind"):
            parts.append(f"placement_kind={aff['placement_kind']}")
        if aff.get("rim_height") is not None:
            parts.append(f"cavity_rim_height_m={round(float(aff['rim_height']), 4)}")
        if parts:
            out.append(f"    measured_affordances: {'; '.join(parts)}")

    merged_sites = list(dict.fromkeys([*xml_sites, *prof_sites]))
    if merged_sites:
        out.append(f"    xml_sites: {', '.join(merged_sites[:6])}")

    if xml_bodies and len(xml_bodies) >= 2:
        out.append(f"    xml_bodies: {', '.join(xml_bodies[:6])}")

    return out


def render_asset_facts(manifest: DomainManifest) -> str:
    """Render the ``<asset_facts>`` block for every asset in ``manifest``.

    A registered asset gets its capabilities, affordance sites, exact import
    line, construction call if factory-built, authoring-idiom methods,
    properties and method signatures (:func:`_walk_class_surface`),
    dimension keys, and :func:`_render_asset_introspection` facts. An MJCF
    donor asset (``spec.xml_path`` set when ``active_framework().name != "roboeval"``
    or its ``import_path`` is not importable) renders MJCF-measured dimensions,
    cavities, joints, and sites without foreign Python class imports. An asset
    with no registry entry gets its manifest facts and a note to measure it
    at runtime.

    Properties and dimension keys are listed apart so the model does not
    confuse an instance attribute (``cube.half_extent``) with a registry
    dimension key (``cube.dimensions['half_extents']``). Methods go one per
    line because some signatures contain commas.

    Also writes a coverage line to stderr and emits a tier-2
    ``HydrationEvent``.
    """
    import sys as _sys

    lines: List[str] = ["<asset_facts>"]
    total_methods_with_sigs = 0
    total_introspector_fires = 0
    assets_resolved = 0
    fw_name = _active_framework_name()
    for spec in manifest.assets:
        profile = discover_asset_profile(spec.cls)
        import_path = (getattr(profile, "import_path", "") or "") if profile is not None else ""
        if spec.xml_path and (
            profile is None
            or fw_name != "roboeval"
            or not _is_module_importable(import_path)
        ):
            lines.extend(_render_donor_mjcf_asset(spec, profile))
            continue
        if profile is None:
            # Scene-native asset with no Python class: emit manifest facts;
            # the author measures the live handle at runtime.
            line = f"- {spec.cls} (role={spec.role}; scene_native; no Python class"
            if spec.rest_quat is not None:
                line += f"; measured_rest_quat_wxyz={spec.rest_quat}"
            if spec.count > 1:
                line += f"; count={spec.count}"
            if spec.variants:
                line += f"; variants={spec.variants}"
            with suppress(Exception):
                from robocommons.core.framework import active_framework
                line += (
                    "; clone_capable — extra instances via native-body "
                    "cloning"
                    if callable(getattr(active_framework(),
                                        "clone_native_subtree", None))
                    else "; single-instance — scene owns one body"
                )
            line += (
                " — dimensions/affordances come from the live measured "
                "handle at runtime: measure, don't assume)"
            )
            lines.append(line)
            continue
        assets_resolved += 1
        caps = getattr(profile, "capabilities", None) or []
        try:
            caps_str = ",".join(str(c) for c in caps) if caps else "none"
        except Exception:
            caps_str = "unknown"
        sites = getattr(profile, "affordance_sites", None) or []
        try:
            sites_str = ",".join(sites) if sites else "none"
        except Exception:
            sites_str = "unknown"
        phys = getattr(profile, "physics", None) or {}
        footprint = (
            phys.get("footprint_radius") if isinstance(phys, dict)
            else getattr(profile, "footprint_radius", None)
        )

        # Runtime API: properties and formatted method signatures.
        import_path = getattr(profile, "import_path", "") or ""
        surface = _walk_class_surface(import_path, spec.cls)
        method_lines = surface["methods"][:14]  # 14 cap balances coverage vs prompt budget
        total_methods_with_sigs += len(method_lines)
        props_str = ", ".join(surface["properties"][:12]) if surface["properties"] else "none"
        placement_hint = (
            "placement_primitives_available (place_on / place_beside; seats on the "
            "MEASURED surface top — do NOT hand-compute Z from footprint_radius_z)"
            if surface.get("has_place_on")
            else "no_placement_primitives — use set_position(xyz_3d) or set_pose(position=xyz_3d) ONLY"
        )

        # Dimensions dict keys (so the LLM knows what to look up via
        # `dimensions[...]` vs which keys are exposed as instance attrs)
        dims_obj = getattr(profile, "dimensions", None)
        dim_keys: List[str] = []
        if dims_obj is not None:
            if hasattr(dims_obj, "model_dump"):
                dim_keys = list(dims_obj.model_dump().keys())
            elif hasattr(dims_obj, "__dict__"):
                dim_keys = [k for k in dims_obj.__dict__.keys() if not k.startswith("_")]
            elif isinstance(dims_obj, dict):
                dim_keys = list(dims_obj.keys())
        dim_str = ", ".join(dim_keys[:10]) if dim_keys else "none"

        line = (
            f"- {spec.cls} (role={spec.role}; capabilities=[{caps_str}]; "
            f"affordance_sites=[{sites_str}]"
        )
        if footprint is not None:
            line += f"; footprint_radius={footprint}"
        if spec.variants:
            line += f"; variants={spec.variants}"
        line += ")"
        lines.append(line)
        # Name the exact module first: otherwise the model guesses a sibling
        # module and imports a stock class without the asset's kinematics.
        if import_path:
            lines.append(
                f"    REQUIRED import (exact module — no other): "
                f"from {import_path} import {spec.cls}"
            )
        # Factory-built assets (e.g. a letter cube that generates its XML) must
        # use their own construction call; the recipe is derived from the class.
        _recipe: dict = {}
        try:
            import importlib as _il
            _mod = _il.import_module(import_path) if import_path else None
            _cls = getattr(_mod, spec.cls, None) if _mod else None
            if _cls is not None:
                from robocommons.assets.construction_recipe import extract_construction_recipe
                _recipe = extract_construction_recipe(_cls).to_dict()
        except Exception:
            _recipe = {}
        if _recipe.get("is_factory_constructed") and _recipe.get("construction_call"):
            _drivers = _recipe.get("driver_kwargs") or []
            _driver = _drivers[0] if _drivers else "content"
            _outs = _recipe.get("output_kwargs") or []
            lines.append(
                f"    REQUIRED construction (factory-built — do NOT hand-roll the "
                f"factory): {_recipe['construction_call']} per instance; loop "
                f"supplying each {_driver}."
            )
            # __init__ lists only post-bind kwargs, so tell reviewers the driver
            # kwargs are valid even though __init__ omits them.
            if len(_drivers) > 1 or _outs:
                _alias = (
                    f"drivers ({', '.join(_drivers)}) are ALL valid aliases; "
                    if len(_drivers) > 1 else ""
                )
                _post = (
                    f"__init__ lists only post-bind kwargs "
                    f"({', '.join(_outs)}), so a driver absent from __init__ is "
                    f"still VALID (the _parse_kwargs factory binds it) — do NOT "
                    f"flag it as an invalid construction API."
                    if _outs else ""
                )
                lines.append(f"    NOTE: {_alias}{_post}".rstrip())
        # Authoring idioms: methods whose measured marker has
        # kind="authoring_idiom". Identity-dependent intent (spell, label,
        # orient) must use them, not hand-rolled quaternions or proxies.
        _idioms: list = []
        try:
            import importlib as _ili
            _modi = _ili.import_module(import_path) if import_path else None
            _clsi = getattr(_modi, spec.cls, None) if _modi else None
            if _clsi is not None:
                _seen_i: set = set()
                for _k in getattr(_clsi, "__mro__", [_clsi]):
                    for _mn, _fn in vars(_k).items():
                        if _mn in _seen_i:
                            continue
                        # The framework-neutral marker, else RoboEval's name for it.
                        _mk = (getattr(_fn, "_robocommons_measured", None)
                               or getattr(_fn, "_roboeval_measured", None))
                        if isinstance(_mk, dict) \
                                and _mk.get("kind") == "authoring_idiom" \
                                and _mk.get("advertise", True):
                            _seen_i.add(_mn)
                            _idioms.append(
                                (_mn, str(_mk.get("note") or _mk.get("role") or ""))
                            )
        except Exception:
            _idioms = []
        if _idioms:
            lines.append(
                "    IDENTITY/ORIENTATION-AWARE asset: exposes dedicated idiom "
                "methods for setting & verifying its own identity/orientation — "
                "REQUIRED whenever the intent depends on that identity (spell / "
                "label / orient). Use these methods (do NOT hand-roll a "
                "quaternion or a color/position proxy), and prefer this asset "
                "over one lacking them for identity-dependent intent:"
            )
            for _mn, _note in _idioms:
                lines.append(
                    f"      - {_mn}(...)" + (f" — {_note}" if _note else "")
                )
        if surface.get("mro"):
            lines.append(f"    placement: {placement_hint}")
        if surface["properties"]:
            lines.append(f"    instance_properties: {props_str}")
        if method_lines:
            lines.append("    instance_methods:")
            for m in method_lines:
                lines.append(f"      - {m}")
        if dim_keys:
            # `dimensions` is registry metadata, not a runtime attribute.
            lines.append(
                f"    calibration_metadata_keys: {dim_str} "
                f"(REGISTRY METADATA — NOT a runtime attribute. Access the "
                f"instance properties listed above instead.)"
            )

        # Introspected facts: measured behaviour, joints, XML sites and bodies.
        introspection_lines = _render_asset_introspection(
            spec.cls, import_path
        )
        if introspection_lines:
            lines.extend(introspection_lines)
            total_introspector_fires += 1
    if assets_resolved < len(manifest.assets):
        # Unresolved assets become measured handles at runtime: list the
        # placement verb signatures, marked REQUIRED so the author-side
        # filter keeps them.
        with suppress(Exception):
            import inspect as _insp
            _sig_lines: List[str] = []
            for _vb in ("place_on", "place_inside", "stack_on",
                        "place_beside", "set_pose"):
                _fn = None
                try:
                    from robocommons.core import placement_ops as _pops
                    _fn = getattr(_pops, _vb, None)
                except Exception:
                    _fn = None
                if _fn is None:
                    from robocommons.core.measured_prop import MeasuredProp as _MP
                    _fn = getattr(_MP, _vb, None)
                if _fn is None:
                    continue
                _ps = list(_insp.signature(_fn).parameters.values())[1:]
                _sig_lines.append(
                    f"- REQUIRED verb signature (binding): "
                    f"prop.{_vb}({', '.join(str(p) for p in _ps)})")
            if _sig_lines:
                lines.append(
                    "- REQUIRED: the signatures below apply when using shared "
                    "MeasuredProp wrappers for scene-native assets. Native "
                    "framework sampling/control APIs and task-local MuJoCo "
                    "helpers are also supported: inspect their receiver, caller, "
                    "frames and seeded-state contract before use. An unresolved "
                    "Python class is not an absent native capability.")
                lines.extend(_sig_lines)
        # Registry coverage describes prop construction, not the availability
        # of native tasks, samplers or metadata. Do not infer a forbidden lane.
        if assets_resolved == 0 and any(s.xml_path for s in manifest.assets):
            lines.append(
                "- REQUIRED: no Python prop classes resolved in this registry. "
                "MJCF composition via build_preset_env_kwargs is available; "
                "this does not rule out native task classes, samplers or asset "
                "metadata. Verify native imports and their actual callers; "
                "do not guess an import from an asset's display name.")
    lines.append("</asset_facts>")
    block = "\n".join(lines)
    # Coverage telemetry under the grep-able `[hydration][asset_facts]` marker.
    with suppress(Exception):
        _sys.stderr.write(
            f"[hydration][asset_facts] assets_resolved={assets_resolved}/{len(manifest.assets)} "
            f"methods_with_sigs={total_methods_with_sigs} "
            f"introspector_fires={total_introspector_fires} chars={len(block)}\n"
        )
        _sys.stderr.flush()
    # asset_facts is hydration tier 2.
    with suppress(Exception):
        from robocommons.core.session.event_loop import HydrationEvent, emit_event_sync
        emit_event_sync(HydrationEvent(
            tier=2, site="codegen", fires=1, chars=len(block),
        ))
    return block


def _render_asset_introspection(class_name: str, import_path: str) -> List[str]:
    """Indented introspection lines for one asset (behaviour, joints, sites, methods, kwargs).

    Returns [] when the class cannot be resolved or introspected; never raises,
    so introspection cannot break hydration.
    """
    import sys as _sys
    if not import_path:
        return []
    try:
        import importlib
        from robocommons.assets.asset_introspector import introspect_asset
        mod = importlib.import_module(import_path)
        cls = getattr(mod, class_name, None)
        if cls is None:
            return []
        report = introspect_asset(cls)
    except Exception as exc:
        with suppress(Exception):
            _sys.stderr.write(
                f"[hydration][asset_introspection] cls={class_name} "
                f"ok=False reason={type(exc).__name__}\n"
            )
            _sys.stderr.flush()
        return []

    out: List[str] = []

    # Measured behaviour: observations, never concept labels.
    if report.behavior_signature:
        out.append(
            f"    measured_behavior: {'; '.join(report.behavior_signature)}"
        )

    # Joints (articulated assets — surface for `package.get_state()` style code)
    if report.joints:
        joint_strs = []
        for j in report.joints[:4]:
            range_str = ""
            if j.range and j.range != (0.0, 0.0):
                range_str = f" range={j.range}"
            joint_strs.append(f"{j.name}({j.type}{range_str})")
        out.append(f"    joints: {' | '.join(joint_strs)}")

    # AABB half-extents (parsed from primitive geoms — None for
    # mesh-only assets where AABB lives in the .obj/.stl file).
    if report.aabb_half_extents:
        hx, hy, hz = report.aabb_half_extents
        out.append(
            f"    aabb_half_extents: ({hx:.4f}, {hy:.4f}, {hz:.4f}) "
            f"# meters — derived from primitive geoms"
        )
    else:
        # No static extent (dynamic model path or mesh-only): say so, and tell
        # the author to measure at runtime.
        # Keyed on the aabb field; add a geometry_source flag when a
        # non-render consumer needs one.
        out.append(
            "    static_geometry: UNAVAILABLE (dynamic/mesh) — measure extent "
            "at runtime, don't assume"
        )

    # Sites with their consumers and naming hints; bare names otherwise.
    if report.site_roles:
        for sr in report.site_roles[:6]:
            tags = []
            if sr.consumed_by:
                tags.append(f"consumed_by={','.join(sr.consumed_by[:3])}")
            if sr.naming_hint:
                tags.append(sr.naming_hint)
            tag_str = " — " + "; ".join(tags) if tags else ""
            out.append(f"    site: {sr.name}{tag_str}")
    elif report.named_sites:
        # Fallback to bare site names when no roles inferred.
        out.append(f"    xml_sites: {', '.join(report.named_sites[:6])}")

    # XML named_bodies — useful for composite geometry (e.g. package.flap_1)
    if report.named_bodies and len(report.named_bodies) >= 2:
        out.append(f"    xml_bodies: {', '.join(report.named_bodies[:6])}")

    # Novel methods by category; "other" keeps verbs like fold or pour.
    by_cat: Dict[str, List[str]] = {}
    for m in report.novel_methods:
        by_cat.setdefault(m.category, []).append(m.name)
    # Order: mutators first (state changes) → observers → predicates → placements → other.
    cat_order = ("mutator", "observer", "predicate", "placement", "other")
    for cat in cat_order:
        names = by_cat.get(cat, [])
        if not names:
            continue
        out.append(f"    novel_{cat}s: {', '.join(names[:5])}")

    # Instance properties found by the class walk.
    if report.runtime_attrs:
        attr_names = [a.name for a in report.runtime_attrs[:8]]
        out.append(f"    runtime_attrs: {', '.join(attr_names)}")

    # Usage lines for docstrings with parameter semantics (deprecations,
    # tolerances); the first line alone can mislead codegen.
    usage_lines = [
        m for m in report.novel_methods if " | " in (m.doc or "")
    ][:2]  # at most 2 methods, 150 chars each, to bound prompt size
    for m in usage_lines:
        out.append(f"    usage {m.name}: {m.doc.split(' | ', 1)[1][:150]}")

    # Module-level helpers next to the class, which the class walk misses.
    if report.module_helpers:
        out.append("    module_helpers (import from the asset's module):")
        for h in report.module_helpers[:3]:
            out.append(f"      - {h.signature}  # {h.doc[:60]}")

    # Constructor kwargs as name=default.
    if report.kwargs:
        kw_strs = []
        for k in report.kwargs[:6]:
            default_str = k.default_repr or ""
            if default_str and len(default_str) > 24:
                default_str = default_str[:21] + "..."
            kw_strs.append(f"{k.name}={default_str}" if default_str else k.name)
        out.append(f"    constructor_kwargs: {', '.join(kw_strs)}")

    return out



