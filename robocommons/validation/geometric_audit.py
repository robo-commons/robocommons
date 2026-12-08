"""Geometric checks on a measured scene snapshot.

:func:`run_geometric_audit` checks that measurements are complete and that each
placed prop lies inside the workspace, does not overlap another prop, sits at
a plausible height, has settled, rests stably and is not touching the robot.
Phase 4 runs it on the initial state and on each phase 6 seed state, phase 5
on the goal state. Welded fixtures are excluded from the placement checks.

Sections, in order:

- The audit and its result: ``run_geometric_audit``, ``GeometricAuditResult``,
  the measurement-completeness check, and which props are audited.
- Workspace bounds: the XY bounds check, and the schema's workspace in the
  world frame.
- Overlap between props: XY footprint overlap, refined by rotated rects,
  native contacts and shared containers.
- Height, rest and stability: z sanity, settled speed and stable placement.
- Robot clearance: props touching the robot and robot penetration.
"""
from __future__ import annotations

from contextlib import suppress
import math
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Sequence

from robocommons.core.stability import QVEL_REST_TOL, REST_SPEED_TOL_M_S, TILT_TOL_DEG


# ── The audit and its result ─────────────────────────────────────────────────


@dataclass(frozen=True)
class GeometricAuditResult:
    """Aggregate audit verdict + per-rule violation lists."""

    ok: bool
    workspace_violations: List[str]
    separation_violations: List[str]
    z_sanity_violations: List[str]
    settled_violations: List[str] = field(default_factory=list)
    # audited_count == 0 with a non-empty snapshot fails ok, unless every prop
    # is a welded fixture.
    audited_count: int = 0
    skipped_props: List[str] = field(default_factory=list)
    # Non-gating observations, e.g. a "stable" verdict that measured nothing.
    warnings: List[str] = field(default_factory=list)
    # Native measurements unavailable: task edits cannot repair the runtime.
    environment_errors: List[str] = field(default_factory=list)

    def violation_summary(self) -> str:
        """One-line summary for telemetry."""
        return (
            f"workspace={len(self.workspace_violations)} "
            f"separation={len(self.separation_violations)} "
            f"z_sanity={len(self.z_sanity_violations)} "
            f"settled={len(self.settled_violations)} "
            f"environment={len(self.environment_errors)} "
            f"audited={self.audited_count} warnings={len(self.warnings)}"
        )

    def violation_text(self) -> str:
        """Multi-line text for inclusion in PhaseResult.error / LLM run_input."""
        parts: List[str] = []
        if self.environment_errors:
            parts.append("environment_measurements:")
            parts.extend(f"  - {v}" for v in self.environment_errors)
        if self.workspace_violations:
            parts.append("workspace_bounds:")
            parts.extend(f"  - {v}" for v in self.workspace_violations)
        if self.separation_violations:
            parts.append("pairwise_separation:")
            parts.extend(f"  - {v}" for v in self.separation_violations)
        if self.z_sanity_violations:
            parts.append("z_sanity:")
            parts.extend(f"  - {v}" for v in self.z_sanity_violations)
        if self.settled_violations:
            parts.append("settled:")
            parts.extend(f"  - {v}" for v in self.settled_violations)
        if self.warnings:
            parts.append("warnings (non-gating):")
            parts.extend(f"  - {v}" for v in self.warnings)
        return "\n".join(parts)


def run_geometric_audit(
    raw_probe: Optional[Dict[str, Any]],
    *,
    workspace_x_range: Optional[Sequence[float]] = None,
    workspace_y_range: Optional[Sequence[float]] = None,
    floor_z: Optional[float] = None,
    ceiling_z: Optional[float] = None,
    z_stack_tolerance: float = 0.02,
    speed_tol_m_s: float = REST_SPEED_TOL_M_S,
    props_key: str = "props",
    gate_settled: bool = True,
) -> GeometricAuditResult:
    """Run every geometric audit on a probe snapshot; incomplete measurements fail.

    ``gate_settled=False`` reports settled violations without failing ``ok``;
    acceptance phases keep the default.
    """
    robot = raw_probe.get("robot") if isinstance(raw_probe, dict) else None
    static = (robot.get("static_clearance") or {}) if isinstance(robot, dict) else {}
    environment_errors = []
    if static.get("status") in {"unknown", "partial"}:
        environment_errors.append(
            f"robot static clearance UNVERIFIED: {static.get('reason') or static.get('unknown_examples')} "
            "— repair native geometry measurement support in the framework/runtime; "
            "this is not evidence of a task collision")
    incomplete = measurement_errors(raw_probe, props_key)
    if incomplete:
        return GeometricAuditResult(False, [], [], [], settled_violations=incomplete,
                                    environment_errors=environment_errors)
    props = raw_probe[props_key]
    workspace_v = audit_workspace_bounds(
        props, x_range=workspace_x_range, y_range=workspace_y_range,
    )
    separation_v = audit_pairwise_separation(
        props, z_stack_tolerance=z_stack_tolerance,
    )
    # z bounds come from the measured support surface when present.
    surface_z = raw_probe.get("support_surface_z")
    try:
        surface_z = float(surface_z) if surface_z is not None else None
    except (TypeError, ValueError):
        surface_z = None
    # The lowest support (a sink basin, a low shelf) sets the floor reference.
    _sz_all = []
    for _s in (raw_probe.get("support_surfaces") or []):
        with suppress(TypeError, ValueError, AttributeError):
            _sz_all.append(float(_s.get("z")))
    if surface_z is not None:
        _sz_all.append(surface_z)
    low_surface_z = min(_sz_all) if _sz_all else None
    z_v = audit_z_sanity(
        props, floor_z=floor_z, ceiling_z=ceiling_z, surface_z=surface_z,
        low_surface_z=low_surface_z,
    )
    settled_v = incomplete + audit_settled(props, speed_tol_m_s=speed_tol_m_s)
    # Stability gates with settled; "WARN:" entries become non-gating warnings.
    _stably = audit_stably_placed(props, speed_tol_m_s=speed_tol_m_s)
    _stably_warn = [v[len("WARN:"):] for v in _stably if v.startswith("WARN:")]
    settled_v = settled_v + [v for v in _stably if not v.startswith("WARN:")]
    # Robot contact and penetration always gate, reported with separation.
    separation_v = separation_v + audit_robot_clearance(
        props, raw_probe.get("robot"))
    # Without a robot payload the robot rules did not run; warn.
    if not raw_probe.get("robot"):
        _rw = ("robot audit VACUOUS: probe payload has no 'robot' block "
               "(framework exposes no robot_base_body_id seam) — prop-on-"
               "robot / robot-fused / reach rules did not run")
    else:
        _rw = None
    # No audited props in a non-empty snapshot means nothing was checked; fail
    # with the fix named rather than pass an unaudited scene.
    audited_names = [n for n, s in props.items() if _is_audited_prop(s)]
    skipped_names = [n for n in props if n not in audited_names]
    vacuous_v: List[str] = []
    _vac_note = None
    if props and not audited_names and all(
            s.get("welded") for s in props.values()):
        # A fixtures-only task (close the drawer) places nothing; failing it
        # would push the author to add a prop as set dressing.
        _vac_note = (f"audit VACUOUS (non-gating): all {len(props)} snapshot "
                     f"props are welded/articulated fixtures — nothing "
                     f"placeable to audit")
    elif props and not audited_names:
        vacuous_v.append(
            f"audit VACUOUS: 0 of {len(props)} snapshot props expose "
            f"footprint_radius, so no geometric/stability check ran — the "
            f"framework's placeable props must expose footprint_radius/"
            f"footprint_radius_z (see framework-onboarding references/"
            f"per-member-discovery.md)"
        )
    # A 'stable' verdict whose facts all failed open is unverified.
    warnings: List[str] = []
    for name, snap in props.items():
        facts = snap.get("stability_facts")
        if (snap.get("stably_settled") is True and isinstance(facts, dict)
                and facts and not any(facts.values())):
            warnings.append(
                f"{name}: stably_settled=True with ZERO measured facts "
                f"(all stability reads failed open — unverified, not verified)"
            )
    warnings = warnings + _stably_warn
    for _w in (_vac_note, _rw):
        if _w:
            warnings.append(_w)
    # Reach advisory from the measured robot base and arm reach; never gates.
    with suppress(TypeError, ValueError):
        _rb = raw_probe.get("robot") or {}
        _bp = _rb.get("base_pos")
        _reach = float(_rb.get("reach_m") or 0.0)
        if _bp is not None and _reach > 0.0:
            import math
            for _n, _s in props.items():
                if not _is_audited_prop(_s):
                    continue
                _p = _s.get("pos") or []
                if len(_p) >= 2:
                    _dist = math.hypot(float(_p[0]) - float(_bp[0]),
                                       float(_p[1]) - float(_bp[1]))
                    if _dist > _reach:
                        warnings.append(
                            f"{_n}: {_dist:.2f}m from robot base > measured "
                            f"arm reach {_reach:.2f}m — likely unreachable "
                            f"(advisory)")
    settled_v = settled_v + vacuous_v
    ok = not (environment_errors or incomplete or workspace_v or separation_v or z_v or vacuous_v
              or (settled_v if gate_settled else []))
    return GeometricAuditResult(
        ok=ok,
        workspace_violations=workspace_v,
        separation_violations=separation_v,
        z_sanity_violations=z_v,
        settled_violations=settled_v,
        audited_count=len(audited_names),
        skipped_props=skipped_names,
        warnings=warnings,
        environment_errors=environment_errors,
    )


def measurement_errors(raw_probe, props_key="props"):
    """Errors for missing or invalid native measurements in ``raw_probe``; [] when complete.

    Welded fixtures may omit the free-body fields (speed, footprint, orientation, contacts)."""
    if not isinstance(raw_probe, dict):
        return ["physical snapshot was not measured"]
    errors = [f"{name}: capture failed: {error}" for name, error
              in (raw_probe.get("capture_errors") or {}).items()]
    props = raw_probe.get(props_key)
    if not isinstance(props, dict) or not props:
        return errors + ["physical snapshot has no measured assets"]
    if raw_probe.get("settle_error") or raw_probe.get("settle_steps") == "SKIPPED":
        errors.append("native settling failed: " + str(raw_probe.get("settle_error") or "SKIPPED"))
    if raw_probe.get("joint_state_error"):
        errors.append("native articulated state unavailable: " + str(raw_probe["joint_state_error"]))
    joints = raw_probe.get("joint_positions")
    velocities = raw_probe.get("joint_velocities")
    if joints:
        if not isinstance(velocities, dict) or set(velocities) != set(joints):
            errors.append("native articulation velocities were not measured")
        else:
            for name, value in velocities.items():
                try:
                    speed = abs(float(value))
                    if not math.isfinite(speed) or speed > QVEL_REST_TOL:
                        errors.append(f"{name}: native joint is not settled (velocity={value})")
                except (TypeError, ValueError):
                    errors.append(f"{name}: native joint velocity was not measured")
    for name, row in props.items():
        if not isinstance(row, dict):
            errors.append(f"{name}: invalid asset snapshot")
            continue
        try:
            if len(row["pos"]) != 3 or not all(math.isfinite(float(v)) for v in row["pos"]):
                raise ValueError("Invalid pose")
        except (KeyError, TypeError, ValueError):
            errors.append(f"{name}: position was not measured")
        if row.get("welded"):
            continue
        if _surface_speed(row) is None:
            errors.append(f"{name}: collision-surface speed was not measured")
        try:
            if not math.isfinite(float(row["footprint_radius"])) or float(row["footprint_radius"]) <= 0:
                raise ValueError("Invalid footprint")
        except (KeyError, TypeError, ValueError):
            errors.append(f"{name}: footprint was not measured")
        try:
            quat = [float(v) for v in row["quat"]]
            if len(quat) != 4 or not all(math.isfinite(v) for v in quat) or abs(sum(v*v for v in quat)-1.0) > 1e-3:
                raise ValueError("Invalid quaternion")
        except (KeyError, TypeError, ValueError):
            errors.append(f"{name}: orientation was not measured")
        bounds = row.get("aabb")
        if bounds is not None:
            try:
                lo, hi = bounds
                if len(lo) != 3 or len(hi) != 3 or any(
                    not math.isfinite(float(a)) or not math.isfinite(float(b)) or float(a) > float(b)
                    for a, b in zip(lo, hi)
                ):
                    raise ValueError("Invalid bounds")
            except (TypeError, ValueError):
                errors.append(f"{name}: world footprint was not measured")
        # A stationary zero-gravity body is not evidence of physical support.
        try:
            count = row["contacts"]["count"]
            if not math.isfinite(float(count)) or float(count) < 0:
                raise ValueError("Invalid contacts")
            if count == 0:
                errors.append(f"{name}: no physical support contact")
        except (KeyError, TypeError, ValueError):
            errors.append(f"{name}: contacts were not measured")
    return errors


def _is_audited_prop(snap: Dict[str, Any]) -> bool:
    """True for props the task places: a measured footprint and not welded.

    Fixtures (table, walls, a welded sink) come from the scene, and their
    origins are frame conventions (a sink body can sit at z=0 under a 0.75 m
    basin), so auditing them gives false positives.
    """
    return (snap.get("footprint_radius") is not None
            and not snap.get("welded"))


__all__ = [
    "GeometricAuditResult",
    "audit_workspace_bounds",
    "audit_pairwise_separation",
    "audit_z_sanity",
    "run_geometric_audit",
    "lookup_workspace_from_schema",
]


# ── Workspace bounds ─────────────────────────────────────────────────────────


def audit_workspace_bounds(
    props: Dict[str, Dict[str, Any]],
    *,
    x_range: Optional[Sequence[float]] = None,
    y_range: Optional[Sequence[float]] = None,
) -> List[str]:
    """Require each complete measured XY footprint inside the declared region."""
    if x_range is None and y_range is None:
        return []
    violations: List[str] = []
    for name, snap in props.items():
        if not _is_audited_prop(snap):
            continue
        pos = snap.get("pos")
        if not isinstance(pos, (list, tuple)) or len(pos) < 2:
            continue
        bounds = snap.get("aabb")
        if bounds and len(bounds) == 2:
            x0, y0 = map(float, bounds[0][:2])
            x1, y1 = map(float, bounds[1][:2])
        else:
            half = snap.get("half_extents_xy")
            if half is None:
                radius = float(snap["footprint_radius"])
                half = (radius, radius)
            x0, x1 = float(pos[0]) - float(half[0]), float(pos[0]) + float(half[0])
            y0, y1 = float(pos[1]) - float(half[1]), float(pos[1]) + float(half[1])
        for axis, low, high, allowed in (("x", x0, x1, x_range), ("y", y0, y1, y_range)):
            if allowed is not None:
                lo, hi = map(float, allowed)
                if low < lo - 1e-6 or high > hi + 1e-6:
                    violations.append(f"{name}: {axis} footprint [{low:.3f}, {high:.3f}] "
                                      f"outside [{lo:.3f}, {hi:.3f}]")
    return violations


def lookup_workspace_from_schema(schema: Dict[str, Any]) -> tuple:
    """Read the manifest workspace persisted in the plan's schema or metadata."""
    workspace = _workspace_from_schema(schema)
    return workspace.get("x_range"), workspace.get("y_range")


def _workspace_from_schema(schema):
    if not isinstance(schema, dict):
        return {}
    workspace = schema.get("workspace")
    if not isinstance(workspace, dict):
        workspace = (schema.get("metadata") or {}).get("workspace")
    return workspace if isinstance(workspace, dict) else {}


def resolve_workspace_world(schema: Dict[str, Any], probe: Optional[Dict[str, Any]],
                            props_key: str = "props") -> tuple:
    """The schema's workspace (x_range, y_range) in the world frame.

    A non-world reference frame is offset by its one measured support surface in
    ``probe``; raises ValueError if that binding is missing or ambiguous. Object
    poses never choose the frame.
    """
    x, y = lookup_workspace_from_schema(schema)
    if x is None and y is None:
        return x, y
    workspace = _workspace_from_schema(schema)
    frame = str(workspace.get("reference_frame") or "world")
    if frame == "world":
        return x, y
    state = probe or {}
    binding = state.get("workspace_binding") or {}
    name = (workspace.get("support") or workspace.get("surface")
            or workspace.get("fixture") or binding.get("body") or frame)
    surfaces = state.get("support_surfaces") or []
    anchors = [row for row in surfaces if row.get("name") == name]
    if not anchors and len(surfaces) == 1 and name == "table_top":
        anchors = surfaces
    if len(anchors) != 1 or anchors[0].get("xy") is None:
        raise ValueError(f"Workspace frame {frame!r} requires one measured support binding; got {name!r}")
    ax, ay = map(float, anchors[0]["xy"][:2])
    return ([float(v) + ax for v in x] if x is not None else None,
            [float(v) + ay for v in y] if y is not None else None)


# ── Overlap between props ────────────────────────────────────────────────────


def audit_pairwise_separation(
    props: Dict[str, Dict[str, Any]],
    *,
    z_stack_tolerance: float = 0.02,
) -> List[str]:
    """Flag pairs of audited props whose XY footprints overlap.

    Skips pairs more than ``z_stack_tolerance`` m apart in z (stacked), pairs
    in measured contact, a prop nested in the other, and pairs packed in one
    container. Uses per-axis half-extents when both props have them (overlap up
    to 5 mm deep is allowed), else ``footprint_radius`` (default 0.025 m).
    Exactly touching is allowed.

    Returns strings like "prop_a × prop_b: xy_dist=0.041 < sum_radii=0.060 (likely overlap)".
    """
    DEFAULT_RADIUS = 0.025  # 2.5 cm — small but nonzero so check fires
    names = [n for n, snap in props.items() if _is_audited_prop(snap)]
    violations: List[str] = []
    for i in range(len(names)):
        for j in range(i + 1, len(names)):
            a, b = names[i], names[j]
            pa = props[a].get("pos")
            pb = props[b].get("pos")
            if not (isinstance(pa, (list, tuple)) and len(pa) >= 3):
                continue
            if not (isinstance(pb, (list, tuple)) and len(pb) >= 3):
                continue
            if abs(float(pa[2]) - float(pb[2])) > z_stack_tolerance:
                continue
            # in measured contact: a deliberate rest (food on a plate).
            if _touching(props[a], b, props[b]) or _touching(props[b], a, props[a]):
                continue
            ra = props[a].get("footprint_radius") or DEFAULT_RADIUS
            rb = props[b].get("footprint_radius") or DEFAULT_RADIUS
            try:
                ra = float(ra)
                rb = float(rb)
            except (TypeError, ValueError):
                ra, rb = DEFAULT_RADIUS, DEFAULT_RADIUS
            dx = float(pa[0]) - float(pb[0])
            dy = float(pa[1]) - float(pb[1])
            # Rect test when both props have per-axis half-extents (the circle
            # test false-flags legal rect packings); circle test otherwise.
            ha = props[a].get("half_extents_xy")
            hb = props[b].get("half_extents_xy")
            if (isinstance(ha, (list, tuple)) and len(ha) == 2
                    and isinstance(hb, (list, tuple)) and len(hb) == 2):
                try:
                    # The smaller rect fully inside the larger is an inside()
                    # goal (tomato in a shallow bowl); adjacent props never nest.
                    s, g = ((ha, hb)
                            if float(ha[0]) * float(ha[1])
                            <= float(hb[0]) * float(hb[1]) else (hb, ha))
                    if (abs(dx) + float(s[0]) <= float(g[0])
                            and abs(dy) + float(s[1]) <= float(g[1])):
                        continue
                    overlap = (abs(dx) < float(ha[0]) + float(hb[0])
                               and abs(dy) < float(ha[1]) + float(hb[1]))
                except (TypeError, ValueError):
                    overlap = None
                if overlap is not None:
                    if overlap:
                        # Depth up to 5 mm is measurement noise; a prop on
                        # another's footprint is centimetres deep.
                        depth = min(
                            float(ha[0]) + float(hb[0]) - abs(dx),
                            float(ha[1]) + float(hb[1]) - abs(dy))
                        # AABBs overstate yawed props; re-measure with rotated rects.
                        if depth > 0.005:
                            obb_depth = _obb_refined_depth(
                                props[a], props[b], ha, hb)
                            if obb_depth is not None:
                                depth = obb_depth
                        if depth > 0.005:
                            # Props packed in one container (eggs in a bowl) may
                            # touch; real interpenetration is ejected by the
                            # solver and caught by the settled audit.
                            host = _shared_container(props, a, b)
                            if host is not None:
                                continue
                            violations.append(
                                f"{a} × {b}: axis gaps ({abs(dx):.3f},{abs(dy):.3f})"
                                f" < half-extent sums ({float(ha[0]) + float(hb[0]):.3f},"
                                f"{float(ha[1]) + float(hb[1]):.3f}) (rect overlap)"
                                + _xy_pair(a, pa, b, pb)
                            )
                    continue
            xy_dist = math.sqrt(dx * dx + dy * dy)
            sum_radii = ra + rb
            # < so exactly touching (place_beside gap='touching') is allowed.
            if xy_dist < sum_radii:
                violations.append(
                    f"{a} × {b}: xy_dist={xy_dist:.3f} < "
                    f"sum_radii={sum_radii:.3f} (likely overlap)"
                    + _xy_pair(a, pa, b, pb)
                )
    return violations


def _obb_refined_depth(
    snap_a: Dict[str, Any],
    snap_b: Dict[str, Any],
    ha: Sequence,
    hb: Sequence,
) -> Optional[float]:
    """Exact rotated-rect penetration depth (m) for an AABB-flagged pair, or None.

    Snapshot ``half_extents_xy`` are world-AABB halves, which inflate a yawed
    long prop; this deflates them to body rects using the ``quat`` yaw and runs
    a separating-axis test. None (missing or tilted quat, near the 45° deflation
    singularity) means the caller keeps the AABB verdict."""
    try:
        from robocommons.core.placement_sampling import (
            _deflate_aabb_halves, _quat_yaw, obb_overlap_depth)
    except Exception:
        return None
    yaws, rects, centers = [], [], []
    for snap, h in ((snap_a, ha), (snap_b, hb)):
        yaw = _quat_yaw(snap.get("quat"))
        if yaw is None:
            return None
        body = _deflate_aabb_halves((float(h[0]), float(h[1])), yaw)
        if body is None:
            return None
        pos = snap.get("pos")
        yaws.append(yaw)
        rects.append(body)
        centers.append((float(pos[0]), float(pos[1])))
    try:
        return float(obb_overlap_depth(centers[0], rects[0], yaws[0],
                                       centers[1], rects[1], yaws[1]))
    except (TypeError, ValueError):
        return None


def _touching(snap: Dict[str, Any], other_key: str,
              other_snap: Optional[Dict[str, Any]] = None) -> bool:
    """True when ``snap`` touches ``other_snap``, matched by native geom IDs.

    Falls back to matching partner names against ``other_key`` when there are
    neither contact pairs nor ``other_snap`` geom IDs."""
    contacts = snap.get("contacts") or {}
    if other_snap is not None and ("pairs" in contacts or "geom_ids" in other_snap):
        ids, other_ids = _contact_geom_ids(snap), other_snap.get("geom_ids")
        if (ids is None or not isinstance(other_ids, (list, tuple))
                or any(type(g) is not int or g < 0 for g in other_ids)):
            return False
        return bool(ids.intersection(other_ids))
    # Name matching runs only when there are no IDs to compare.
    ps = contacts.get("partners") or []
    k = str(other_key).lower()
    return any(str(p).lower() == k or str(p).lower().startswith(k + "_")
               for p in ps)


def _contact_geom_ids(snap):
    """The prop's contact partner geom IDs, or None if missing or malformed."""
    pairs = (snap.get("contacts") or {}).get("pairs")
    if not isinstance(pairs, (list, tuple)):
        return None
    ids = [p.get("geom_id") if isinstance(p, dict) else None for p in pairs]
    if any(type(g) is not int or g < 0 for g in ids):
        return None
    return set(ids)


def _nests_within(inner: Dict[str, Any], outer: Dict[str, Any]) -> bool:
    """True when ``inner``'s XY rect fits inside ``outer``'s; False if either is unmeasured."""
    ip, ih = inner.get("pos"), inner.get("half_extents_xy")
    op, oh = outer.get("pos"), outer.get("half_extents_xy")
    try:
        return (abs(float(ip[0]) - float(op[0])) + float(ih[0]) <= float(oh[0])
                and abs(float(ip[1]) - float(op[1])) + float(ih[1])
                <= float(oh[1]))
    except (TypeError, ValueError, IndexError):
        return False


def _shared_container(
    props: Dict[str, Dict[str, Any]], a: str, b: str,
) -> Optional[str]:
    """An audited third prop whose XY rect contains both ``a`` and ``b`` (eggs in a bowl), else None.

    Fixtures are excluded: a counter-sized rect would exempt every pair."""
    for c, snap in props.items():
        if c in (a, b) or not _is_audited_prop(snap):
            continue
        if _nests_within(props[a], snap) and _nests_within(props[b], snap):
            return c
    return None


def _xy_pair(a, pa, b, pb) -> str:
    """Both measured XY centres, so the author sees which placement overlaps."""
    return (f"; {a} at ({float(pa[0]):+.3f},{float(pa[1]):+.3f}),"
            f" {b} at ({float(pb[0]):+.3f},{float(pb[1]):+.3f})")


# ── Height, rest and stability ───────────────────────────────────────────────


def audit_z_sanity(
    props: Dict[str, Dict[str, Any]],
    *,
    floor_z: Optional[float] = None,
    ceiling_z: Optional[float] = None,
    surface_z: Optional[float] = None,
    low_surface_z: Optional[float] = None,
) -> List[str]:
    """Flag props below the floor (fell through) or above the ceiling (launched).

    With a measured ``surface_z`` the bounds come from the scene, using prop
    heights of 2 * ``footprint_radius_z``: floor = lowest support
    (``low_surface_z`` if given, e.g. a sink basin) minus the tallest prop and a
    margin; ceiling = ``surface_z`` plus a stack of all props and the margin.
    Without ``surface_z`` only explicit ``floor_z``/``ceiling_z`` apply.

    Returns strings like "prop_name: z=0.310 below floor 0.700".
    """
    if surface_z is not None:
        heights = [
            2.0 * float(s["footprint_radius_z"])
            for s in props.values()
            if _is_audited_prop(s) and s.get("footprint_radius_z")
        ]
        max_h = max(heights) if heights else 0.30   # tallest single prop
        total_h = sum(heights) if heights else 0.60  # tallest conceivable stack
        margin = max(0.05, max_h)                    # measured slack
        _floor_ref = (float(low_surface_z) if low_surface_z is not None
                      else float(surface_z))
        floor_z = _floor_ref - max_h - margin
        ceiling_z = float(surface_z) + total_h + margin
    violations: List[str] = []
    for name, snap in props.items():
        if not _is_audited_prop(snap):
            continue
        pos = snap.get("pos")
        if not isinstance(pos, (list, tuple)) or len(pos) < 3:
            continue
        z = float(pos[2])
        if math.isnan(z) or math.isinf(z):
            violations.append(f"{name}: z={z} (non-finite)")
            continue
        if floor_z is not None and z < floor_z:
            violations.append(f"{name}: z={z:.3f} below floor {floor_z:.3f}")
        elif ceiling_z is not None and z > ceiling_z:
            violations.append(f"{name}: z={z:.3f} above ceiling {ceiling_z:.3f}")
    return violations


def audit_settled(
    props: Dict[str, Dict[str, Any]],
    *,
    speed_tol_m_s: float = REST_SPEED_TOL_M_S,
) -> List[str]:
    """Flag audited props whose collision-surface speed (m/s) is unmeasured or above ``speed_tol_m_s``."""
    violations: List[str] = []
    for name, snap in props.items():
        if not _is_audited_prop(snap):
            continue
        speed = _surface_speed(snap)
        if speed is None:
            violations.append(f"{name}: collision-surface speed was not measured")
        elif speed > speed_tol_m_s:
            violations.append(
                f"{name}: collision_speed={speed:.4g} m/s > {speed_tol_m_s} "
                f"(not settled — still moving)"
            )
    return violations


def _surface_speed(snap):
    """The prop's measured collision-surface speed bound (m/s), or None if unusable."""
    try:
        value = snap["collision_speed"]["bound_m_s"]
        if isinstance(value, bool):
            return None
        speed = float(value)
        return speed if math.isfinite(speed) and speed >= 0 else None
    except (KeyError, TypeError, ValueError):
        return None


def audit_stably_placed(
    props: Dict[str, Dict[str, Any]],
    *,
    tilt_tol_deg: float = TILT_TOL_DEG,
    speed_tol_m_s: float = REST_SPEED_TOL_M_S,
) -> List[str]:
    """Flag audited props that are not stably resting; static alone is not enough.

    Reads the probe's ``tilt_deg`` (degrees from the nearest measured stable
    orientation, yaw-invariant; limit ``tilt_tol_deg``) and ``stably_settled``
    (static, upright and on the recorded support). Props without these fields
    are skipped. Messages name the prop and magnitude; downgraded cases are
    prefixed "WARN:" for the caller's non-gating warnings."""
    violations: List[str] = []
    # Props nested in or resting on another audited prop (egg in a bowl, banana
    # on a plate): free-surface stable poses do not apply, so static means WARN.
    nested = {
        n for n, s in props.items()
        if _is_audited_prop(s)
        and any(_nests_within(s, cs) or _touching(s, c, cs)
                for c, cs in props.items()
                if c != n and _is_audited_prop(cs))
    }
    for name, snap in props.items():
        if not _is_audited_prop(snap):
            continue
        tilt = snap.get("tilt_deg")
        try:
            tilt = float(tilt) if tilt is not None else None
        except (TypeError, ValueError):
            tilt = None
        # Name the contact partners so the reader sees what the prop rests on.
        partners = ((snap.get("contacts") or {}).get("partners")) or []
        where = f" resting-on={sorted(set(partners))[:3]}" if partners else ""
        if tilt is not None and tilt > tilt_tol_deg:
            # Static on a single support means a stable face the reference set
            # missed (a spoon on its bowl lip): WARN. Propped by a second body fails.
            speed = _surface_speed(snap)
            static = speed is not None and speed <= speed_tol_m_s
            if static and (_contact_support_count(snap, props) == 1 or name in nested):
                violations.append(
                    f"WARN:{name}: tilt_deg={tilt:.1f} > {tilt_tol_deg} but "
                    f"measured STATIC (surface_speed={speed:.4g} m/s) "
                    + ("nested in a container footprint"
                       if name in nested else "on a single support")
                    + f"{where} — resting on an unenumerated stable face"
                )
            else:
                violations.append(
                    f"{name}: tilt_deg={tilt:.1f} > {tilt_tol_deg} (not resting in a "
                    f"measured stable orientation){where} — SEAT {name} at its measured "
                    f"stable orientation (stable_orientations[0]) centered on its support "
                    f"via the placement primitive, not a bare position-only set_pose drop"
                )
            continue
        settled = snap.get("stably_settled")
        if settled is False:
            # The recorded support stays the pre-goal surface after
            # place_inside, so a nested prop always reads False here.
            speed = _surface_speed(snap)
            if name in nested and speed is not None and speed <= speed_tol_m_s:
                violations.append(
                    f"WARN:{name}: stably_settled=False but measured STATIC "
                    f"(surface_speed={speed:.4g} m/s) nested in a container footprint{where}"
                )
                continue
            violations.append(
                f"{name}: stably_settled=False (moving, tilted, or not in contact "
                f"with its intended support){where} — re-seat {name} at a measured "
                f"stable orientation on its support"
            )
    return violations


def _contact_support_count(snap, props):
    """Number of distinct bodies the prop touches, or None if a geom's owner is unclear.

    Uses each contact pair's ``body_id``; pairs without it are mapped to
    bodies through the task props' ``geom_ids``. A snapshot without pairs
    counts distinct partner names.
    """
    contacts = snap.get("contacts") or {}
    if "pairs" not in contacts:  # without pairs there are only partner names
        return len(set(contacts.get("partners") or []))
    ids = _contact_geom_ids(snap)
    if ids is None:
        return None
    pairs = contacts["pairs"]
    if any("body_id" in pair for pair in pairs):
        # Native scene ownership includes unselected fixtures. Separate fixed
        # bodies remain separate: body_weldid would collapse them into world.
        owners = {}
        for pair in pairs:
            geom, body = pair["geom_id"], pair.get("body_id")
            if (type(body) is not int or body < 0
                    or geom in owners and owners[geom] != body):
                return None
            owners[geom] = body
        return len(set(owners.values()))
    # Pairs without body_id: each geom must belong to exactly one task prop.
    supports = set()
    for geom in ids:
        owners = {s["body_id"] for s in props.values()
                  if type(s.get("body_id")) is int and s["body_id"] >= 0
                  and isinstance(s.get("geom_ids"), (list, tuple))
                  and all(type(g) is int and g >= 0 for g in s["geom_ids"])
                  and geom in s["geom_ids"]}
        if len(owners) != 1:
            return None
        supports.update(owners)
    return len(supports)


# ── Robot clearance ──────────────────────────────────────────────────────────


def audit_robot_clearance(
    props: Dict[str, Dict[str, Any]],
    robot: Optional[Dict[str, Any]],
    *,
    penetration_tol: float = -0.005,
) -> List[str]:
    """Robot-safety violations from the probe's ``robot`` payload.

    Flags (a) any prop in contact with a robot geom, and (b) the robot
    penetrating scene geometry deeper than ``penetration_tol`` (m, default
    -0.005; resting contacts sit at 0 to -3 mm), including native signed
    distances for fixed pairs. ``robot`` None or empty gives []. Light touches
    are not reported: the robot always rests on its floor or pedestal."""
    if not isinstance(robot, dict) or not robot:
        return []
    out: List[str] = []
    geom_names = set(robot.get("geom_names") or [])
    if geom_names:
        for name, snap in props.items():
            # A welded fixture cannot be re-placed; its overlap with the robot
            # is the penetration check below.
            if snap.get("welded"):
                continue
            partners = set(((snap.get("contacts") or {}).get("partners")) or [])
            hit = sorted(partners & geom_names)
            if hit:
                out.append(
                    f"{name}: contacting ROBOT geoms {hit[:3]} — a prop must "
                    f"never rest on/against the robot (re-place it clear of "
                    f"the arm)")
    rc = robot.get("contacts") or {}
    md = rc.get("min_dist")
    with suppress(TypeError, ValueError):
        if md is not None and float(md) < float(penetration_tol):
            out.append(
                f"robot FUSED/penetrating scene geometry: min contact dist "
                f"{float(md) * 1000:.1f}mm < {penetration_tol * 1000:.0f}mm "
                f"(partners={list(rc.get('partners') or [])[:4]}) — the robot "
                f"base/arm overlaps a fixture or asset in this captured state")
    static = robot.get("static_clearance") or {}
    md = static.get("min_dist")
    with suppress(TypeError, ValueError):
        if md is not None and float(md) < float(penetration_tol):
            out.append(
                f"robot FUSED/penetrating fixed scene geometry: native signed distance "
                f"{float(md) * 1000:.1f}mm < {penetration_tol * 1000:.0f}mm "
                f"(pair={static.get('closest_pair')}) — fixed robot/scene overlap "
                f"measured separately from generated contacts")
    return out
