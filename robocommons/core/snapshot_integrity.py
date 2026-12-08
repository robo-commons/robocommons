"""Checks on a settled snapshot: props that penetrate, and props staged inside fixtures.

The validator runs these on the initial snapshot
(``_initial_integrity_error`` in ``robocommons/validation/pipeline.py``), so
the authoring model sees any finding in its validation error. Every quantity
is read from the snapshot's own rows. Standard library only, so the module
imports without numpy or MuJoCo.
"""
from __future__ import annotations

# Resting-contact margin in metres: a contact distance below -RESTING_TOL is
# penetration. t0_contact_offenders and _lift_out_of_penetration use it too.
RESTING_TOL = 5e-4


# Prop-on-prop bearing allowance, as a fraction of the smaller member's
# half-height (footprint_radius_z): stacks compress under penalty contact in
# proportion to part size. Real rests reach ~30%, embeddings ~100%.
BEARING_FRACTION = 1.0 / 3.0


def _aabbs_overlap(a, b) -> bool:
    (ax0, ay0, az0), (ax1, ay1, az1) = a
    (bx0, by0, bz0), (bx1, by1, bz1) = b
    return (float(ax0) <= float(bx1) and float(bx0) <= float(ax1)
            and float(ay0) <= float(by1) and float(by0) <= float(ay1)
            and float(az0) <= float(bz1) and float(bz0) <= float(az1))


def penetration_convictions(rows: dict) -> list:
    """List every non-welded prop that penetrates beyond its tolerance.

    Returns sorted strings like ``"name(-13.7mm vs partner_body; 3 contacts)"``.
    Welded rows are skipped; the movable side of each contact reports it.

    A row with per-contact ``pairs`` is judged pair by pair: the strict
    :data:`RESTING_TOL` against a welded or unrecorded partner, and the
    bearing allowance (:data:`BEARING_FRACTION` of the smaller half-height)
    between two movable props. So a nearby fixture's AABB cannot loosen the
    tolerance for a cube-on-cube contact. A row without pairs falls back to
    AABB overlap:
      - overlaps a welded row → strict;
      - overlaps only movable props → the bearing allowance on the smallest
        half-height among them (a stack compresses, an embedding goes
        deeper);
      - overlaps nothing recorded → strict (deep contact with a body the
        snapshot did not record is still a defect);
      - has no AABB → the bearing allowance on its own half-height, or
        skipped if that is unknown."""
    rows = rows or {}
    body_names = {row.get("body_id"): n for n, row in rows.items()
                  if isinstance(row, dict) and row.get("body_id") is not None}

    def _entry(name, dist_m, row, partners=()):
        # Partner and contact count help tell a collider issue from a bad pose.
        count = (row.get("contacts") or {}).get("count")
        return (f"{name}({dist_m * 1000:.1f}mm"
                + (f" vs {', '.join(partners)}" if partners else "")
                + (f"; {count} contacts" if count is not None else "") + ")")

    geom_rows = {}
    for row in rows.values():
        for geom_id in (row or {}).get("geom_ids") or []:
            geom_rows.setdefault(geom_id, []).append(row)
    bad = []
    for name, row in rows.items():
        row = row or {}
        if row.get("welded"):
            continue
        dist = (row.get("contacts") or {}).get("min_dist")
        if dist is None or float(dist) >= -RESTING_TOL:
            continue
        pairs = (row.get("contacts") or {}).get("pairs")
        if pairs:
            violations, partner_names = [], []
            own = float(row.get("footprint_radius_z") or 0.0)
            for pair in pairs:
                distance = float(pair["min_dist"])
                partners = geom_rows.get(pair["geom_id"], [])
                heights = [float(p.get("footprint_radius_z") or 0.0)
                           for p in partners]
                tol = RESTING_TOL
                if (own > 0 and heights and min(heights) > 0
                        and not any(p.get("welded") for p in partners)):
                    tol = max(tol, BEARING_FRACTION * min(own, *heights))
                if distance < -tol:
                    violations.append(distance)
                    label = (body_names.get(pair.get("body_id"))
                             or pair.get("body_name")
                             or f"body{pair.get('body_id')}")
                    if label not in partner_names:
                        partner_names.append(label)
            if violations:
                bad.append(_entry(name, min(violations), row, partner_names))
            continue
        aabb = row.get("aabb")
        own = float(row.get("footprint_radius_z") or 0.0)
        if not aabb:
            # Without an aabb no partner is known and real rests reach -5.9 mm,
            # so use the own-height bearing allowance, or skip without fr_z.
            if own > 0 and float(dist) < -max(RESTING_TOL,
                                              BEARING_FRACTION * own):
                bad.append(_entry(name, float(dist), row))
            continue
        tol = RESTING_TOL
        if aabb:
            welded_hit = False
            frzs = []
            own = float(row.get("footprint_radius_z") or 0.0)
            if own > 0:
                frzs.append(own)
            for on, orow in rows.items():
                orow = orow or {}
                if on == name or not orow.get("aabb"):
                    continue
                if not _aabbs_overlap(aabb, orow["aabb"]):
                    continue
                if orow.get("welded"):
                    welded_hit = True
                    break
                ofrz = float(orow.get("footprint_radius_z") or 0.0)
                if ofrz > 0:
                    frzs.append(ofrz)
            if not welded_hit and len(frzs) > 1:
                tol = max(RESTING_TOL, BEARING_FRACTION * min(frzs))
        if float(dist) < -tol:
            bad.append(_entry(name, float(dist), row))
    return sorted(bad)


def cavity_staging_convictions(snap: dict) -> list:
    """Find non-welded props staged inside a welded fixture at t0, such as a
    prop placed in a sink basin.

    Returns ``[(prop, message), ...]``. A prop is reported only when all of
    these hold, read from the snapshot's own rows:
      (1) its XY centre is inside the fixture's AABB;
      (2) its AABB top is below the fixture's exposed top plane (the
          fixture's ``support_surfaces`` row, else its AABB top), so it sits
          under the rim; and
      (3) the contact partners link the two, so a prop that is merely under
          an overhead fixture's box is not reported.
    Callers then drop props an init_decl licenses; the validator uses
    :func:`schema_init_licensed`. Whether a prop is inside the
    workspace region cannot be judged here, since region extents are not in
    the snapshot; to add it, record workspace_bounds in episode_export and
    compare here."""
    rows = (snap or {}).get("props") or {}
    tops = {}
    for r in (snap or {}).get("support_surfaces") or []:
        if isinstance(r, dict) and r.get("z") is not None:
            tops[str(r.get("name"))] = float(r["z"])
    fixtures = [(n, r) for n, r in rows.items()
                if (r or {}).get("welded") and (r or {}).get("aabb")]
    out = []
    for n, r in rows.items():
        r = r or {}
        if r.get("welded") or not r.get("aabb"):
            continue
        (px0, py0, pz), (px1, py1, pz1) = r["aabb"]
        cx, cy = (float(px0) + float(px1)) / 2, (float(py0) + float(py1)) / 2
        parts = [str(t).lower() for t in
                 ((r.get("contacts") or {}).get("partners") or [])]
        for fn, fr in fixtures:
            (fx0, fy0, fz), (fx1, fy1, fz1) = fr["aabb"]
            plane = tops.get(fn, float(fz1))
            fparts = [str(t).lower() for t in
                      ((fr.get("contacts") or {}).get("partners") or [])]
            linked = (any(t.startswith(fn.lower()) for t in parts)
                      or any(t.startswith(n.lower()) for t in fparts))
            if not (float(fx0) <= cx <= float(fx1)
                    and float(fy0) <= cy <= float(fy1)
                    and float(pz1) < plane and linked):
                continue
            pos = [round(float(v), 3) for v in (r.get("pos") or [])]
            out.append((n, (
                f"{n} staged inside the {fn} cavity at t0 (pos {pos}, "
                f"aabb top {float(pz1):.3f} below {fn} exposed plane "
                f"{plane:.3f}, cavity XY [{float(fx0):.2f}..{float(fx1):.2f}]"
                f"x[{float(fy0):.2f}..{float(fy1):.2f}]) — initial staging "
                f"must draw from the bound workspace; if intended, license "
                f"it with an init_decl naming {n}")))
            break
    return out


def schema_init_licensed(prop: str, task_plan_schema: dict) -> bool:
    """True when an ``init_decls`` entry (a dict with a ``kind``) names ``prop``
    anywhere in its params.

    Reads ``init_decls`` from the schema's top level or its ``metadata``.
    Only real entries count, so a mention elsewhere in the schema does not
    license the prop."""
    def _names(v):
        if isinstance(v, str):
            yield v
        elif isinstance(v, dict):
            for x in v.values():
                yield from _names(x)
        elif isinstance(v, (list, tuple)):
            for x in v:
                yield from _names(x)
    schema = task_plan_schema or {}
    decls = (schema.get("init_decls")
             or (schema.get("metadata") or {}).get("init_decls") or [])
    for decl in decls:
        if not (isinstance(decl, dict) and decl.get("kind")):
            continue
        if any(str(t) == str(prop) for t in _names(decl.get("params") or {})):
            return True
    return False
