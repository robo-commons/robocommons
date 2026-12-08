"""Position-only reach checks: can the robot's IK reach each prop and bound part?

Each target is one world point, measured with the framework's ``ik_feasible``
or ``control.ik_position_feasible``: a free prop's subtree mass centroid
(:func:`measure_centroid_reach`) or the moving geom of a bound joint
(:func:`measure_joint_reach`). :func:`observation_reach_scope` decides which
centroids validation may skip, and :func:`mechanical_reach_failures` turns
the measurements into failure tokens.
"""
from __future__ import annotations

import numpy as np


def centroid_position(model, data, body_id: int):
    """World position of ``body_id``'s subtree mass centroid (``data.subtree_com``).

    Runs ``mj_kinematics`` and ``mj_comPos`` on ``data``. Raises ValueError for
    the world body, a massless subtree or a non-finite result; the body origin
    is never substituted.
    """
    import mujoco

    if not 0 < int(body_id) < model.nbody or model.body_subtreemass[body_id] <= 0:
        raise ValueError("Asset has no measurable native subtree mass centroid")
    mujoco.mj_kinematics(model, data)
    mujoco.mj_comPos(model, data)
    point = np.array(data.subtree_com[body_id], dtype=float, copy=True)
    if not np.all(np.isfinite(point)):
        raise ValueError("Non-finite native centroid")
    return point


def measure_centroid_reach(env, model, data, robot_body: int, asset_body: int, *, descriptor=None):
    """Position-IK reach from ``robot_body`` to ``asset_body``'s mass centroid.

    Returns the :func:`_measure_position_reach` dict plus ``name``, ``source``,
    ``body_id`` and ``body_origin``. A body without a free joint (a fixture or
    articulated part) is not measured: the result has ``applicable=False`` and
    ``ik_feasible=None``.
    """
    from robocommons.core.control import _free_qpos_adr

    # Same test as MeasuredProp.is_welded: a body with no free joint is not a
    # resampleable prop.
    if 0 < asset_body < model.nbody and _free_qpos_adr(model, asset_body) is None:
        return {"applicable": False, "ik_feasible": None,
                "body_id": int(asset_body), "source": "mujoco.root_joint_type",
                "reason": "Fixture/non-sampleable root; assess access in outer review"}
    result = _measure_position_reach(env, model, data, robot_body,
                                    lambda: centroid_position(model, data, asset_body),
                                    descriptor=descriptor)
    return {**result, "name": "centroid", "source": "mujoco.subtree_com",
            "body_id": int(asset_body),
            "body_origin": np.asarray(data.xpos[asset_body]).tolist()
                           if 0 < asset_body < model.nbody else None}


def measure_position_reach(env, model, data, robot_body, point, *, descriptor=None):
    """Position-IK reach from ``robot_body`` to world ``point`` (m), with the validation solver.

    Does not judge whether ``point`` is a valid task target; that is the job of
    :func:`measure_centroid_reach` and :func:`joint_target`.
    """
    return _measure_position_reach(env, model, data, robot_body, lambda: point,
                                   descriptor=descriptor)


def _measure_position_reach(env, model, data, robot_body, point_reader, *, descriptor=None):
    """Run position IK to ``point_reader()`` and restore the simulation state.

    Uses ``descriptor.ik_feasible(env, point)`` (the env's ``_native_env`` if it
    has one; ``descriptor`` defaults to the active framework) when it exists,
    else ``control.ik_position_feasible`` with a 5 mm tolerance. A solver that
    returns None or raises leaves ``ik_feasible`` None, and no looser fallback
    is tried. Returns a dict with ``ik_feasible`` (True, False or None),
    ``pos``, ``solver``, ``reason`` unless True, and ``elapsed_s``. The
    integration state is saved before and restored after, then ``mj_forward``.
    """
    import mujoco
    import time
    from robocommons.core.control import ik_position_feasible
    from robocommons.core.framework import active_framework

    solver = getattr(descriptor if descriptor is not None else active_framework(),
                     "ik_feasible", None)
    started = time.monotonic()
    implementation = solver if callable(solver) else ik_position_feasible
    result = {"frame": "world", "query": "position_only",
              "solver": "descriptor.ik_feasible" if callable(solver)
                        else "mujoco.chain_tip_position_ik",
              "solver_entrypoint": f"{getattr(implementation, '__module__', type(implementation).__module__)}."
                                   f"{getattr(implementation, '__qualname__', type(implementation).__qualname__)}",
              "scope": "Finite position-IK search from this robot configuration; "
                       "not oriented TCP, grasp/contact, collision-free path or semantic binding proof.",
              "applicable": True, "ik_feasible": None}
    spec = mujoco.mjtState.mjSTATE_INTEGRATION
    saved = np.empty(mujoco.mj_stateSize(model, spec))
    mujoco.mj_getState(model, data, saved, spec)
    try:
        point = np.asarray(point_reader(), dtype=float).reshape(3)
        if not np.all(np.isfinite(point)):
            raise ValueError("Non-finite position IK target")
        result["pos"] = point.tolist()
        diagnostics = {}
        if callable(solver):
            import inspect
            try:
                supports_diagnostics = "diagnostics" in inspect.signature(solver).parameters
            except (TypeError, ValueError):
                supports_diagnostics = False
            answer = solver(getattr(env, "_native_env", env), point,
                            **({"diagnostics": diagnostics} if supports_diagnostics else {}))
        else:
            answer = ik_position_feasible(model, data, robot_body, point, tol=5e-3,
                                          diagnostics=diagnostics)
        if diagnostics:
            result["diagnostics"] = diagnostics
        if answer is not None and not isinstance(answer, (bool, np.bool_)):
            raise TypeError("Position IK must return bool or None")
        result["ik_feasible"] = None if answer is None else bool(answer)
        if answer is None:
            result["reason"] = "Position IK did not establish a result"
        elif not answer:
            result["reason"] = "No position-IK solution found for the tested target/configuration; not global impossibility"
    except Exception as exc:
        result["reason"] = f"{type(exc).__name__}: {exc}"
    finally:
        mujoco.mj_setState(model, data, saved, spec)
        mujoco.mj_forward(model, data)
        result["elapsed_s"] = round(time.monotonic() - started, 6)
    return result


def joint_target(model, data, asset_body, selector):
    """World position of the moving geom that ``selector`` names on ``asset_body``.

    ``selector`` has one key: ``semantic_geom_name`` (a geom in the asset's
    subtree) or ``affordance_name`` (a hinge or slide joint, accepted only when
    the joint's body subtree has exactly one collision geom). The geom must
    have a hinge or slide joint between it and the asset root.

    Returns a dict with ``pos``, ``geom_id``, ``joint_ids``, ``scope_body_id``
    and ``geom_name``. ``applicable`` is False for a rigid asset, a geom that
    does not move, or an ``affordance_name`` that is not a joint. Other errors
    return no ``pos`` and a ``reason``.
    """
    import mujoco
    from robocommons.core.control import _subtree_body_ids, body_geom_ids

    label = next(iter(selector.values()), "unspecified")
    result = {"name": str(label), "selector": dict(selector), "applicable": True,
              "ik_feasible": None, "source": "mujoco.geom_xpos"}
    try:
        if not 0 < int(asset_body) < model.nbody:
            raise ValueError("Expected an asset body, not the world")
        if len(selector) != 1:
            raise ValueError("Expected one exact native joint or geom selector")
        subtree = set(_subtree_body_ids(model, int(asset_body)))
        hinges = {int(mujoco.mjtJoint.mjJNT_HINGE), int(mujoco.mjtJoint.mjJNT_SLIDE)}
        if not any(int(model.jnt_bodyid[j]) in subtree and int(model.jnt_type[j]) in hinges
                   for j in range(model.njnt)):
            return {**result, "applicable": False,
                    "reason": "Rigid asset; part semantics remain outer-loop evidence"}
        if "semantic_geom_name" in selector:
            gid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, str(label))
            if gid < 0 or int(model.geom_bodyid[gid]) not in subtree:
                raise ValueError("Selected geom does not belong to the asset")
        elif "affordance_name" in selector:
            jid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, str(label))
            if jid < 0:
                return {**result, "applicable": False,
                        "reason": "Not a native joint selector; outer-loop evidence only"}
            owner = int(model.jnt_bodyid[jid])
            if owner not in subtree or int(model.jnt_type[jid]) not in hinges:
                raise ValueError("Selected joint is not an asset hinge/slide")
            geoms = [g for g in body_geom_ids(model, owner)
                     if model.geom_contype[g] or model.geom_conaffinity[g]]
            if len(geoms) != 1:
                raise ValueError("Joint geometry is ambiguous; bind one exact native geom")
            gid = geoms[0]
        else:
            raise ValueError("Unsupported native selector")
        owner = int(model.geom_bodyid[gid])
        joints = []
        while owner in subtree:
            adr, num = int(model.body_jntadr[owner]), int(model.body_jntnum[owner])
            joints.extend(j for j in range(adr, adr + num)
                          if int(model.jnt_type[j]) in hinges)
            owner = int(model.body_parentid[owner])
        if not joints:
            return {**result, "applicable": False,
                    "reason": "Geom has no native hinge/slide ancestry; outer-loop evidence only"}
        mujoco.mj_kinematics(model, data)
        return {**result, "pos": data.geom_xpos[gid].tolist(),
                "geom_id": int(gid), "joint_ids": joints,
                "scope_body_id": int(model.geom_bodyid[gid]),
                "geom_name": mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_GEOM, gid)}
    except Exception as exc:
        return {**result, "reason": f"{type(exc).__name__}: {exc}"}


def measure_joint_reach(env, model, data, robot_body, asset_body, selector, *, required=False):
    """Position-IK reach to the part :func:`joint_target` resolves.

    The robot stance search measures the same point. With ``required=True``, an
    unresolved part is reported applicable with ``ik_feasible=None`` instead
    of being skipped.
    """
    target = joint_target(model, data, asset_body, selector)
    if required:
        target = {**target, "required_interaction": True}
        if target.get("applicable") is False:
            return {**target, "applicable": True, "ik_feasible": None,
                    "reason": "Required part target is unverified: " + str(target.get("reason") or "native selector unresolved")}
    if "pos" not in target or target.get("applicable") is False:
        return target
    return {**target, **measure_position_reach(
        env, model, data, robot_body, target["pos"])}


def _unchanged_native_evidence(before, after=None):
    """Check that a body and its joints did not move between two snapshots.

    A snapshot has ``pos``, ``quat``, ``body_id`` and ``joints`` (name to
    ``{type, unit, value}``). With ``after`` None, returns a pending record.
    Otherwise raises ValueError if the body moved more than 2 mm or 1 degree,
    or a joint more than 1e-3 rad or m, and returns the deltas. Also raises on
    a malformed snapshot. Reads the snapshots only.
    """
    def pose(state):
        p = np.asarray(state["pos"], dtype=float).reshape(3)
        q = np.asarray(state["quat"], dtype=float).reshape(4)
        joints = state["joints"]
        if (not np.isfinite(p).all() or not np.isfinite(q).all()
                or np.linalg.norm(q) < 1e-12 or not isinstance(joints, dict)):
            raise ValueError("Native pose/joint census missing or non-finite")
        for name, joint in joints.items():
            if (joint.get("type") not in {"hinge", "slide"}
                    or joint.get("unit") != ("rad" if joint["type"] == "hinge" else "m")
                    or not np.isfinite(joint["value"])):
                raise ValueError(f"Native joint {name!r} is unverified")
        return p, q / np.linalg.norm(q), joints

    p0, q0, joints0 = pose(before)
    evidence = {"endpoint_unchanged": None,
                "pending": "Same-episode goal pose and joint comparison"}
    if after is None:
        return evidence
    p1, q1, joints1 = pose(after)
    if after.get("body_id") != before["body_id"] or joints0.keys() != joints1.keys():
        raise ValueError("Goal native identity/joint census differs or is missing")
    position_delta = float(np.linalg.norm(p1 - p0))
    angle_delta = float(np.degrees(2 * np.arccos(np.clip(abs(np.dot(q0, q1)), 0, 1))))
    # Fixed measurement precision, not a tolerance the task author can change.
    if position_delta > .002 or angle_delta > 1.0:
        raise ValueError(f"Body moved {position_delta:.6f} m / {angle_delta:.4f} degrees")
    for name, old in joints0.items():
        new = joints1[name]
        if (old["type"] != new["type"] or old["unit"] != new["unit"]
                or abs(old["value"] - new["value"]) > 1e-3):
            raise ValueError(f"Native joint {name!r} changed")
    return {"endpoint_unchanged": True, "pending": None,
            "position_delta_m": position_delta, "angle_delta_deg": angle_delta,
            "joints_checked": list(joints0)}


def observation_reach_scope(schema, probe, *, at_goal=False):
    """Decide which props' centroid reach checks validation may skip.

    Returns ``(exclusions, obligations)``. ``exclusions`` maps a prop name to
    the evidence for skipping its centroid check. Candidates are a scene
    fixture or task prop that only has to stay put (an ``unchanged`` invariant,
    ``interaction_required`` false, and no action on any of its names), and
    ambient bodies no task row references, once every declared asset resolves
    to a native body. ``obligations`` maps a key to a message for a
    declaration that blocks a skip and has to be fixed.

    With ``at_goal=False`` an exclusion is provisional. With ``at_goal=True`` it
    holds only if the body's pose and every hinge/slide joint are unchanged
    from ``props_at_initial`` to ``props_at_goal`` in ``probe``. Observation-only
    joint rows are also recorded on ``probe["robot"]["joint_observation_scope"]``.
    Only centroid checks are skipped; part targets are always measured.
    """
    from robocommons.validation.checks_static import (
        _goal_rows,
        _interaction_prop,
        _is_articulated_goal,
        _is_interaction_witness,
    )

    schema = schema or {}
    initial = probe.get("props_at_initial" if at_goal else "props") or {}
    goal = probe.get("props_at_goal") or {}
    rows = _goal_rows(schema)
    invariants = [row for row in schema.get("invariant_predicates", ())
                  if isinstance(row, dict)]
    measured_rows = (probe.get("robot") or {}).get("interactables") or ()
    measured = {row.get("name"): row for row in measured_rows}
    exclusions, obligations, candidates = {}, {}, {}

    def strings(value):
        if isinstance(value, str):
            return {value.removeprefix("self.")}
        if isinstance(value, (list, tuple, dict)):
            return set().union(*(strings(v) for v in (
                value.values() if isinstance(value, dict) else value)))
        return set()

    def refs(row):
        return strings(row.get("references", ())) | strings(row.get("params", {}))

    def native_identity(name):
        state, row = initial.get(name) or {}, measured.get(name) or {}
        bid = state.get("body_id")
        return (bid if isinstance(bid, int) and bid > 0
                and bid == (row.get("centroid") or {}).get("body_id") else None)

    def joint_value(state, joint):
        raw = (state.get("joints") or {}).get(joint) or {}
        value = raw.get("value")
        if (raw.get("type") not in {"hinge", "slide"}
                or raw.get("unit") != ("rad" if raw["type"] == "hinge" else "m")
                or not isinstance(value, (int, float)) or isinstance(value, bool)
                or not np.isfinite(value)):
            raise ValueError(f"Native joint {joint!r} has missing/non-finite type, unit or value evidence")
        return raw

    observed, invalid_owners = {}, set()
    for index, row in enumerate(rows + invariants):
        params = row.get("params") or {}
        if params.get("interaction_required") is not False or not _is_articulated_goal(row):
            continue
        name = _interaction_prop(params)
        selectors = [params[key] for key in ("joint", "joint_name", "affordance_name") if key in params]
        label = str(row.get("name") or row.get("kind") or "articulation")
        key = f"{name or 'unbound'}:{label}[{index}]"
        try:
            if (not selectors or any(not isinstance(value, str) or not value.strip() for value in selectors)
                    or len(set(selectors)) != 1):
                raise ValueError("Missing, invalid or conflicting exact native joint selector aliases")
            joint = selectors[0]
            key += f":{joint}"
            bid = native_identity(name)
            if bid is None:
                raise ValueError(
                    f"Native observation owner {name!r} has unverified identity: "
                    f"snapshot body_id={(initial.get(name) or {}).get('body_id')!r}, "
                    f"reach census body_id={((measured.get(name) or {}).get('centroid') or {}).get('body_id')!r}; "
                    "expected matching positive native body IDs")
            before = joint_value(initial[name], joint)
            evidence = {"body_id": bid, "joint": joint, "predicate": label,
                        "source": "native_snapshot+schema_scope", "unit": before["unit"],
                        "initial_value": before["value"], "endpoint_unchanged": None,
                        "pending": "Same-episode goal joint comparison"}
            observed[key] = evidence
            if at_goal:
                after_state = goal.get(name) or {}
                if after_state.get("body_id") != bid:
                    raise ValueError("Goal native observation owner identity differs or is missing")
                after = joint_value(after_state, joint)
                if (after["type"], after["unit"]) != (before["type"], before["unit"]):
                    raise ValueError(f"Native joint {joint!r} type/unit changed")
                delta = abs(after["value"] - before["value"])
                evidence.update(goal_value=after["value"], delta=delta,
                                endpoint_unchanged=delta <= 1e-3, pending=None)
                if delta > 1e-3:
                    raise ValueError(f"Native joint {joint!r} changed from {before['value']} "
                                     f"to {after['value']} {before['unit']} (delta {delta:.6g})")
        except (KeyError, TypeError, ValueError, AttributeError) as exc:
            invalid_owners.add(name)
            reason = (
                "Missing or conflicting predicate owner: set params.prop, params.articulated, "
                "or params.object consistently; references alone does not bind an owner"
                if name is None else str(exc))
            obligations[key] = (
                f"Observation-only predicate {label!r}: {reason}. "
                "Bind the predicate owner and exact native joint to the recorded native evidence; "
                "if actuation is needed, declare interaction_required=true and its exact native part target.")
    robot = probe.get("robot")
    if isinstance(robot, dict) and (observed or "joint_observation_scope" in robot):
        robot["joint_observation_scope"] = observed

    # Ambient bodies may be skipped only once every declared asset and
    # reference resolves. Protect native body ids, not just names, so a task
    # object with a duplicate name is never taken for an ambient obstacle.
    assets = schema.get("assets") or ()
    complete, protected, known = bool(assets), set(), set()
    for asset in assets:
        if not isinstance(asset, dict):
            complete = False
            continue
        name, props = asset.get("handle_name"), asset.get("properties") or {}
        bid = native_identity(name)
        if (bid is None or asset.get("count", 1) != 1
                or (props.get("body") and measured[name].get("body") != props["body"])):
            complete = False
        else:
            protected.add(bid)
            known.update(value for value in (name, asset.get("cls"), measured[name].get("body")) if value)
            for joint in (initial[name].get("joints") or {}).values():
                known.update(joint.get("moves") or ())
        aliases = {name, asset.get("cls"), props.get("body")} - {None}
        related = [row for row in rows + invariants if refs(row) & aliases]
        if (bid is None or name in invalid_owners or asset.get("role") != "fixture"
                or props.get("scene_fixture") is not True or not props.get("body")
                or measured[name].get("body") != props["body"]
                or asset.get("count", 1) != 1 or not related):
            continue
        if (any((row.get("params") or {}).get("interaction_required") is not False
                or _is_interaction_witness(row)
                or (row.get("kind") not in {"unchanged", "in_place"}
                    and not _is_articulated_goal(row)) for row in related)
                or not any(row.get("kind") == "unchanged" and refs(row) & aliases for row in invariants)):
            continue
        candidates[name] = "Observation-only scene fixture; no required action target"
    declared_refs = set().union(*(strings(row.get("references", ())) for row in rows + invariants))
    # Unlisted runtime object references in params remain task-relevant, too.
    param_refs = declared_refs | set().union(*(strings(row.get("params", {})) for row in rows + invariants))
    for name, row in measured.items():
        if (name in param_refs or row.get("body") in param_refs or row.get("joint_targets")):
            bid = native_identity(name)
            if bid is None:
                complete = False
            else:
                protected.add(bid)
    if complete and declared_refs <= known:
        for name, row in measured.items():
            bid = native_identity(name)
            if bid is not None and bid not in protected and row.get("body"):
                candidates[name] = "Ambient scene obstacle outside the resolved task asset subset"

    # A declared prop is skipped only with an explicit unchanged invariant,
    # every name of its native body resolved, and no action on any of them.
    # interaction_required=false alone is not enough.
    for asset in assets:
        if not isinstance(asset, dict) or asset.get("role") != "prop":
            continue
        name = asset.get("handle_name")
        unchanged = [row for row in invariants
                     if row.get("kind") == "unchanged"
                     and (row.get("params") or {}).get("interaction_required") is False
                     and _interaction_prop(row.get("params") or {}) == name]
        if not unchanged:
            continue
        bid, props = native_identity(name), asset.get("properties") or {}
        body = (measured.get(name) or {}).get("body")
        if (bid is None or not body or name in invalid_owners
                or asset.get("count", 1) != 1
                or (props.get("body") and props["body"] != body)):
            obligations[name] = "Observation-only prop has unresolved native identity or binding"
            continue
        aliases = {name, body}
        body_rows = [row for row in measured_rows
                     if (row.get("centroid") or {}).get("body_id") == bid
                     or row.get("body") == body]
        aliases.update(row.get("name") for row in body_rows if row.get("name"))
        for other in assets:
            if not isinstance(other, dict):
                continue
            other_name, other_props = other.get("handle_name"), other.get("properties") or {}
            if (other_name in aliases or native_identity(other_name) == bid
                    or other_props.get("body") == body):
                aliases.update(value for value in (
                    other_name, other.get("cls"), other_props.get("body")) if value)
        related = [row for row in rows + invariants if refs(row) & aliases]
        if (any(row.get("joint_targets") for row in body_rows)
                or any(row.get("kind") not in {"unchanged", "in_place"}
                       or (row.get("params") or {}).get("interaction_required") is not False
                       or _is_interaction_witness(row) for row in related)):
            obligations[name] = (
                "Observation-only prop conflicts with a required task or native part target "
                "through one of its body aliases; retain its reach requirement")
            continue
        candidates[name] = "Observation-only task prop; explicit unchanged invariant, no action target"

    for name, reason in candidates.items():
        try:
            evidence = _unchanged_native_evidence(initial[name], goal[name] if at_goal else None)
            exclusions[name] = {"source": "native_snapshot+schema_scope", "reason": reason,
                                "body_id": native_identity(name), "body": measured[name]["body"], **evidence}
        except (KeyError, TypeError, ValueError, AttributeError) as exc:
            # A moved or unreadable body is not skipped. For an observation-only
            # candidate that is an error, even if its centroid is reachable.
            if reason.startswith("Observation-only"):
                obligations[name] = str(exc)
            elif str(exc).startswith("Native joint") and str(exc).endswith("changed"):
                obligations[name] = (
                    f"{exc}; an ambient articulation moved. Declare its task role and "
                    "exact native part reach target before excluding its centroid.")
            # Otherwise an ambient body that moved just keeps its normal reach
            # check; scenery is not required to stay still.
    return exclusions, obligations


def mechanical_reach_failures(rows, *, centroid_exclusions=()):
    """Sorted failure tokens ``"<tag>:<prop>:<point>"`` for measured points not reached.

    Tags are ``infeasible`` or ``unverified_centroid`` for a centroid and
    ``infeasible_joint`` or ``unverified_joint`` for a part. Points with
    ``applicable=False`` and centroids of props in ``centroid_exclusions`` are
    skipped. Empty ``rows`` gives ``["unverified_centroid:census:centroid"]``.
    """
    if not rows:
        return ["unverified_centroid:census:centroid"]
    failures = []
    for row in rows or []:
        points = [("centroid", row.get("centroid") or {}),
                  *(("joint", p) for p in row.get("joint_targets", []))]
        for kind, point in points:
            if kind == "centroid" and row.get("name") in centroid_exclusions:
                continue  # Skipped by observation_reach_scope; not an IK pass.
            if point.get("applicable") is False:
                continue  # Known exclusion, not an IK pass.
            verdict = point.get("ik_feasible")
            if verdict is not True:
                tag = ("infeasible" if verdict is False else "unverified_centroid") if kind == "centroid" else (
                    "infeasible_joint" if verdict is False else "unverified_joint")
                name = "centroid" if kind == "centroid" else point.get("name", "unspecified")
                failures.append(f"{tag}:{row['name']}:{name}")
    return sorted(set(failures))


def is_interaction_advisory(condition):
    """True for a probe token that is advisory and never fails mechanical reach.

    Advisory tokens are ``infeasible:<prop>:<part>`` for a part other than
    ``root`` or ``centroid``, and the ``invisible``, ``ungraspable``,
    ``unplaceable``, ``untransportable`` and ``unverified_interaction_part``
    kinds.
    """
    kind, _, detail = str(condition).partition(":")
    if kind == "infeasible":
        _, sep, point = detail.partition(":")
        return bool(sep and point not in {"root", "centroid"})
    return kind in {"invisible", "ungraspable", "unplaceable", "untransportable",
                    "unverified_interaction_part"}
