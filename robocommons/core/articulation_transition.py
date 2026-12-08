"""Check whether moved hinge and slide joints could travel without collisions.

Between a snapshot taken before goal staging and the staged goal, each moved
joint is swept in small steps and MuJoCo's collision detector records
penetrating contacts. This tests configurations along the joint's path. It is
not a motion planner and does not show that the robot can move the joint; it
never moves the robot base or the goal.
"""
from __future__ import annotations

import copy
import math
import time

import numpy as np


def capture_transition_start(model, data):
    """Snapshot qpos and body/mocap poses before goal staging.

    Pass the result as initial to measure_articulation_transition() with the
    same model; it keeps a reference to model, not a copy."""
    import mujoco
    mujoco.mj_kinematics(model, data)
    return {"model": model, "qpos": data.qpos.copy(),
            "body_pos": model.body_pos.copy(), "body_quat": model.body_quat.copy(),
            "mocap_pos": data.mocap_pos.copy(), "mocap_quat": data.mocap_quat.copy()}


def measure_articulation_transition(model, data, initial, robot_body, joint_ids=None,
                                    *, angular_step=math.radians(.5), linear_step=.005,
                                    penetration_tolerance=1e-5, max_samples=1441):
    """Sweep each moved joint from its initial to its goal value and record contacts.

    initial comes from capture_transition_start(); data holds the goal.
    joint_ids defaults to every non-robot hinge or slide whose position
    changed. A joint is swept only if it is a limited hinge or slide, the
    sole joint on its body's chain to the world and in its subtree, on a
    non-mocap body with collision geometry. Any other joint stays
    "unverified" with a reason, rather than being given an assumed path.

    Per joint status: "blocked_configuration" if it penetrates the robot's
    rigid mount or fixed scene geometry; "posture_or_movable_obstruction" if
    it only hits arm links or movable objects, which another posture or
    position may clear; "no_sampled_penetration" otherwise, which is not
    proof of continuous clearance or of task feasibility. Steps are in rad
    for hinges and m for slides.

    Raises ValueError for invalid sampling arguments. Other setup errors
    (contacts disabled, mobile robot base, endpoints with different fixed
    poses) are returned under report["error"]. Works on a copy of data and
    does not modify model or data.
    """
    import mujoco
    from robocommons.core.control import _subtree_body_ids, body_geom_ids

    started = time.monotonic()
    report = {"source": "mujoco.mj_kinematics+ mj_collision", "joints": [],
              "scope": "Sampled native joint travel at one fixed base/setup; not continuous "
                       "clearance, a grasp, robot-driven opening or policy success."}
    if angular_step <= 0 or linear_step <= 0 or penetration_tolerance < 0 or max_samples < 2:
        raise ValueError("Positive sampling steps, nonnegative tolerance and >=2 samples required")
    try:
        if model.opt.disableflags & int(mujoco.mjtDisableBit.mjDSBL_CONTACT):
            raise ValueError("Native contact detection is disabled")
        if initial is None or initial.get("model") is not model:
            raise ValueError("Initial/goal must share the same native model instance")
        for key, current in (("body_pos", model.body_pos), ("body_quat", model.body_quat),
                             ("mocap_pos", data.mocap_pos), ("mocap_quat", data.mocap_quat)):
            if not np.allclose(initial[key], current, atol=1e-8, rtol=0):
                raise ValueError("Setup changed between endpoints: " + key)
        if not 0 < int(robot_body) < model.nbody:
            raise ValueError("Native robot body missing")
        root = int(robot_body)
        while model.body_parentid[root]:
            root = int(model.body_parentid[root])
        robot_bodies = set(_subtree_body_ids(model, root))

        def joints_above(body, stop=0):
            joints = []
            while body != stop:
                adr, num = int(model.body_jntadr[body]), int(model.body_jntnum[body])
                joints.extend(range(adr, adr + num))
                body = int(model.body_parentid[body])
            return joints

        root_joints = joints_above(root)
        if root_joints:
            raise ValueError("Mobile robot root: fixed-base transition not established")
        rigid_robot = {b for b in robot_bodies if not joints_above(b, root)}
        # Mocap bodies can move outside qpos, so they are not fixed scene.
        fixed_scene = {0}
        for b in range(1, model.nbody):
            if (int(model.body_parentid[b]) in fixed_scene
                    and not model.body_jntnum[b] and model.body_mocapid[b] < 0):
                fixed_scene.add(b)
        # copy.copy(MjData) works in both MuJoCo 2.3 and 3.x.
        probe = copy.copy(data)
        report["base_body"] = model.body(root).name
        report["base_position"] = data.xpos[root].tolist()
        if joint_ids is None:
            # Default: every non-robot hinge/slide that actually moved, so no
            # moved fixture is skipped.
            joint_ids = [j for j in range(model.njnt)
                         if model.jnt_type[j] in (mujoco.mjtJoint.mjJNT_HINGE, mujoco.mjtJoint.mjJNT_SLIDE)
                         and model.jnt_bodyid[j] not in robot_bodies
                         and abs(data.qpos[model.jnt_qposadr[j]] -
                                 initial["qpos"][model.jnt_qposadr[j]]) > 1e-8]
        for jid in sorted(set(joint_ids)):
            if not isinstance(jid, (int, np.integer)) or not 0 <= jid < model.njnt:
                raise ValueError("Invalid native joint id")
            row = {"joint": model.joint(jid).name or f"joint_{jid}", "joint_id": int(jid),
                   "status": "unverified", "contacts": []}
            report["joints"].append(row)
            kind, body = int(model.jnt_type[jid]), int(model.jnt_bodyid[jid])
            if kind not in (mujoco.mjtJoint.mjJNT_HINGE, mujoco.mjtJoint.mjJNT_SLIDE):
                row["reason"] = "Not a native hinge/slide"
                continue
            adr = int(model.jnt_qposadr[jid])
            lo, hi = float(initial["qpos"][adr]), float(data.qpos[adr])
            row.update(initial=lo, goal=hi, unit="rad" if kind == mujoco.mjtJoint.mjJNT_HINGE else "m")
            if not math.isfinite(lo + hi):
                row["reason"] = "Nonfinite endpoint"
                continue
            if abs(hi - lo) < 1e-8:
                row.update(status="not_applicable", reason="No measured joint travel")
                continue
            subtree = set(_subtree_body_ids(model, body))
            subtree_joints = {j for b in subtree for j in range(
                int(model.body_jntadr[b]), int(model.body_jntadr[b] + model.body_jntnum[b]))}
            if (joints_above(body) != [jid] or subtree_joints != {jid}
                    or model.body_mocapid[body] >= 0):
                row["reason"] = "Coupled or mobile-root articulation; candidate path needs separate evidence"
                continue
            limits = model.jnt_range[jid]
            row["native_range"] = limits.tolist()
            row["endpoint_limit_excess"] = max(0.0, float(limits[0]) - min(lo, hi),
                                                max(lo, hi) - float(limits[1]))
            # MuJoCo limits are soft and settling may cross them; the measured
            # interval is still checked.
            if (not model.jnt_limited[jid]
                    or (kind == mujoco.mjtJoint.mjJNT_HINGE and
                        max(np.ptp(limits), abs(hi - lo)) >= 2 * math.pi)):
                row["reason"] = "Bounded unique joint travel not established"
                continue
            geoms = body_geom_ids(model, body)
            if not any(model.geom_contype[g] or model.geom_conaffinity[g] for g in geoms):
                row["reason"] = "No native collision geometry"
                continue
            step = angular_step if kind == mujoco.mjtJoint.mjJNT_HINGE else linear_step
            count = min(max_samples, max(2, math.ceil(abs(hi - lo) / step) + 1))
            row.update(samples=count, actual_step=abs(hi - lo) / (count - 1),
                       penetration_tolerance_m=penetration_tolerance)
            hits = {}
            # Sampled grid, not continuous collision detection; refine the
            # step if a clearance guarantee is needed.
            for value in np.linspace(lo, hi, count):
                probe.qpos[adr] = value
                mujoco.mj_kinematics(model, probe)
                mujoco.mj_collision(model, probe)
                for contact in probe.contact:
                    a, b = int(contact.geom1), int(contact.geom2)
                    if a not in geoms:
                        a, b = b, a
                    if a not in geoms or b in geoms or contact.dist >= -penetration_tolerance:
                        continue
                    other = int(model.geom_bodyid[b])
                    category = ("rigid_robot" if other in rigid_robot else
                                "robot_posture" if other in robot_bodies else
                                "fixed_scene" if other in fixed_scene else "movable_scene")
                    hit = {"moving_geom": model.geom(a).name or f"geom_{a}",
                           "other_geom": model.geom(b).name or f"geom_{b}",
                           "other_body": model.body(other).name, "category": category,
                           "joint_value": float(value), "penetration_m": -float(contact.dist)}
                    if (a, b) not in hits or hits[a, b]["penetration_m"] < hit["penetration_m"]:
                        hits[a, b] = hit
            # Report only the deepest contact per category, not every mesh pair.
            strongest = {}
            for hit in hits.values():
                category = hit["category"]
                if category not in strongest or strongest[category]["penetration_m"] < hit["penetration_m"]:
                    strongest[category] = hit
            row["contacts"] = list(strongest.values())
            row["contact_pair_count"] = len(hits)
            row["contact_summary"] = "Deepest measured contact per category, not every mesh pair"
            row["status"] = ("blocked_configuration" if any(h["category"] in
                {"rigid_robot", "fixed_scene"} for h in hits.values()) else
                "posture_or_movable_obstruction" if hits else "no_sampled_penetration")
            probe.qpos[adr] = data.qpos[adr]
    except (ValueError, TypeError, KeyError) as exc:
        report["error"] = str(exc)
    report["elapsed_s"] = round(time.monotonic() - started, 6)
    return report


def transition_failures(report):
    """Return "blocked_transition:<joint>" for each "blocked_configuration" joint.

    Unverified joints are not failures here, but they are not cleared either."""
    return ["blocked_transition:" + row["joint"] for row in (report or {}).get("joints", [])
            if row.get("status") == "blocked_configuration"]
