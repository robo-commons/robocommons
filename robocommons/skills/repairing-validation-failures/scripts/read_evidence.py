#!/usr/bin/env python3
"""Read validation evidence without confusing stable rest with task meaning.

Usage: python read_evidence.py <evidence_path | privileged-state.json> [--phase goal]
Prints initial/goal props, predicate observations, probes and seed captures.
Unknown values remain null. The linked JSON remains the full evidence record.
"""
import argparse
import json
import math
from pathlib import Path


def _json(value):
    return json.dumps(value, ensure_ascii=False, separators=(",", ":"))


def _pick(record, names):
    return {key: record[key] for key in names if key in record}


def _prop_lines(name, prop, owners, base, *, pose_only=False):
    lines = [f"{name}: " + _json(_pick(prop, (
        "body_id", "pos", "quat", "aabb", "welded")))]
    if pose_only:
        return lines
    # tilt_deg is a stability diagnostic, not an identified semantic up axis.
    facts = _pick(prop, ("on_intended_support", "stably_settled", "stability_facts",
                        "placement_flags", "collision_speed", "observations",
                        "joint_state", "joint_state_unit"))
    facts["stable_pose_tilt_deg"] = prop.get("tilt_deg")
    facts["tilt_reference"] = prop.get("tilt_reference", "not recorded")
    lines.append("    facts=" + _json(facts))
    if prop.get("tilt_reference_quats_wxyz"):
        lines.append("    tilt_reference_quats_wxyz=" + _json(prop["tilt_reference_quats_wxyz"]))
    pos = prop.get("pos")
    if base is not None and pos is not None and len(base) == len(pos):
        lines.append(f"    distance_to_base_m={math.dist(base, pos):.4f} (not an IK result)")
    contacts = prop.get("contacts")
    if isinstance(contacts, dict):
        pairs = [{**pair, "task_prop": owners.get(pair.get("geom_id"))}
                 for pair in contacts.get("pairs") or []]
        lines.append("    contacts=" + _json({**contacts, "pairs": pairs}))
    else:
        lines.append("    contacts=null")
    for key in ("cavity", "cavity_history"):
        if prop.get(key) is not None:
            lines.append(f"    {key}=" + _json(prop[key]))
    return lines


def _capture(label, props, base, *, pose_only=False):
    if not isinstance(props, dict):
        return [f"-- {label}: null (capture unavailable)"]
    owners = {gid: name for name, prop in props.items() if isinstance(prop, dict)
              for gid in prop.get("geom_ids") or ()}
    lines = [f"-- {label} ({len(props)} props)"]
    for name, prop in props.items():
        lines.extend(_prop_lines(name, prop, owners, base, pose_only=pose_only)
                     if isinstance(prop, dict) else [f"{name}: null (capture unavailable)"])
    return lines


def _robot_lines(robot):
    lines = ["robot=" + _json(_pick(robot, (
        "base_pos", "mount_pose", "reach_m", "reachability_mode", "reach_scope",
        "infeasible", "contacts", "static_clearance", "workspaces", "articulation_transition")))]
    for item in robot.get("interactables") or []:
        points = item.get("points") or [item.get("centroid") or {}]
        lines.append("    reach=" + _json(_pick(item, ("name", "body", "feasible"))))
        for point in points:
            summary = _pick(point, ("name", "pos", "source", "frame", "query", "applicable",
                                   "ik_feasible", "reason", "error"))
            summary["diagnostics"] = _pick(point.get("diagnostics") or {}, (
                "termination", "best_residual_m", "tolerance_m", "collision_checked",
                "orientation_checked", "at_joint_limit"))
            lines.append("        " + _json(summary))
    return lines


def digest(path: Path, phase: str | None = None) -> str:
    state = path / "privileged-state.json" if path.is_dir() else path
    try:
        record = json.loads(state.read_text())
    except (OSError, json.JSONDecodeError) as exc:
        raise SystemExit(f"read_evidence: cannot read {state}: {exc}") from exc
    if not isinstance(record, dict):
        raise SystemExit(f"read_evidence: {state} expected a phase mapping")
    if phase is not None and phase not in record:
        raise SystemExit(f"read_evidence: unknown phase {phase!r}; choose from {list(record)}")
    out = [f"evidence: {state}",
           "Scope: measured mechanics; stable_pose_tilt is NOT semantic upright/flat. "
           "Contacts are touching pairs, not proof of intended support or containment."]
    for name, block in record.items():
        if (phase is not None and name != phase) or not isinstance(block, dict):
            continue
        out.append(f"== {name} " + _json(_pick(block, (
            "ok", "phase", "_probe_id", "_elapsed_s", "success_at_initial",
            "success_at_goal", "success_at_t0", "success_at_tN", "ever_satisfied"))))
        for key in ("error", "error_kind", "capture_errors", "render_state_error",
                    "joint_state_error", "settle_error", "failed_conditions",
                    "check_observations", "raw_check_detail", "workspace_binding"):
            if key in block:
                out.append(f"{key}=" + _json(block[key]))
        robot = block.get("robot") or {}
        base = robot.get("base_pos")
        for key in ("props", "props_at_initial", "props_at_goal"):
            if key in block:
                out.extend(_capture(f"{name}.{key}", block[key], base))
        if robot:
            out.extend(_robot_lines(robot))
        for key in ("goal_hold", "scramble_probe", "invariance_probe"):
            probe = block.get(key)
            if isinstance(probe, dict):
                # Print status only; these can embed whole native states, which stay in the JSON.
                out.append(f"{key}=" + _json(_pick(probe, (
                    "ok", "ran", "error", "reason", "required_duration_s", "samples",
                    "sim_duration_s", "max_task_displacement_m", "motion_tolerance_m",
                    "success", "success_before", "success_after", "results", "skipped"))))
                if isinstance(probe.get("initial"), dict):
                    out.append(f"{key}.initial=" + _json(_pick(probe["initial"], (
                        "ok", "error", "reason", "max_task_displacement_m", "motion_tolerance_m"))))
        seeds = block.get("seed_probe")
        if isinstance(seeds, dict):
            out.append("seed_probe=" + _json({k: v for k, v in seeds.items() if k not in {"captures", "physical_states"}}))
            for capture, props in (seeds.get("captures") or {}).items():
                out.extend(_capture(f"{name}.seed_probe.captures.{capture}", props, None, pose_only=True))
            for capture, physical in (seeds.get("physical_states") or {}).items():
                out.append(f"{name}.seed_probe.physical_states.{capture}=" + _json(_pick(physical, (
                    "capture_errors", "workspace_binding", "success_at_t0", "subgoal_at_t0"))))
                if capture not in (seeds.get("captures") or {}):
                    out.extend(_capture(f"{name}.seed_probe.physical_states.{capture}.props",
                                        physical.get("props"), None, pose_only=True))
    return "\n".join(out)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("path", type=Path)
    parser.add_argument("--phase", help="Restrict output to one recorded phase, e.g. goal")
    args = parser.parse_args()
    print(digest(args.path, args.phase))
