"""Measured evidence from a validation run, packaged for the authoring model.

:func:`draft_review_evidence` saves a candidate's code, probe results and
snapshots to an evidence directory. :func:`validation_experiment` builds a
size-bounded summary of each phase's measurements that links back to those
files. Both the MCP validate tool (``robocommons.tools.task_tools``) and the
author loop's validator stage use them; :func:`bounded_validation_response`
trims the MCP response to the client's size limit.

Trimming drops whole fields and lists them under ``omissions``: an omitted
field is unknown, not absent or false.
"""
from __future__ import annotations

import json
import tempfile
from pathlib import Path


def _wire_bytes(value):
    # MCP serializes with ensure_ascii=True. Count those bytes, including JSON
    # separators, not Python characters.
    return len(json.dumps(value, ensure_ascii=True, default=str).encode("utf-8"))


def _bound_feedback(value, reference, max_bytes):
    """Drop whole fields from ``value`` until its JSON fits in ``max_bytes``.

    Lower-priority fields go first, larger ones first within a priority. Each
    dropped field is listed under ``omissions`` with ``reference``, the file
    that still holds it (if any); it is never replaced by null or false. Raises
    ValueError if the fields that are never dropped still do not fit.
    """
    if _wire_bytes(value) <= max_bytes:
        return value
    result = json.loads(json.dumps(value, default=str))
    omitted = {}
    result["omissions"] = {
        "reference": reference, "fields": omitted,
        "meaning": ("Linked fields were omitted for transport, not measured absent or false."
                    if reference else "Fields omitted for transport are unavailable; no durable reference exists."),
    }
    candidates = []

    def offer(container, key, path, priority=1):
        if key in container:
            candidates.append((priority, -_wire_bytes(container[key]), container, key, path))

    experiment = result.get("experiment", result)
    prefix = "/experiment" if "experiment" in result else ""
    for i, row in enumerate(experiment.get("measurements", [])):
        path = f"{prefix}/measurements/{i}"
        for prop_key in ("props", "props_at_initial", "props_at_goal"):
            props = row.get(prop_key)
            for name, prop in (props.items() if isinstance(props, dict) else ()):
                if not isinstance(prop, dict):
                    continue
                receipt = prop.get("settle_evidence") or {}
                name = str(name).replace("~", "~0").replace("/", "~1")
                for key in ("previous_settle", "state_scope", "velocity_units", "state_signature"):
                    offer(receipt, key, f"{path}/{prop_key}/{name}/settle_evidence/{key}", -1)
                for key in prop:
                    if key not in {"body", "pos", "quat", "joint_state"}:
                        offer(prop, key, f"{path}/{prop_key}/{name}/{key}", 1)
        receipt = row.get("settle_evidence") or {}
        for key in ("previous_settle", "state_scope", "velocity_units", "state_signature"):
            offer(receipt, key, f"{path}/settle_evidence/{key}", -1)
        for key in row:
            if key not in {"phase", "phase_ok", "reference", "_probe_id", "robot",
                           "success_at_initial", "success_at_goal", "goal_hook_called",
                           "failure_evidence_reused", "original_elapsed_s", "measured_at_epoch",
                           "current_execution_s"}:
                # Prop poses and check results go last, after verbose settle
                # records and secondary diagnostics.
                priority = 2 if key in {"props", "props_at_initial", "props_at_goal",
                                        "failed_conditions", "check_observations", "raw_check_detail"} else 0
                offer(row, key, f"{path}/{key}", priority)
        robot = row.get("robot") or {}
        if row.get("phase") == "phase4_constraints":
            offer(row, "robot", f"{path}/robot", 0)  # a copy of the reset probe's robot block
        for key in ("articulation_transition", "robot_contacts", "static_clearance", "targets",
                    "reach_exclusions", "reach_scope_errors", "joint_observation_scope"):
            offer(robot, key, f"{path}/robot/{key}", 0 if key == "articulation_transition" else 2)
    for i, phase in enumerate(result.get("phases", [])):
        for key in phase:
            # A failed phase's short error is never dropped; long errors and traces can be.
            if key == "error" and phase.get("ok") is False and _wire_bytes(phase[key]) <= 1024:
                continue
            if key not in {"phase", "ok", "error_kind"}:
                offer(phase, key, f"/phases/{i}/{key}", 3 if key == "error" else 0)
    for key in ("scope", "files_sha256", "native_exports", "capture_states", "packet_path"):
        offer(experiment, key, f"{prefix}/{key}", 0)
    for key in result:
        if key not in {"ok", "verdict", "failed_at", "phases", "experiment", "measurements",
                       "omissions", "feedback", "validated_draft", "validated_code_path",
                       "candidate_packet", "candidate_packet_sha256", "code_path", "seed",
                       "code_sha256", "schema_sha256", "execution", "runtime", "failure_focus"}:
            offer(result, key, f"/{key}", 0)
    if "experiment" in result:
        # An earlier trim's omissions list is in the full linked result; drop
        # it first so it does not crowd out the failure it describes.
        offer(experiment, "omissions", "/experiment/omissions", -2)
    # Last resort: drop every measurement row; failure_focus still holds the
    # failed measurements and a link to privileged-state.json.
    if experiment.get("failure_focus"):
        offer(experiment, "measurements", f"{prefix}/measurements", 4)
    # The order depends only on field names and sizes, not on what the
    # evidence means.
    for _, _, container, key, path in sorted(candidates, key=lambda item: item[:2]):
        if _wire_bytes(result) <= max_bytes:
            break
        if key in container and _wire_bytes(container[key]) > _wire_bytes(path) + 8:
            del container[key]
            for parent in list(omitted):
                if parent == path or parent.startswith(path + "/"):
                    del omitted[parent]
            parent, field = path.rsplit("/", 1)
            omitted.setdefault(parent, []).append(field)
    if _wire_bytes(result) > max_bytes:
        raise ValueError("Feedback identity/status alone exceeds the transport budget")
    return result


def bounded_validation_response(response: dict, evidence: dict, *, max_bytes: int = 8000) -> dict:
    """Shrink an MCP result to ``max_bytes``, saving the full result beside the candidate packet.

    8000 bytes stays under the client's ~10k truncation with room for wrapper
    fields. If the full result cannot be saved, ``feedback.complete`` is False.
    """
    if _wire_bytes(response) <= max_bytes:
        return response
    import hashlib

    try:
        packet = Path(evidence["candidate_packet"])
        if not packet.is_file():
            raise OSError("candidate packet is unavailable")
        path = packet.with_name("validation-result.json")
        raw = json.dumps(response, ensure_ascii=True, default=str).encode("utf-8")
        path.write_bytes(raw)
        feedback = {"complete": True, "path": str(path),
                    "sha256": hashlib.sha256(raw).hexdigest()}
    except (KeyError, OSError, TypeError) as exc:
        # The verdict stands, but no file holds the fields trimmed from this
        # response, so the omissions note must say so.
        feedback = {"complete": False, "error": type(exc).__name__,
                    "reason": "Full feedback could not be persisted; omitted fields are unavailable."}
    result = {**response, "feedback": feedback}
    return _bound_feedback(result, feedback.get("path"), max_bytes)


def _settle_summary(receipt, reference):
    """Cut a settle record over 600 bytes to its stability facts and a ``details_reference``."""
    if not reference or not isinstance(receipt, dict) or _wire_bytes(receipt) <= 600:
        return receipt
    return {**{key: receipt[key] for key in (
        'source', 'mode', 'steps', 'sim_duration_s', 'window_steps',
        'window_max_position_delta_m', 'window_max_angle_delta_deg',
        'pre_intervention_qvel_norm', 'post_qvel_norm', 'contact_required',
        'matches_current_integration_state',
    ) if key in receipt}, 'details_reference': reference}



def _reach_observation(point):
    """The scalar fields of one IK reach measurement; arrays stay in the linked file."""
    out = {k: point[k] for k in (
        'name', 'pos', 'frame', 'query', 'source', 'selector', 'geom_name', 'solver',
        'solver_entrypoint', 'applicable', 'ik_feasible', 'reason') if k in point}
    diagnostics = point.get('diagnostics')
    if isinstance(diagnostics, dict):
        out['diagnostics'] = {k: diagnostics[k] for k in (
            'termination', 'best_residual_m', 'final_residual_m', 'iterations',
            'iteration_limit', 'tolerance_m', 'collision_checked', 'orientation_checked')
            if k in diagnostics}
    return out


def _failure_focus(phases, evidence, max_bytes=2600):
    """The first failed phase's key measurements, in at most ``max_bytes`` of JSON.

    Collects the probe error, history probes, goal hold, false checks, reach
    measurements, seed-probe states and props, with props named in the error
    first. It only selects; it does not judge. Observations that do not fit
    are counted in ``omitted_observations``. None if no phase failed or
    nothing was found.
    """
    failed = next((p for p in phases if not p.ok), None)
    if failed is None:
        return None
    phase = failed.phase.value
    probe = failed.raw_probe or {}
    error = str(getattr(failed, 'error', None) or '')
    observations = []

    def add(path, value):
        observations.append({'path': path, 'value': value})

    def scalars(value):
        return {k: v for k, v in value.items()
                if not isinstance(v, dict) and (not isinstance(v, list)
                    or all(not isinstance(x, (dict, list)) for x in v))}

    if probe.get('error') or probe.get('trace'):
        add('/' + phase, {'error': probe.get('error'),
            'trace_tail': str(probe.get('trace') or '')[-1100:]})
    for key in ('invariant_history_probe', 'tool_history_probe'):
        if isinstance(probe.get(key), dict):
            add(f'/{phase}/{key}', scalars(probe[key]))
    validity = probe.get('goal_validity')
    if isinstance(validity, (str, dict)) and validity:
        add(f'/{phase}/goal_validity', validity)
    hold = probe.get('goal_hold')
    # Phase 5 can reject a hold with ok=True (too short, no samples); its
    # error then starts "Goal hold was not verified".
    if isinstance(hold, dict) and (hold.get('ok') is not True
                                  or 'Goal hold was not verified' in error):
        add(f'/{phase}/goal_hold', {k: hold[k] for k in (
            'ok', 'required_duration_s', 'sim_duration_s', 'samples',
            'motion_criterion', 'motion_tolerance_m', 'max_task_displacement_m',
            'geometry_motion', 'max_task_speed') if k in hold})
    checks = probe.get('check_observations')
    if isinstance(checks, dict):
        # A false check is a fact, not proof that the check is required.
        observed_false = {k: v for k, v in checks.items() if v is False}
        if observed_false:
            add(f'/{phase}/check_observations', observed_false)
    # Use the feasibility gate's own reach queries, not every failed IK in the
    # scene: clutter may legitimately be out of reach.
    for i, row in enumerate(probe.get('reach_measurements') or []):
        if not isinstance(row, dict):
            continue
        point = row.get('measurement') or {}
        add(f'/{phase}/reach_measurements/{i}', {
            'condition': row.get('condition'), 'measurement': _reach_observation(point)})
    # Phase 4 audits the state an earlier phase captured; show that phase's props.
    state_phase, state = phase, probe
    if phase == 'phase4_constraints':
        prior = next((p for p in reversed(phases[:phases.index(failed)])
                      if isinstance(p.raw_probe, dict) and 'props' in p.raw_probe), None)
        if prior is not None:
            state_phase, state = prior.phase.value, prior.raw_probe
    def add_props(path, props):
        if not isinstance(props, dict):
            return
        def order(item):
            name, row = item
            mentions = [error.find(str(name))]
            if row.get('body'):
                mentions.append(error.find(str(row['body'])))
            first = min((i for i in mentions if i >= 0), default=len(error))
            return (first, row.get('stably_settled') is not False, str(name))
        for name, row in sorted(((n, r) for n, r in props.items() if isinstance(r, dict)), key=order):
            value = {k: row[k] for k in ('body_id', 'pos', 'quat', 'aabb',
                     'qvel_norm', 'collision_speed', 'tilt_deg', 'stably_settled',
                     'on_intended_support', 'joint_state', 'placement_flags') if k in row}
            cavity = row.get('cavity')
            if isinstance(cavity, dict):
                value['cavity'] = {k: cavity[k] for k in (
                    'center', 'half_extents', 'half_extents_measured', 'yaw',
                    'floor_verified') if k in cavity}
            contacts = row.get('contacts')
            if isinstance(contacts, dict):
                value['contacts'] = {k: contacts[k] for k in ('count', 'min_dist') if k in contacts}
                if isinstance(contacts.get('partners'), list):
                    value['contacts']['partner_sample'] = contacts['partners'][:3]
                    value['contacts']['partner_count'] = len(contacts['partners'])
                pairs = [pair for pair in contacts.get('pairs', [])
                         if isinstance(pair, dict) and isinstance(pair.get('min_dist'), (int, float))]
                if pairs:
                    value['contacts']['closest_pair'] = min(pairs, key=lambda pair: pair['min_dist'])
            escaped = str(name).replace('~', '~0').replace('/', '~1')
            add(f'{path}/{escaped}', value)

    # The seed probe holds a separate state per reset (seeds A, B, A). Report
    # those; the outer probe's props come from a different reset.
    seed_probe = probe.get('seed_probe')
    if isinstance(seed_probe, dict):
        seed_path = f'/{phase}/seed_probe'
        add(seed_path, {k: seed_probe[k] for k in (
            'ran', 'error', 'seeds', 'episode_seed') if k in seed_probe})
        if '_probe_id' in probe:
            add(f'/{phase}/_probe_id', probe['_probe_id'])
        states = seed_probe.get('physical_states')
        container = 'physical_states'
        if not isinstance(states, dict) or not states:
            states, container = seed_probe.get('captures'), 'captures'
        if isinstance(states, dict):
            # Per-seed phase 6 errors start with "Seed <label>:"; list that seed first.
            labels = sorted(states, key=lambda label:
                            not error.startswith(f'Seed {label}:'))
            for label in labels:
                snapshot = states[label]
                if not isinstance(snapshot, dict):
                    continue
                escaped = str(label).replace('~', '~0').replace('/', '~1')
                path = f'{seed_path}/{container}/{escaped}'
                if container == 'physical_states':
                    if error.startswith(f'Seed {label}:'):
                        # Phase 6 keeps the seed's state but not its feasibility
                        # gate's reach_measurements, so pick the reach points the
                        # error names. The scene-wide robot.infeasible summary is
                        # not what failed.
                        robot = snapshot.get('robot')
                        if isinstance(robot, dict):
                            base = {k: robot[k] for k in (
                                'base_pos', 'mount_pose', 'reach_m',
                                'reachability_mode') if k in robot}
                            if base:
                                add(path + '/robot', base)
                            if 'workspace_binding' in snapshot:
                                add(path + '/workspace_binding', snapshot['workspace_binding'])
                            conditions = error.partition(' feasibility checks did not pass: ')[2]
                            conditions = set(conditions.partition(' Actual reach measurements: ')[0].split(', '))
                            for i, row in enumerate(robot.get('interactables') or []):
                                if not isinstance(row, dict):
                                    continue
                                targets = []
                                if 'centroid' in row:
                                    targets.append(('centroid', 'centroid', row['centroid'],
                                                    ('infeasible', 'unverified_centroid')))
                                for field, kinds in (
                                    ('joint_targets', ('infeasible_joint', 'unverified_joint')),
                                    ('points', ('infeasible', 'unverified_centroid')),
                                ):
                                    targets.extend((f'{field}/{j}', point.get('name'), point, kinds)
                                        for j, point in enumerate(row.get(field) or [])
                                        if isinstance(point, dict)
                                        and not (field == 'points' and point.get('name') == 'centroid'))
                                matched = [(suffix, point) for suffix, name, point, kinds in targets
                                    if any(f'{kind}:{row.get("name")}:{name}' in conditions for kind in kinds)]
                                if matched:
                                    row_path = f'{path}/robot/interactables/{i}'
                                    add(row_path, {k: row[k] for k in ('name',) if k in row})
                                    for suffix, point in matched:
                                        add(row_path + '/' + suffix, _reach_observation(point)
                                            if isinstance(point, dict) else point)
                    summary = {k: snapshot[k] for k in (
                        '_probe_id', 'success_at_t0', 'subgoal_at_t0',
                        'asset_inventory') if k in snapshot}
                    if summary:
                        add(path, summary)
                    add_props(path + '/props', snapshot.get('props'))
                else:
                    add_props(path, snapshot)
    # These probes report scalars; keep them all, unknown and advisory values included.
    for key in ('scramble_probe', 'invariance_probe'):
        receipt = probe.get(key)
        if isinstance(receipt, dict):
            add(f'/{phase}/{key}', scalars(receipt))
            if isinstance(receipt.get('stages'), dict):
                add(f'/{phase}/{key}/stages', scalars(receipt['stages']))
    key = 'props_at_goal' if 'props_at_goal' in state else 'props'
    add_props(f'/{state_phase}/{key}', state.get(key))
    if not observations:
        return None
    focus = {'phase': phase, 'reference': evidence.get('privileged_state'),
             'selection': 'Error-named assets and measured failures first; partial observations, not a diagnosis.',
             'observations': [], 'omitted_observations': len(observations)}
    for observation in observations:
        focus['observations'].append(observation)
        focus['omitted_observations'] -= 1
        if _wire_bytes(focus) > max_bytes:
            focus['observations'].pop()
            focus['omitted_observations'] += 1
    return focus


def validation_experiment(outcome, packet_path, evidence):
    """Per-phase measurements of a failed ``outcome``, bounded to 6500 bytes of JSON.

    Each row keeps measured names, values and unknowns and links to its part
    of ``privileged-state.json``; replay and source data stay in the candidate
    packet. Adds :func:`_failure_focus`. None if ``outcome`` passed or no
    phase has a probe.
    """
    if outcome.ok:
        return None
    measurements = []
    phases = outcome.phases or []
    probes = {p.phase.value: p.raw_probe for p in phases if getattr(p, 'raw_probe', None)}
    for phase in phases:
        probe = getattr(phase, 'raw_probe', None) or {}
        if not probe:
            continue
        name = phase.phase.value
        if (name == 'phase2_instantiate' and probe == probes.get('phase3_runtime_reset')):
            # Phase 3 reuses phase 2's probe; draft_review_evidence drops the same copy.
            continue
        robot, export = probe.get('robot') or {}, probe.get('episode_export') or {}
        targets = []
        for row in robot.get('interactables') or []:
            for point in [row.get('centroid') or {}, *(row.get('joint_targets') or [])]:
                if not point or point.get('applicable') is False:
                    continue
                targets.append({'asset': row.get('name'), 'body': row.get('body'),
                                **_reach_observation(point)})
        measured = {key: probe[key] for key in (
            '_probe_id', '_elapsed_s', 'timing', 'settle_steps', 'settle_evidence', 'settle_rejudges',
            'failure_evidence_reused', 'original_elapsed_s', 'measured_at_epoch', 'current_execution_s',
            'workspace_binding',
            'support_surface_z', 'support_surface_xy', 'support_surfaces',
            'success_at_initial', 'success_at_goal', 'goal_hook_called',
            'failed_conditions', 'reach_measurements', 'reach_exclusions',
            'check_observations', 'raw_check_detail',
            'placement_relocations', 'goal_validity', 'goal_hold', 'seed_probe',
            'scramble_probe', 'invariance_probe', 'tool_history_probe', 'invariant_history_probe',
        ) if key in probe}
        for key in ('props', 'props_at_initial', 'props_at_goal'):
            if key in probe:
                if not isinstance(probe[key], dict):
                    measured[key] = probe[key]
                    continue
                measured[key] = {asset: {k: v for k, v in row.items() if k in (
                    'body', 'pos', 'quat', 'aabb', 'welded', 'joint_state',
                    'joint_state_unit', 'qvel_norm', 'collision_speed', 'tilt_deg', 'stably_settled',
                    'stability_facts', 'settle_evidence', 'contacts', 'placement_flags',
                )} if isinstance(row, dict) else row for asset, row in probe[key].items()}
                for asset, row in measured[key].items():
                    if isinstance(row, dict) and 'settle_evidence' in row:
                        escaped = str(asset).replace('~', '~0').replace('/', '~1')
                        reference = (f"{evidence['privileged_state']}#/{name}/{key}/{escaped}/settle_evidence"
                                     if evidence.get('privileged_state') else None)
                        row['settle_evidence'] = _settle_summary(row['settle_evidence'], reference)
        if 'settle_evidence' in measured:
            reference = (f"{evidence['privileged_state']}#/{name}/settle_evidence"
                         if evidence.get('privileged_state') else None)
            measured['settle_evidence'] = _settle_summary(measured['settle_evidence'], reference)
        measured['robot'] = {
            'arm_base_position': robot.get('base_pos'),
            'robot_base_pose': export.get('robot_base_pose'),
            'robot_base_size': export.get('robot_base_size'),
            'robot_base_size_measured': export.get('robot_base_size_measured'),
            'robot_contacts': robot.get('contacts'), 'targets': targets,
            'static_clearance': robot.get('static_clearance'),
            'articulation_transition': robot.get('articulation_transition'),
            **{k: robot[k] for k in ('reach_exclusions', 'reach_scope_errors', 'joint_observation_scope') if k in robot},
        }
        measurements.append({'phase': name, 'phase_ok': phase.ok,
            'reference': f"{evidence['privileged_state']}#/{name}" if evidence.get('privileged_state') else None,
            **measured})
    if not measurements:
        return None
    result = {'measurements': measurements,
            'failure_focus': _failure_focus(phases, evidence),
            **{key: evidence[key] for key in ('seed', 'code_sha256', 'schema_sha256') if key in evidence},
            'packet_path': packet_path or None,
            'capture_states': evidence.get('capture_states'),
            **{key: evidence[key] for key in ('candidate_packet', 'candidate_packet_sha256',
                'code_path', 'native_exports', 'files_sha256', 'execution') if key in evidence},
            'runtime': 'robocommons.core.task_runtime.open_task / restore_task_state',
            'scope': 'Measurements from one candidate, not a repair instruction or global '
                     'impossibility. Compare native initial/goal and intervening operations; '
                     'probe IDs distinguish simulation instances. Positions/distances are '
                     'world metres; point IK is position-only. Other units are named in fields. '
                     'Missing fields/endpoints are unknown, not false. Full probes and replay '
                     'remain linked; no visual or semantic verdict is inferred here.'}
    if isinstance(result.get('execution'), dict):
        # candidate.json has the full execution record; repeating import roots
        # and code/schema digests here would crowd out poses.
        result['execution'] = {key: result['execution'][key] for key in
                               ('identity', 'framework', 'python') if key in result['execution']}
    # Same bound for the author loop's replan and for the MCP tool, which adds
    # its phase errors afterwards. Full measurements stay in privileged-state.json.
    return _bound_feedback(result, evidence.get('privileged_state'), 6500)


def draft_review_evidence(code, task_name, schema, outcome, *, render=True) -> dict:
    """Save a candidate's code, probe results and snapshots to a new evidence directory.

    Writes candidate.py, render-states.json, privileged-state.json,
    native-exports.json, one PNG per snapshot view and candidate.json under
    ``draft_stash_dir()``, and returns their paths and SHA-256 hashes. Works
    for failed drafts too. Snapshots re-render the states captured during
    validation, not a new reset; ``render=False`` skips them. ``complete`` is
    True only when every view rendered. Errors go into ``notes``, not raised.
    """
    from robocommons.validation.geometric_audit import lookup_workspace_from_schema
    from robocommons.core.task_runtime import digest
    from robocommons.validation.snapshot_rendering import (
        render_initial_and_goal_png_bytes,
        SNAPSHOT_VIEWS,
        SNAPSHOT_VIEW_CONTRACT,
    )

    evidence = {"complete": False, "seed": 0, "snapshots": {}, "notes": {},
                "view": SNAPSHOT_VIEW_CONTRACT}
    import hashlib

    probes = {p.phase.value: p.raw_probe for p in (outcome.phases or [])
              if getattr(p, "raw_probe", None)}
    # Phase three reuses phase two's reset probe. Review that evidence once.
    if ("phase2_instantiate" in probes and "phase3_runtime_reset" in probes
            and probes["phase2_instantiate"] == probes["phase3_runtime_reset"]):
        del probes["phase2_instantiate"]
    if not probes:
        evidence["notes"]["probes"] = "No privileged evidence; review is incomplete."
    files = []
    evidence["code_sha256"] = digest(code)
    evidence["schema_sha256"] = digest(schema)
    try:
        states = {}
        for probe in probes.values():
            phase = "goal" if "success_at_goal" in probe else "initial"
            if probe.get("render_state"):
                states[phase] = probe["render_state"]
        # Not session scratch, which is removed on CLI teardown: the evidence
        # must outlive the session that produced it.
        from robocommons.core.env import draft_stash_dir
        stash = draft_stash_dir()
        stash.mkdir(parents=True, exist_ok=True)
        root = Path(tempfile.mkdtemp(prefix="evidence-", dir=stash))
        source_path = root / "candidate.py"
        source_path.write_text(code, encoding="utf-8")
        evidence["code_path"] = str(source_path)
        files.append(source_path)
        state_path = root / "render-states.json"
        state_path.write_text(json.dumps(states))
        evidence["capture_states"] = str(state_path)
        files.append(state_path)
        probe_path = root / "privileged-state.json"
        # Render states and episode exports go in their own files, apart from
        # the pose, contact and predicate evidence the reviewer reads.
        compact = {name: {k: v for k, v in probe.items()
                         if k not in {"render_state", "episode_export"}}
                   for name, probe in probes.items()}
        probe_path.write_text(json.dumps(compact, indent=2, default=str))
        evidence["privileged_state"] = str(probe_path)
        files.append(probe_path)
        exports = {name: probe["episode_export"] for name, probe in probes.items()
                   if "episode_export" in probe}
        if exports:
            export_path = root / "native-exports.json"
            export_path.write_text(json.dumps(exports, default=str))
            evidence["native_exports"] = str(export_path)
            files.append(export_path)
        if not render:
            evidence["notes"]["capture"] = "Failed draft: measured probes only; not acceptance evidence."
            return evidence
        if set(states) != {"initial", "goal"}:
            evidence["notes"]["capture"] = (
                "Validated-state captures missing; do not substitute a fresh reset.")
            return evidence
        xr, yr = lookup_workspace_from_schema(schema)
        workspace = (tuple(xr), tuple(yr)) if xr is not None and yr is not None else None
        frames = render_initial_and_goal_png_bytes(
            code, task_name, workspace=workspace, seed=0, states=states)
        for state in SNAPSHOT_VIEWS:
            png, note = frames.get(state) or (None, "No frame returned")
            if png:
                path = root / f"{state}.png"
                path.write_bytes(png)
                evidence["snapshots"][state] = str(path)
                files.append(path)
            if note:
                evidence["notes"][state] = note
        evidence["complete"] = all(p in evidence["snapshots"] for p in SNAPSHOT_VIEWS)
    except Exception as exc:
        evidence["notes"]["capture"] = f"{type(exc).__name__}: {exc}"
    finally:
        try:
            evidence["files_sha256"] = {
                str(path): hashlib.sha256(path.read_bytes()).hexdigest() for path in files}
            if files:
                from robocommons.core.task_runtime import candidate_execution
                packet = root / "candidate.json"
                evidence["execution"] = candidate_execution(code, task_name, schema)
                packet.write_text(json.dumps({
                    "code": code, "schema": schema, "task_name": task_name,
                    "execution": evidence["execution"],
                    "review_evidence": evidence,
                }, indent=2))
                evidence["candidate_packet"] = str(packet)
                evidence["candidate_packet_sha256"] = hashlib.sha256(packet.read_bytes()).hexdigest()
        except (OSError, ValueError, TypeError) as exc:
            evidence["complete"] = False
            evidence["notes"]["persistence"] = f"{type(exc).__name__}: {exc}"
    return evidence
