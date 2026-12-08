---
name: choosing-workspaces
description: "Investigates region, asset and robot configurations together using native samplers, state and IK. Use for setup, access or seeded-reset uncertainty."
---

# Establish one jointly feasible, reproducible setup

## Input and decision

Separate request/domain invariants (scene, fixtures, robot, explicit calibration)
from authoring variables:
usable regions, object seats/orientations, articulation, base pose, supported mount
dimensions and solver initialization. These variables form ONE shared setup for
initial and goal states. A workspace is a region of the requested fixture.
Property-selected collections still need setup evidence; preserve their alternatives.

Fixed during an episode does not mean fixed during generation. Preserve declared
poses/calibration; a native welded base or constructor default alone is revisable
through supported configuration. Keep floor bases on measured support; change
mount dimensions through native configuration, not vertical base displacement.
Check each changed dimension against the request’s geometry constraints. An allowed
mount-height adjustment does not authorize shrinking a protected footprint or
changing robot-link collision geometry.

Use supported `robot_config` / `_ROBOCOMMONS_ROBOT_CONFIG` constructor fields when
available; inspect the active adapter for accepted native keys and bounds. A fixed
manifest setting is a constraint, while an omitted setting can remain adjustable.
Compare requested versus realized configuration; changing the workspace merely to
change mount height can introduce a different constraint.

## Choose the comparison

| Uncertainty | Existing entrypoint |
|---|---|
| Body/part/joint ownership | `<framework>:mujoco_scene_state(part_geometry=true)`, native asset data and caller |
| Base/region/configuration options | Native samplers; `<framework>:inspect_framework_module`; resolving-native-contracts for unknown construction controls |
| Asset seat | Native reset sampler or `<framework>:mujoco_sample_placements`; `relation=inside` for interior |
| Mechanical targets/solver | `<framework>:mujoco_robot_state` → `mechanical`; `robocommons.core.reachability.measure_position_reach` for scratch world-point queries |
| Articulation travel | `capture_transition_start` before staging, then `measure_articulation_transition` in `robocommons.core.articulation_transition` |
| Task-specific access | Native grasps, pose IK/control; `<framework>:mujoco_robot_state(include_interactions=true)` when needed |
| Failed candidate | `experiment.measurements` and exact packet replay from resolving-native-contracts |

If a needed design variable has no wrapper option, switch to resolving-native-contracts
before more samples under that default. Resolve locally or with
framework-contract-researcher: which native constructor/configuration and task-local
composition hook changes this variable while preserving the selected scene and robot?
For example, varying horizontal pose does not test an attachment dimension derived
from workspace height. Follow native configuration to its construction caller,
construct a permitted alternative, and verify realized geometry after reset; then
compare both endpoints. An absent wrapper field or unchanged geometry leaves native
capability unresolved. A failed bootstrap/setter is not IK evidence.

Before repeated layout sampling, measure the actual support region and each prop's
oriented footprint; a whole-body AABB can span gaps or unsupported counter sections.
Test support/contact after native settling. If a packed layout fails, compare the
measured usable region and permitted robot base/mount jointly for both endpoints,
not only another offset inside an arbitrary fixed rectangle. Prefer native samplers
and supported constructor controls; shared MuJoCo measurements may fill missing APIs.

If endpoint tuning stalls, backtrack shared setup. Choose a discriminating comparison.
Reuse warm scenes/solver state where supported; do not recompile per point query.
All successful reset paths must satisfy the settled constraints, including fallback
paths. Keep a best failed layout only as diagnostic evidence; exhaustion must report
failure. The repair reference owns
[reset acceptance](../repairing-validation-failures/references/native-failure-diagnosis.md#initial-reset-versus-goal-continuation).

## Test and integrate the configuration

Build a witness for BOTH endpoints using the SAME base/mount and configuration.
Restore each endpoint BEFORE the intervention: restoration can restore the old
base. Measure actual geometry, preserved conditions and affected contacts again.
Use the native goal staging/settle protocol, then distinguish predicate truth
(including containment), applicable IK, contact support and sustained goal hold.
One does not establish another. Record:
`configuration | seed/endpoint | actual base/mount | target | IK | contacts/hold | elapsed`.

Recover native move-group, TCP/grasp offset, world frame and initial joints;
verify IK with native FK. TCP, chain tip and body origin differ.

Challenge only the missing physical claim. A bounded single-joint fixture must
traverse the interval between its endpoints. Fixed-wall/mount penetration rejects
that setup; arm-only contact may admit another posture. Coupled joints/free-object
transport need a context-appropriate path, not a mandatory straight sweep.
No-contact samples are not continuous clearance or grasp proof.

Choose the next hypothesis from observed contrasts; no fixed retry order or
exhaustive grid. Preserve both endpoints and task meaning during integration.

## Mechanical versus interaction evidence

Mass-centroid position IK targets sampleable free-joint props. Inspect the actual
census: a native free-joint fixture retained only as an invariant may be included.
Keep that invariant and report a source-backed applicability mismatch; do not move
an unrelated fixture or suppress a failed check. An excluded target is not passed.
For a task prop intentionally left unchanged, declare an `unchanged` invariant with
`params.prop` bound to its handle and `interaction_required=false`; retain role `prop`.
This only proposes scope: native same-episode initial/goal pose and joint evidence
must confirm it, and any action/part target or conflicting body alias blocks exclusion.
Preserve it during goal staging and keep its collision, support and seed checks.
For required hinge/slide point reach, bind an exact
native moving geom (`semantic_geom_name`), or native joint (`affordance_name`)
whose subtree has one collision geom. Multiple geoms need an exact binding,
not an averaged handle. `joint_target` verifies ownership and reads world
`data.geom_xpos`, not local `geom_pos` or a joint anchor.
`interaction_required=true` requests this reach check, not contact history
(`interaction_witness`). Retaining a pre-satisfied articulation is not operating it.

Placement/validation share these readers and the descriptor's solver binding.
Record its entrypoint and True/False/unknown; no permissive fallback after native
refusal. `measure_position_reach` returns `ik_feasible` (bool or None); read that
key explicitly. Missing fields or failed bootstrap are probe errors, not False.
Inspect native return types before interpreting an independently written probe. Actual staged articulation changes need transition evidence. Settling or
changing setup invalidates affected readings.

Outer access questions use a task-valid witness, not every point: meaningful
pickup/approach, required actuation part/travel, or aperture and held-object
release pose. Regrasp of the final object is not required for placement.
Keep unconstrained IK axes free when supported. Position IK, pose IK, gripper-only
collision, full-arm clearance and connected motion remain separate claims.
Native control may establish interaction without a policy rollout; teleportation
cannot. verifying-snapshots reconciles state/views; its overview is not policy input.

## Completion and handoff

Return packet identity, paired measurements and runnable native reconstruction,
including construction/reset/schema integration. Preserve native dependencies;
record `_ROBOCOMMONS_WORKSPACE_BINDING` on generated classes (or `_workspace_binding`
on a live env), with the selected native `body` and world-XY
`region = ((xmin, xmax), (ymin, ymax))`. Shared placement and base selection apply
it only to that support; native task-local samplers must receive the same bounds
through their own supported arguments. Inspect realized sampling bounds and
support contacts after reset; metadata alone is not a measured intervention.
Verify export reconstructs the realized base/mount.

Use episode RNG and native stable-pose utilities. Check seeds 0 → 1 → 0 for
same-seed replay and bounded task-relevant variation. Validation counts a seed
change as variation only when a sampled prop moves more than a quarter of its
footprint radius or turns more than 5°; size each sampled range to that within
the free region (a ±1 cm jitter on a tray is not a new episode). Settle before saving
reset-relative baselines. Goal staging changes goal-owned degrees of freedom,
not unrelated initial RNG/baselines; `surface_anchor` constrains the goal, not
every staging region. Do not start inside a receptacle merely to avoid packing.

Refresh affected controls and enabled mechanics, then review only when enabled. If unresolved,
name tested configurations, actual limits and untested alternatives. Finite search
failure is search-limited, not global impossibility. One witness neither restricts
legitimate goals nor certifies every asset/preset combination.
