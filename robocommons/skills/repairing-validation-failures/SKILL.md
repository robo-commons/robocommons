---
name: repairing-validation-failures
description: "Diagnoses failed mechanical validation or enabled review, tests a task-preserving repair and revalidates exact packets. Use after validation failure, repeated approaches or before a same-task decline."
---

# Close the failed claim, not just the latest complaint

## Input and continuity

The main author invokes `Skill(repairing-validation-failures)` when validation
fails, then applies this loop to subsequent feedback. Read the original clause,
exact packet and current hook-linked `mechanical-repair.json`: failure ID/signature,
code/schema/execution identity, focused evidence and attempt history. Follow its
`evidence_path` for omitted measurements; the compact context is an index, not proof.
When review is enabled, also read `review_evidence`; do not start a reviewer in a
mechanical-only run.
Copy code to writable scratch, retain the full schema and original packet, then
validate changed source with that packet. Do not shrink the contract or overwrite
completed evidence.

For an enabled semantic repair, `repair-context.json` supplies `candidate_packet` and
`parent_code_path`. `reviewer` holds current findings; `current_review` binds
their state/experiment archives; `review_history` preserves previous controls.
Use `record_path`/hash and archive mappings to recover immutable rounds.

## Localize, test, integrate

1. Bind the failure to the exact code/schema, seed, endpoint and native runtime.
   Run `"$ROBOCOMMONS_MCP_PYTHON" <skill_dir>/scripts/read_evidence.py <evidence_path>`
   (`<skill_dir>` is this skill's base directory) and decide from the measured
   initial AND goal per-prop poses, support, contacts, stable-pose tilt, settling,
   predicate observations, seed captures, flags and robot
   base/reach. If the same penetration depth persists after re-placing, or a prop
   is off its support, attribute and report that cause before editing placement again.
   Use `--phase goal` to focus without dropping goal props. Stable-pose tilt
   does not identify semantic upright/flat; use the part owner for that frame.
   Read full evidence if the digest omits the exception or measurement you need.
2. Classify the earliest broken dependency: authored construction/reset, measured
   geometry/contact ownership, predicate, validation scope, or native runtime. Use
   [native failure diagnosis](references/native-failure-diagnosis.md) to distinguish
   them. A failed RoboCommons check does not itself establish a MuJoCo or host defect.
   Choose one distinguishing observation; repair a broken probe before interpreting it.
   For a repeated signature, execute a distinguishing control locally or continue
   the existing specialist with this exact context; source lookup, a larger retry
   count or another speculative offset does not resolve the unmeasured premise.
   Record its [evidence handoff](#evidence-handoff) before integrating the result.
3. Edit the causal dependency while preserving every request/domain constraint.
   Constructor defaults remain revisable. Integrate affected code AND full schema.
4. Replay the failed claim and affected prior controls under matching conditions.
   If initial and goal fixes undo each other, reopen their shared setup.
5. Call `<framework>:validate_task_draft` on integrated bytes, adopt its returned packet, inspect
   the next result and repeat. The validator reports failures; the author owns repair.
   A failed or unexecuted phase never inherits a pass from a different candidate.
6. Before stopping with a pending edit, call `<framework>:stash_draft` with the current
   `code_path` and full `schema_path`, then return its `packet_path`. Schema-only
   edits are new candidates. The reserved outer validator must receive that pair;
   naming an unsubmitted scratch correction in a decline loses the handoff.

| Observation | Owner and distinguishing evidence |
|---|---|
| Native call/bootstrap fails or does not change state | resolving-native-contracts: actual caller, before/after and preserved configuration |
| Wrong or missing eligible binding | selecting-scenes-and-assets: population/property readers and canonical native mappings |
| Part/axis/face interpretation disputed | understanding-asset-parts: source/part ownership, live transforms and informative evidence |
| Mechanical reach/layout failure | choosing-workspaces: paired initial/goal targets, actual base/mount, native solver result and contacts |
| Correct endpoint, false judge or accepted violation | composing-predicates: full return dependencies and independently established control premises |
| State/images or identifying cues disagree | verifying-snapshots: matched capture/binding and actual observation contract |

The phase and `repair_target` locate a hypothesis, not an edit instruction.
Trace the judge's conjunction/OR; incidental helpers may not affect success.
An unavailable measurement is an infrastructure failure, not permission to weaken
physics or task predicates. Preserve collision geometry, masks and contact exclusions;
never delete or mask a collider to pass. Persistent depth or a sealed aperture is a
clue, not proof of a native defect: verify realized poses, collider ownership and
measurement first. Report a reproduced defect with partner geoms, depths and state;
do not work around it by weakening the task.

## Evidence handoff

Run the distinguishing experiment through a native MCP scene probe or `Bash`
with the configured interpreter, in your hook-supplied scratch (the primary uses `experiments/primary`).
Use native APIs and this session's packet; retain runnable code and outputs.
Write `repair-result.json` there with `failure_id`, `question`, `tool_use_id`,
`findings`, `proposed_change`, `preserved_constraints`, and `required_rechecks`.
Copy the failure ID from current context and the execution ID from the completed
tool receipt; hooks retain its identity and input digest. Native MCP probes count
as execution too; cite their actual tool ID rather than a prose description. A launched/background job, source read or
nonzero-exit command is not a completed successful diagnostic. A failed command may
return an execution blocker and next probe, but cannot claim experimental success.

The receipt records execution provenance, not correctness. Findings must explain
which competing premise the measurements distinguish and link the outputs; label
unknowns. The primary reads the result, records integration/rejection and reason in
`worknote.md`, and revalidates the selected code/schema. Only matching validation
establishes closure; a researcher report cannot override a failed mechanical gate.
This is task-local feedback, not an additional reviewer or acceptance stage.

## Read the measured feedback

Start with `experiment.failure_focus`: its phase and `observations` retain focused
path/value evidence; `reference` links the authoritative full state. If observations
are omitted or insufficient, open that reference before choosing a repair.
`experiment.measurements` joins poses, contacts, settling, predicates, placement
and IK by phase/probe and code/schema hashes. Follow linked full evidence.
`reach_measurements` identifies the exact centroid/bound geom, world XYZ, solver
and robot configuration. Never substitute another point or infer reach from radius.
Inspect the solver termination, best/final residual, seed and tolerance when supplied.
A missing diagnostic stays unknown; a bootstrap error is not a physical measurement.
Missing endpoints are unknown. Use the diagnosis reference to distinguish task
objects, required interaction targets and invariant-only fixtures in the actual census.

`settle_evidence` distinguishes natural rest, velocity zeroing, cache restoration
and step-limit exits, with drift/contacts and pre/post velocities. Missing velocity
is unknown. Read prior receipts when later quiescence hides how rest was established.
Containment/predicate truth, IK, contact support and goal hold are separate claims.
Use the native staging/settle sequence before hold; diagnose its measured mover.
A hold failure reports the first threshold crossing, not the final maximum drift;
a value just above the limit does not establish numerical noise. Test contacting
objects together over the full unforced hold window. If native settling exits too
early, measure additional natural stepping; if drift persists, change the support
configuration. Velocity zeroing and a true endpoint predicate do not establish rest.
Native pose-IK/access evidence does not override a failed inner position query.

For judge changes, recheck satisfying, established violating and affected valid-
alternative controls through the full judge. Refresh state/images after binding or
layout changes. Tolerance changes need boundary controls; prior-green comparisons
need matching contracts.

Record references in `schema.metadata.semantic_evidence`, distinguishing executed,
synthetic and hypothetical outcomes and naming the finding resolved. API checks do
not prove interaction; no learned-policy rollout is required. Do not change task
meaning merely because a reviewer suggests it.

## Before declining

Before declaring geometric infeasibility, read the collision/fit section of
[native failure diagnosis](references/native-failure-diagnosis.md) and distinguish
observed non-fit from a justified bound.

Locate the restriction's authority: request/domain invariant, native framework
bound, or harness default/plumbing. Inspect native constructor/configuration and
caller independently of the convenience API. Its missing knob does not establish
native unavailability. Test a supported material alternative through native
construction when a default blocks feasibility; verify its realized geometry and
paired endpoints before accepting the search result.

As soon as a wrapper restriction becomes consequential and native capability is
unresolved, follow the coordinator's
[native-restriction challenge](../robocommons-task-authoring/SKILL.md#delegate-an-executable-question),
including its measured-budget and specialist/local routing. Do this before concluding
decline. Missing or unfinished evidence leaves capability unresolved. Integrate
supported alternatives within the original task.

Stop when enabled checks pass and the exact bundle is written, or when a reproduced
blocker or remaining budget prevents another useful test. Report tested configurations,
untested alternatives and the unresolved claim. A native limit needs source or measured
bounds; an integration failure needs a reproduction. Timeout or finite failed search
is search-limited, not global impossibility or acceptance. The closure hook offers one
reconsideration, not unlimited repair. Skill reads and agreement add no new evidence.
