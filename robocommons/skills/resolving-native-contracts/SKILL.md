---
name: resolving-native-contracts
description: "Resolves the native construction, utility, lifecycle and exported-consumer contracts one task needs, from framework source and executable before/after evidence, inside an already-registered framework. Use during task authoring for an unknown native API, a failed bootstrap or native call, runtime cadence, or a native consumer check. Not for registering a framework (framework-onboarding)."
---

# Establish the native contract the task needs

## Input and decision

Start with the unresolved clause/API question, current candidate packet when one
exists, and supplied native source/resource map. Use `"$ROBOCOMMONS_MCP_PYTHON"` in
permitted scratch. Resolve package roots from that map, descriptor
`sandbox_pythonpath()`, or package `__file__` / `__path__`. A catalog is a lead,
not a capability ceiling.

Choose a source-backed constructor/example, compiled shell or saved candidate.
Read the helper AND caller: receiver, configuration, units/frame, lifecycle and bounds.
A working bootstrap can still fix the wrong design choice. When a permitted variable
has no wrapper option, inspect the native constructor/configuration before concluding
it is unavailable. Reuse the bootstrap unless that measured restriction requires change.

## Investigate a consequential contract

| Uncertainty | Existing evidence or operation |
|---|---|
| Native API or property | `<framework>:inspect_framework_module(module=..., class_name=...)`; `Class.method` / `Class.property` exposes callable or getter/setter source |
| Resource absent from hints | Native examples/tests, asset utilities/data and demonstrations under the resolved package |
| Existing candidate's state | Saved-packet `open_task` below, or `<framework>:mujoco_spawn_scene` and `<framework>:mujoco_scene_state` |
| Slow/failed call | Minimal caller, unbuffered output, stage markers and bounded timeout; retain partial result/traceback |
| Physical probe blocked by graphics | Native nonvisual observation configuration; label diagnostic overrides |
| Shared measurement absent from the installed native version | Reproduce the exact API/capability boundary; preserve native dependency pins and report the infrastructure blocker |

Execute runtime assumptions before dependent code: before-state → native operation
and required updates → independent after-state. Confirm both the intended effect
and preserved degrees of freedom. An unchanged pose means the setter failed, not
that every proposed pose is infeasible. Source can settle a signature; it cannot
alone prove runtime behavior. If no suitable utility exists, author and test a
task-local operation from native/MuJoCo state without editing shared source.

Read model/data from the actual receiver using its native active-batch accessor
(or descriptor `raw_model` / `raw_data`). Do not retain a stale `MjData` object
across native reset or scene reconstruction.
Confirm reset ordering and goal continuation on the actual task class; a working
constructor or standalone scene does not establish its lifecycle contract.

## Reuse the exact candidate

Follow the coordinator's packet-continuity contract. For physical replay:

```python
from robocommons.core.task_runtime import open_task, restore_task_state
with open_task(packet_path, seed=0, render=False, state="initial") as task:
    # Measure, apply a permitted native intervention, then measure again.
    ...
    restore_task_state(task, packet_path, "goal")
    # Restore resets the old base too; apply the same intervention AFTER restore.
    ...
```

Use a fresh process with the recorded interpreter. Omit `state` for a fresh seeded
reset. Execution identity binds code/schema and framework/interpreter/import paths,
not dependency/asset versions or seed. Captures restore authenticated MuJoCo fields,
not Python attributes, callbacks or task history. New captures can restore physics
options; legacy captures may retain current options—read the replay receipt.
Missing captures or changed topology require native reconstruction and measured
state transfer, not bypassing the guard. Replay is not a temporal-judge proof.

Bash defaults to `MUJOCO_GL=disable`. `render=True` alone does not enable graphics:
use existing MCP rendering or configure a native backend in a separate process
before graphics imports. A diagnostic renderer is not policy-observation conformance.

## Integrate and exercise the consumer

Keep native imports, registration and reset ordering. Export the actual class
under `task_name`; if a decorator returns None, retrieve its registered class.
Task identity is distinct from arena/config identity. Follow the active framework's
registration and companion conventions in [consumer verification](references/wire-up-and-verify.md).

A composed `_ROBOCOMMONS_SCENE()` may return native `scene_spec: mujoco.MjSpec` instead
of `scene_xml`, alongside aliases/donors/provenance. Boot copies and compiles it;
retain native attachments instead of flattening away assets/inertials. Keep its
constructor in the task module; a live spec is not a serializable TaskPlan. Native
configuration can express construction choices omitted by convenience helpers.
Verify reset preserves the chosen native state and export reconstructs it; a changed
constructor argument with unchanged measured geometry is not an intervention.

Export small task-local files in one literal
`ROBOCOMMONS_RUNTIME_FILES = {"task.native": "..."}` in task.py. Resolve them from
`Path(__file__).parent`; `write_task_source(path, code)` stages them before import.
This shared path covers validation, rendering, review and export. Limits are 128
relative UTF-8 files / 2 MiB—not external paths or binary archives. Installed
framework assets remain native dependencies, not ephemeral scratch imports.

For a policy-ready claim, exercise the named native consumer on exported bytes:
load/reset → observation/language → action/step → success. Check wrapper/accessor
shapes, caching, history reset/cadence and termination actually used. Distinguish
policy/control/physics steps. A no-op tests the interface, not task completion;
another policy's early-break branch proves nothing about this consumer.
Compare fresh boot and repeated seeded reset under the same native warmup; setup
must be finalized before either publishes an initial state. An import or standalone
scene probe does not establish compatibility of the actual validation entry point.
Use [consumer verification](references/wire-up-and-verify.md) for existing seams.

State the runtime and hook used for privileged goal construction. If exported
code or schema advertises a goal hook, exercise it on the native sampled task
without generator-only flags, or report that capability as unsupported there.
Explicit goal staging must preserve the episode's reference state and latched
failures; ordinary reset must preserve sampler-owned initial poses. A host does
not need a new goal-teleport API: use task-local native helpers or raise a clear
unsupported error. Keep this diagnostic separate from policy completion.

## Completion and handoff

Return the input packet identity, working source/caller and runnable invocation,
measured before/after contract, any proposed code/schema/companion changes, and
the native consumer/version/configuration actually exercised. Name preserved
conditions, dependent rechecks and unresolved runtime scope. A failed bootstrap
is an unresolved capability, not global task infeasibility.

Registration is a separate, earlier stage: `robocommons.cli.author` runs the
framework-onboarding session before authoring whenever the generated descriptor
fails its gate, and this session cannot edit descriptors, manifests or vendor
code. When the cause is a descriptor gap, report the member and evidence; do
not patch around it in the task.
