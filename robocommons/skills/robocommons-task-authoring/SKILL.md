---
name: robocommons-task-authoring
description: "Coordinates native robot-task authoring, targeted research and measured repair from the full request to a validated bundle. Use throughout generation and same-task repair."
---

# Own the task and the working candidate

Deliver a seeded native task implementing the language and domain constraints:
properties, quantifiers, relations, history and invariants. Eligibility is property-
based, not fixed to sampled instances. Plans/examples/goals are proposals.

Activate this coordinator in the main Claude session through
`Skill(robocommons-task-authoring)` or genuine native `/robocommons-task-authoring` expansion;
do not reload it when already active there. On failed validation, activate
`Skill(repairing-validation-failures)` before editing or declining, then apply it to
each new failure without reloading unchanged instructions. A researcher's preload
or a raw Markdown read does not replace main-session native activation.
Tool names `<framework>:tool` mean that tool on the active framework's MCP server.

## Team rules

The primary and every specialist follow these; [verdicts.md](references/verdicts.md)
names the producer of each verdict. Use [stage evidence](references/stage-evidence.md)
when deciding whether a handoff closes a stage or reporting stage performance.

1. Only `validate_task_draft`'s `pass` on the exact code/schema bytes is acceptance.
   Source reading, a specialist report, a scratch run or a remembered green is evidence.
2. The role that proposes a change does not certify it: the primary integrates and
   revalidates specialist results; review, when enabled, runs in its own session.
3. Record each experiment and its outcome in `worknote.md` before summarizing it. A
   refuted premise or a decline is a result; do not repeat an unchanged experiment.
4. A semantic claim needs executed controls: a satisfying and a violating case for
   that clause, measured in native state.

When the session requires `framework-contract-researcher`, start it early with
one bounded question about this task's highest physical risk: the support each prop
rests on, any container cavity/aperture it must enter, and robot reach to its initial
and goal points. Ask for the native source that places and measures it, plus this
session's own `evidence_path` once one exists, not compiler vocabulary. Reuse its
completed report on same-task resume; integrate or reject its evidence explicitly.
A source-only brief closes API questions, not physical claims. When validation
exposes its unresolved premise, continue that researcher with the exact failed
packet, seed, clause and evidence plus one executable distinguishing question;
investigate locally if specialists are disabled. Starting a researcher is not
receiving its result.

## Investigation and integration loop

1. **Preserve the contract.** Keep the literal request, full code/schema packet and
   unresolved clause. Separate request/domain invariants, measured native bounds
   and revisable constructor/sampler defaults.
2. **Resolve the next dependency.** Route the question below. Reuse supplied evidence;
   delegate a consequential unknown native API to the researcher. If a wrapper
   blocks a permitted choice, inspect the native constructor before sampling again.
3. **Measure a distinguishing alternative.** State which result changes the decision.
   Verify the intervention changed native state after reset/settling. Compare initial
   AND goal with the same base/mount and reconstruction.
4. **Integrate native code and the full schema.** Use `<framework>:compile_task_ir` when it covers
   the contract; submit every clause, including free-form clauses. Otherwise author
   task-local code from native resources. A missing compiler/API binding is an
   infrastructure gap, not physical impossibility. Resolve contradictory evidence
   without deleting requirements or excluding legitimate alternatives.
5. **Check the authored contract.** Activate `Skill(composing-predicates)` before
   declaring the judge complete and `Skill(verifying-snapshots)` before selecting
   final captures. Keep a compact clause → native observation/frame → full-judge
   dependency → positive/violating control → matched image/state table in the
   worknote. Exercise each independent clause with a control that changes that
   clause while preserving the others; reuse a control only when it actually
   distinguishes the listed clauses. Record unknowns instead of inferring them
   from mechanical green. These are author self-checks, including when reviewers
   are disabled; they do not add a semantic validator or require a review agent.
6. **Validate, inspect, repair.** After any integrated edit, call `<framework>:validate_task_draft`.
   Read the current `mechanical-repair.json` and linked exact evidence. It binds
   failure ID/signature, code/schema/execution identity, focus and attempt history.
   Activate the routed owner if needed. Repeated failure requires an executed
   distinguishing control, locally or with the existing specialist, before another
   speculative edit. Follow the repair owner's [evidence handoff](../repairing-validation-failures/SKILL.md#evidence-handoff),
   integrate its result and revalidate. A phase label alone is not a diagnosis.
   If the native hook schedules a repair researcher at this stage, invoke that
   focused role before further edits; give it one executable question and wait for
   its result. This bounded configuration changes when research runs, never what
   counts as a mechanical pass. The main author integrates the proposed copy.
7. **Complete the configured run.** When enabled mechanical checks pass, hand off
   the exact validated packet for bundle writing and verify the returned artifact.
   If reviewers are disabled, completion is mechanical pass plus written bundle;
   leave semantic quality to post-hoc review. Snapshots help diagnose ambiguity;
   visual approval is not another mechanical acceptance gate. If reviewers are
   enabled, repair their findings through the same loop. Disabled checks are not
   passed checks.

For research that determines the next edit, wait for the completed native Agent
result and inspect its executable evidence before integrating. Background dispatch
is compatible with independent work; it does not satisfy this dependency. If the
probe failed or its output contract is wrong, repair the probe before using its
findings. No new researcher or reviewer is needed merely to enforce this ordering.

Follow evidence dependencies, not a fixed asset/placement/judge order. Maintain
`worknote.md` under 6000 characters: request, `Active skill: <owner>`, current
packet/code/schema, fixed vs revisable choices, measured failure/contrast, integration
result and next test. Link larger artifacts; record decisions, not private reasoning.
Retain the best measured candidate and explore alternatives in owned scratch.
Record which packet is selected for handoff separately from the newest experiment;
explicitly return that packet. Reconsideration preserves selection, not acceptance.

## Route the unresolved question

| Question | Owner | Completion evidence to integrate |
|---|---|---|
| Construction, unknown API or exported consumer | [resolving-native-contracts](../resolving-native-contracts/SKILL.md) | Native caller, executable contract and actual runtime limits |
| Scene, eligible population or donor | [selecting-scenes-and-assets](../selecting-scenes-and-assets/SKILL.md) | Property evidence and canonical code/schema bindings |
| Part, label, axis, stable pose or grasp | [understanding-asset-parts](../understanding-asset-parts/SKILL.md) | Native selector/transform and measured interpretation |
| Initial/goal regions, placement, base/mount or reach | [choosing-workspaces](../choosing-workspaces/SKILL.md) | Jointly tested configuration and sampling/replay recipe |
| Full judge, quantifiers or history | [composing-predicates](../composing-predicates/SKILL.md) | Satisfying, violating and relevant valid-alternative controls |
| Visibility or state/image disagreement | [verifying-snapshots](../verifying-snapshots/SKILL.md) | Identity, relation, meaning and observability conclusions |
| Failed validation, disputed finding or early decline | [repairing-validation-failures](../repairing-validation-failures/SKILL.md) | Causal dependency, tested repair or exact unresolved premise |

Carry consequential initial AND goal bindings, including free-form destinations,
into dependent investigations. A changed binding invalidates its part/layout/judge
evidence, not every unrelated native contract. Missing evidence stays unknown.

## Delegate an executable question

When native capability is unresolved and consequential, assign
`framework-contract-researcher` if `specialists_enabled`; otherwise investigate locally.
Ask for a task-local native alternative or a source-backed native bound. Keep cheap
known-context work local; delegate other independent questions when useful.

| Native subagent | Preloaded owners |
|---|---|
| [framework-contract-researcher](../agents/framework-contract-researcher.md) | resolving-native-contracts |
| [scene-asset-semantics-researcher](../agents/scene-asset-semantics-researcher.md) | selecting-scenes-and-assets, understanding-asset-parts |
| [spatial-feasibility-researcher](../agents/spatial-feasibility-researcher.md) | choosing-workspaces, verifying-snapshots |
| [adversarial-task-verifier](../agents/adversarial-task-verifier.md) | composing-predicates, verifying-snapshots; runs only in the separate `--semantic-gate` review session, never dispatched from here |

Native `skills:` preloads each role's owners; `Skill` loads another when needed.
The primary owns the handoff tree; specialists return dependent questions to it
rather than spawning another specialist. Subagents lack parent history. Supply the
clause/question, packet/hash, exact failure
and evidence paths, native resource roots, both endpoints and actual base/mount,
latest `wall_remaining_s`, and the decision the answer enables. Hooks attach the
current mechanical failure context at dispatch/resume; read its linked evidence
and still supply the bounded question. They do not supply parent conversation.

Request a compact source/caller and measured result with runnable artifact paths.
For a failed-packet experiment, require the repair owner's `repair-result.json`
receipt; source-only findings and unexecuted proposals stay labeled. The primary
records integration or rejection and its reason in `worknote.md`, then validates
integrated bytes.
Use native `Write`/`Edit` in owned scratch; each specialist closes its process-local
scenes. Use `SendMessage` to continue useful investigations and `TaskStop` for obsolete
work. Local investigation uses the same evidence handoff without an extra subagent.

## Preserve the packet and export boundary

Compilation is optional and in-session. Edit its working source instead of re-emitting
it. Keep `candidate_packet`, or the latest validator `validated_draft`, as the full
code/schema source of truth; do not rebuild a smaller schema from memory.

For code-only edits, validate with `packet_path=P` and `code_path=edited.py`.
For code or schema edits, pass both current files:

```text
<framework>:validate_task_draft(task_name=T, code_path=edited.py, schema_path=edited.schema.json)
```

If the author slice cannot fit validation, checkpoint that pair with `<framework>:stash_draft`
using the same file arguments. Return the resulting `packet_path` for outer validation.

Validation reuses P's schema unless intentionally replaced with a full-contract
revision. Adopt the returned `validated_draft` and `validated_code_path`; normalization
may change bytes. Read failed results and `evidence_path` too. Repair scratch copies;
completed evidence stays immutable. Stashing failed/unfinished work is retention,
not acceptance, and does not itself establish a written task bundle. After an unsubmitted edit,
checkpoint the latest complete pair and return its `packet_path`, even if only the
schema changed. Otherwise return the existing validator packet directly. A scratch filename in prose does not
submit that revision. The outer pipeline validates the checkpoint before acceptance.

Shared descriptors/vendor code are read-only during authoring. Resolve a missing
binding with task-local native code or report the infrastructure blocker. A native
`_ROBOCOMMONS_SCENE()` can return `scene_spec` with bindings/provenance; resolving-native-contracts
owns construction and companion packaging. Preserve declared scene/robot/calibration.
Tasks run through RoboCommons. Prefer the host's native APIs; where the host has no
equivalent (measured `is_on`/`is_inside`, IK feasibility, MeasuredProp reads) task
code may import the `robocommons.core` runtime layer, never orchestration, adapters or
other authoring machinery. A `robocommons.core` import must leave host behavior unchanged:
no patched host classes, registries or process-global state. Keep native imports
and observation/action/success entrypoints intact. Declare the shared runtime
dependency and verify export with the native consumer in a fresh process; an
authoring-scene reset is not this check. Do not vendor RoboCommons or
depend on ephemeral scratch.

## Report the observed scope

Mechanical checks cover compilation, native reset/seed, collision/settling, success
execution, applicable position IK, bounded articulation and goal hold. For orientation,
verify semantic axis/frame and the settled reset reference, then orientation and
support separately. Synthetic history tests monitor logic, not executed interaction;
point IK is not grasp/motion proof. No learned-policy rollout is required.
Policy-ready claims require fresh native load/reset/observation/step-interface evidence.
Mechanical convergence does not establish complete semantic or temporal fidelity;
report post-hoc findings separately and only claim convergence observed in this run.

Budget from measured costs, reserving validation and handoff time. Review, when enabled,
has a separate deadline. Before decline use the repair owner's
[premise check](../repairing-validation-failures/SKILL.md#before-declining).
If a candidate remains, return its checkpoint `packet_path` with the unresolved
`decline`; otherwise return `decline` alone. Do not discard a pending correction
because the author slice cannot fit another full validation: checkpoint it for the
reserved outer validation. That reserve never guarantees a pass.
Before long probes update the worknote. After compaction/resume read `CHECKPOINT.md`,
current `mechanical-repair.json` and linked evidence; remembered green applies only
to recorded bytes/state. Reconstruct scenes after process restart, not merely
compaction. Within-task learning is the attempt/evidence history. Cross-task reuse
requires separately validated, version-scoped knowledge with matching native/runtime
and asset assumptions; another task's pass is not current evidence. Do not edit
production skills or shared memory during authoring to promote a local hypothesis.
A new task starts fresh evidence, not inherited requirements.
