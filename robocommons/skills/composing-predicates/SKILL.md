---
name: composing-predicates
description: "Authors and falsifies full success conditions, property-based quantifiers, geometry and interaction/history monitors. Use when success may disagree with the original task."
---

# Encode and challenge the full task meaning

## Input and contract

Read the literal clauses, declared manifest constraints and current packet's code/
schema. Native examples supply implementation precedent, not additional scoring
rules. Identify required properties, any/all/count, distinctness, relations,
history and freedoms left open by the request.

Native property readers determine eligibility across the relevant population.
A sampled exemplar, factory group, index or body ID is not eligibility. Evaluate
the whole conjunction on the SAME binding; retain episode-bound referents and
settled reset baselines instead of reselecting after movement. A different-looking
valid realization is not a near miss because the sampler would not produce it.

## Investigate the judge

1. Trace each consequential clause to the actual return dependencies. Inspect
   native helpers AND arguments/callers; a familiar function name proves no contract.
   Separate a compound helper's extra conditions from the requested property.
   Reuse its native readers when the full helper would restrict an unrequested
   degree of freedom; test one valid change in that degree of freedom.
2. Make a compact clause table before handoff: literal clause, bound native reader
   and units/frame, full-judge return dependency, satisfying result and a one-clause
   violation with independently measured premises. Every independent clause needs
   a distinguishing control; an all-objects scramble only proves some clause failed.
   For orientation, bind the semantic axis from the native asset first: a stable
   rest quaternion or current AABB height is not evidence of upright/flat meaning.
   Record unavailable controls as unresolved, never as passing.
3. State the disputed assumption and a distinguishing control BEFORE running it:
   expected full-judge result plus independently measurable intended conditions.
   Choose a satisfying case, a plausible accepted violation or rejected legitimate
   alternative according to the uncertainty—not a fixed stress-test roster.
4. Establish the intervention and native updates, then measure at the SAME state/
   step as the unchanged full judge. The disputed helper cannot certify its own
   premise. False or unknown premises make the control inconclusive.
5. Repair the causal predicate/binding when demonstrated; replay satisfying,
   violating and affected legitimate-alternative controls on the revised full judge.
   Keep expected outcomes tied to the request, not adjusted to excuse native errors.

For a saved packet, reuse the resolving-native-contracts bootstrap and optionally:

```python
from robocommons.core.task_runtime import observe_success_control
observation = observe_success_control(task, measure)
# measure() -> {"state": {...}, "preconditions": {"condition": True/False/None}}
```

The recorder returns before/after readings, `preconditions_met`,
`full_judge_result` and elapsed time. You choose the independent readers. A
violating control's preconditions describe the violation; True means the intended
counterexample actually exists. Native success can update physics: reconcile
before/after changes rather than pair an old contact with a later boolean.
Equivalent native observations are valid. An isolated
`<framework>:probe_predicate_scenarios(predicate_body=...)` does not prove the full judge uses it.

Equivalent endpoint physics with the same episode baseline must agree independently
of goal-helper bookkeeping. History requires actual ordinary callbacks/events;
identical endpoints are insufficient. Label source inference, synthetic controls,
instantaneous observations and ordinary native execution separately. A supported
transient contact is neither completed placement nor consumer termination.
[Investigations](references/investigation-examples.md) illustrate how evidence
changes a decision; their observations are not facts about this candidate.

## Author with existing contracts

| Need | Contract |
|---|---|
| Unknown accessor | `<framework>:inspect_framework_module`, source/caller and live read |
| New relation | Small task-local helper; preserve schema predicate name/kind and declare executable body in `novel_relations` |
| Goal false | Trace `check_observations` through conjunction/OR; distinguish endpoint, binding and history |
| Initial and goal true | Check omitted/nontrivial conditions before tolerances |
| Part/direction | understanding-asset-parts binds a local selector/axis; `affordance_faces_base` cannot identify a guessed handle |
| Containment/reset-relative position | Interior evidence, not door contact; `is_in_place` uses settled episode baseline |
| Contact/release | Prefer native predicates; understanding-asset-parts verifies object/part collider ownership, including child-link geometry |

Native readers/samplers establish facts, not mandatory success conditions.
Compare the sampler's selected region with the judge's actual region: native
methods and shared adapters can select different assembly/child cavities. For
placement, challenge mere edge/underside contact and a held object when those
states violate the request; contact alone does not establish supported placement
or containment. Preserve valid rack/region alternatives established by the task.
Do not add dead calls, OR fallbacks, undeclared names or tolerance changes to
placate a guard. A changed tolerance needs an independently measured boundary
control. A false negative against a legitimate alternative is a defect too.

## Interaction, order and invariants

Keep these predicate `params` meanings distinct:

| Declaration | Meaning |
|---|---|
| `affordance_name` or `semantic_geom_name` | Observed part; not automatically a contact target |
| `interaction_required: true` + `prop` + exact selector | Native part-position reach, without contact history; movable-centroid reach already applies |
| `interaction_witness: true` + `prop` + exact selector | Required causal/path history, authored separately from endpoint state |

Observation-only or retained/pre-satisfied conditions can use
`interaction_required: false`, justified from the request and actual endpoints,
never to erase a failed required action. Selectors are nonempty strings.
One feasible contact binding does not exclude other task-valid contacts.

Match the reader to the requested event. `part_in_robot_contact` measures robot
subtree contact, not fingers; `tool.is_colliding(target)` measures tool contact.
Inspect distance/activity/solved force when engagement matters. Proximity or an
ever-touched latch does not establish grasp or actuation. Measure required
engagement during directed progress, with order/release/reversal only as requested.

Wire history into the real native step/success call graph; keep state readers pure.
Check the named consumer's accessor/cadence with resolving-native-contracts. Repeated
reads at one simulation time cannot invent progress. Challenge undo/repeat or a
failed attempt followed by a valid one when relevant. Invariants retain violations;
“then keep” allows its pre-activation state.

Ordinary initial reset clears history and records baselines after settling.
`stage='goal'` continues the current episode: preserve its baselines and sticky
invariant violations; never call initial reset or initialization helpers from it.
Explicit synthetic positive history permits goal-verifier checks;
`goal_has_tool_history` enables no-history ablation in `<framework>:probe_predicate_scenarios`.
It must not erase prior violations. Ordinary reset/step never invokes the goal hook;
only a new episode clears history. Test violation → goal staging → success stays false.
Synthetic inputs establish monitor logic, not executed interaction. Preserve the
full runtime judge; no learned-policy rollout is required for task generation.

## Completion and handoff

Return input packet identity, clause/binding→return-dependency mapping, runnable
controls with established premises/results, and exact predicate/schema edits or
no-change. Preserve qualifying alternatives and export required helpers/monitors.
Reuse unaffected evidence, refresh changed state/views, then enabled mechanics.
Record executed versus synthetic versus hypothetical scope in
`schema.metadata.semantic_evidence`; semantic review resolves remaining meaning,
not policy competence. Missing evidence remains unresolved, not a weaker judge.
