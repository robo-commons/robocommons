---
name: verifying-snapshots
description: "Reconciles initial/goal rig and overview images with privileged state, native identity and policy observations. Use for visual meaning, occlusion or contradictory captures."
---

# Reconcile evidence for a particular claim

## Input and provenance

Use during authoring even when independent reviewers are disabled. Start from
the exact candidate/schema, including any differing export. Before concluding
that the realization matches the request, read all four captures—initial/goal from selected
rig and diagnostic overview—and the complete matched privileged-state evidence.
Verify code/schema, framework/assets, seed, bindings and capture provenance.
Matching seed labels are not matching state; an image path is not inspected pixels.
Keep the raw packet as executable replay input. For each clause, identify the
view that exposes its relevant objects/parts and pair it with native measurements.
If none is informative, render a diagnostic close-up from the SAME saved state;
label its camera separately from policy observations. Hide diagnostic site/trigger
overlays using visualization options when needed, preserving all physical geoms
and the policy camera. Do not call an image informative merely because it exists.
Record capture paths and unresolved occlusions in the author worknote; post-hoc
review can reuse those matched facts without inheriting an author's verdict.

## Separate conclusions before deciding

| Claim | Evidence and limit |
|---|---|
| Identity | Native metadata → instance → body/geom/site → live pose; not a privileged success instance |
| Physical relation | Geometry, transforms, contacts and dynamics at the observed state; image plausibility is insufficient |
| Task meaning | Original properties, quantifiers, relations/history and full-judge dependencies |
| Policy observability | Actual policy observation/action contract and pixels; overview/native labels do not prove visibility |

Evidence is complementary, not a vote. One view need not prove every clause.
Matched native geometry/state/contact can establish an occluded physical relation;
record visibility separately. Occlusion/out-of-frame is unknown, not absence or
contrary evidence. A side glyph need not contradict body identity. One supported
claim does not cancel a different claim's demonstrated contradiction.

## Resolve the disagreement

1. Associate each capture with its actual phase/camera/saved state. Check stale
   capture or wrong binding before changing code. Rig fallback notices are limits,
   not calibration; never infer mirror conventions from another framework.
2. Read `native_observation_contract`: actual constructor/render/consumer paths
   define delivered observations. A model camera or schema hint alone does not.
   Before crediting another camera, confirm it is enabled in that consumer and
   inspect its pixels. Face-normal alignment is not an occlusion/readability test.
3. Choose the missing observation that would distinguish interpretations:
   `<framework>:mujoco_camera_state`, `<framework>:mujoco_scene_state`, `<framework>:mujoco_render_snapshot`,
   native property/part readers or rendering source. Reuse sufficient supplied data.
4. If the realization hides a required cue, investigate native face/part mapping,
   pose sampler arguments and resulting pixels. Repair sampling/eligibility when
   needed, not fixed calibration or an invented goal-visibility condition.
5. Hand the causal dependency to its owner and refresh affected evidence. Source
   or measured violations support BLOCK; unresolved required claims support
   UNVERIFIED. Sufficient reconciled evidence supports the claim, not a broader one.

Selection needs a usable cue under declared observations/actions, possibly native
active perception when demonstrated. It does not automatically require initial
visibility or goal-facing orientation. Privileged identity alone cannot establish
policy observability. An unresolved acceptance-critical cue is not PASS with a caveat.

## Consume mechanics; investigate semantic access

The inner loop owns settling/contact/stability, collision, applicable sampleable
movable-centroid position IK and explicitly bound native hinge/slide geom reach.
Use `robocommons.core.snapshot_integrity.penetration_convictions` for its resting-
contact/penetration distinction. Joint readings carry units; `joint_state` is a
normalized range fraction. Fixture `applicable: false` is exclusion, not reach PASS.

Use choosing-workspaces for a consequential outer part/grasp/release or pose-IK
question; a position result cannot establish those claims. Stable rest alone
does not prove relevant support/containment, and 2D overlap/disappearance does not
prove placement. A targeted contradiction of a recorded mechanical fact needs
both exact configurations retained and inner revalidation—not an override.
understanding-asset-parts supplies semantic axes and live direction transforms.
No policy rollout or successful policy trajectory is required.

When mounted, `<framework>:inspect_visual_evidence` is optional Gemini advice for a focused
visual ambiguity with matched state. Its normalized [y,x] points and per-image
pixel conversion are not world poses. Reconcile proposed labels/points with native
geometry and code; unresolved occlusion remains unknown, not an API verdict.

## Completion and handoff

Return input packet/capture identity and each consequential clause's four
conclusions, with precise state/image/source references, limits and causal owner.
If proposing sampling/code/schema changes, identify what must be re-rendered or
rechecked. Cache findings against those dependencies; never reuse stale acceptance.
Read receipts establish access, not interpretation.
