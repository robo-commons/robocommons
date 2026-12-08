---
name: understanding-asset-parts
description: "Binds semantic parts, labels, axes, grasp sites and stable poses to native instance/library data and live geometry. Use when a named part or property is ambiguous."
---

# Resolve a semantic part to a measured native selector

## Input and decision

Use the literal part/property clause, current packet and eligible population.
Map scene instance → native asset/library key → assembly/link/joint/geom/site;
these IDs need not match. Searching a scene hash as a library key can falsely
suggest the resource is absent. Choose the property, pose, grasp or articulation
reader that answers the current uncertainty.

## Investigate the mapping

- Read the native helper AND caller through `<framework>:inspect_framework_module` or source.
  Verify receiver, arguments, return shape, units/frame and live versus copied state.
- `<framework>:mujoco_scene_state(part_geometry=true)` gives geometric candidates, not semantic
  labels. Check its completeness summary before inferring a part is absent;
  inspect the exact child or native model when partial. Reconcile native/XML
  metadata, live transforms and informative pixels.
  `<framework>:mujoco_exercise_method` can test a native instance; independently measure its
  effect after required native updates.
- Missing metadata permits a tested task-local reader or measured transform.
  It does not prove missing capability. Check the native scene metadata and public
  resource loader before treating an asset archive as a usable grasp. Preserve the
  authoritative instance/asset/frame mapping through export; never infer it from
  similar names alone.
- `interior_observation` reports the reader method, native contact shapes and what
  remains unverified. A convex mesh can visually resemble a hollow container.
  Establish whole-object fit and actual contact clearance independently of a cavity
  proposal; missing collision evidence is unknown.
- A SEALED/no-aperture result describes the cavity the finder measured, which may
  not be the container's opening. Compare its `cavity` center/half-extents (privileged
  state or `<framework>:mujoco_scene_state(interiors=true)`) with the open face and
  colliders: a pocket under a handle or rim collider is a wrong cavity, not a size
  mismatch. Report it as a cavity-selection defect with those measurements before
  resizing the prop or changing the container.

For articulation, measure the exact hinge/slide range, value, units, axis and
moving subtree. Inspect ancestors/siblings when an alias names a panel instead
of an assembly. A free root stays movable when a child is welded. Distinguish
assembly, moving link, contact part, support and interior before layout/IK work.
Joint origin and link centre are not automatically grasp sites.

Prefer the host's native predicate or object/part geometry reader when its
contract fits. A free-joint root may own no geoms: its colliders can belong to
child links. Contact, release, bounds and containment must use the selected
object/part's collider ownership, including descendants within that scope.
An exact `geom_bodyid == root_id` comparison does not establish whole-object
ownership. Verify geom → link → assembly mapping and native collision filtering.

Reuse existing geometry readers before writing subtree walks or bounds code:
`robocommons.core.control.body_geom_ids`, `geoms_world_aabb` and `body_world_aabb`
operate on native MuJoCo model/data. Inspect their contracts and exclude visual
geometries when measuring contact surfaces. `geom_rbound` is a bounding-sphere
radius, not an axis extent or support height. A fixture's native support-part
geometry may expose a different API from a movable prop or whole assembly.

Prefer native semantic axes and exact sites/grasps when they fit. Root-to-site,
extremal colliders and receptacle sites are not universal outward axes. Bind a
body-local `affordance_name`, `semantic_geom_name` or `semantic_point_local`
with its measured axis, then use live transforms in both staging and judge.
`orient_affordance_to_base` / `affordance_faces_base` can apply that contract;
their agreement cannot independently identify a guessed handle. Use an informative
opposite/alternative control. Directions default to robot-base→chosen-workspace,
unless the request explicitly names another frame.

For labels, read relevant properties across eligible objects with the requested
face/frame and temporal scope. A side glyph does not necessarily change identity.
Initial selection does not add goal visibility/orientation to success.
[Readable faces](references/readable-face.md) covers camera-facing content;
[part forensics](references/part-forensics.md) covers unresolved geometry.
Native stable-pose candidates need settling verification; body-Z or a borrowed
quaternion is not proof of a flat, stable or readable pose.

When mounted and useful, `<framework>:inspect_visual_evidence` proposes visible parts/regions.
Ground its 2D point through the SAME camera's native depth/geometry into a local
part/site. Verify the mapping/axis and requested physical claim with native probes.
An API label or point is neither identity nor a feasible grasp; an occluded part
may need another observation, not rejection.

## Completion and handoff

Return the input packet identity, canonical selector/axis/property mapping,
native source/caller/arguments and measured distinguishing control. Include a
runnable reader or proposed task-local helper when relevant, code/schema changes
and dependent staging/judge/reach checks. Preserve other task-valid contacts;
a declared grasp is a candidate unless the request or measured constraint requires it.

State remaining ambiguity separately from policy observability, which belongs
to verifying-snapshots. The workspace owner consumes exact physical targets;
the predicate owner consumes the property/axis meaning. Neither receives an
unqualified acceptance claim from a semantic guess.
