# Labels and readable directions

Separate an object's identifying property from an instruction to show that
property at the goal. Eligibility follows the requested label/face/frame across
all qualifying bodies. Factory IDs and variable names are state handles, not
semantic selectors. Inspect the native factory's relevant labels/materials and
their readers; a different side glyph need not identify a different object.

Use a declared `@authoring_idiom` when its actual contract fits. For the shared
camera-facing path, `<framework>:mujoco_camera_state.readable_face_dir` is the seatable
readability direction; raw optical `face_dir` differs. The asset's local labeled
axis must come from native metadata or measured geometry. Transform that axis
with the live pose and verify it after settling.

Ordered readable arrangements use the declared viewer frame
(`directions.viewer.right` on the shared path). Spatial front/back/left/right
instead uses `directions.workspace`, derived from live robot-base→selected-
workspace geometry unless the request names another frame. Do not substitute a
camera direction for a robot-relative relation or save world constants in a judge.

If no idiom exists, derive and test the task-local relation from measured native
state; declare a new helper in `novel_relations` with its binding.
A native facing/readability boolean may measure normals or glyph orientation
without accounting for occlusion. Inspect actual policy pixels independently.

Selection needs a usable cue under the declared observation/action contract,
including supported active perception where applicable. Initial label identity
does not create an unrequested goal-facing requirement; later placement can
legitimately obscure it. Test matching alternatives and nonmatching substitutions
without changing the request's temporal scope. verifying-snapshots owns the
separate visibility conclusion.
