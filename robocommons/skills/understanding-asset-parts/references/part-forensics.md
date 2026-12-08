# Resolve a part when metadata is insufficient

Use the actual asset's XML/native construction and compiled model. Additional
URDF, texture or geometry inspection should answer the unresolved identity/axis
question, not become a compulsory asset inventory.

## MJCF and live evidence

Read body, geom, site, material, texture and inherited `<default>` declarations.
Visual/collision membership is asset-specific: group names, body location or raw
color alone do not establish it. Inspect contact filtering and explicit pair
configuration; confirm contact behavior in the compiled state. A named texture
supports an appearance hypothesis but does not show which pixels are visible.

Match the candidate part to `<framework>:mujoco_scene_state(part_geometry=true)` and an
informative `<framework>:mujoco_render_snapshot`. Visual geoms can live in welded children;
the same geom may serve appearance and contact.

## Optional native sibling description

When a sibling URDF exists, link live joint → driven body → URDF child link;
visual names and declared axes/limits can recover semantics lost in conversion.
The live compiled model determines available motion. Do not promise a joint from
source that the actual scene does not contain.

Use `<framework>:mujoco_exercise_method` or a native control to discriminate the binding,
then read state after required updates/settling and inspect the relevant view.
Keep the exact selector, local axis, source mapping and observed limitation.
