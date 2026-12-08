"""ToolDefinition schemas and registration for the MuJoCo scene tools.

Imports the handler functions from mujoco_scene_tools inside
:func:`register_mujoco_scene_tools`, so either module can be imported first
(mujoco_scene_tools re-exports the register function)."""
from __future__ import annotations

from contextlib import suppress

from robocommons.core.tool_registry import ToolDefinition, ToolRegistry


def register_mujoco_scene_tools(reg: ToolRegistry) -> list:
    """Register the live-scene tool surface. Returns registered names."""
    from robocommons.tools.mujoco_scene_tools import (
        _camera_state_handler,
        _check_collision_handler,
        _classify_prop_role_handler,
        _close_scene_handler,
        _eval_success_handler,
        _exercise_method_handler,
        _group_census_handler,
        _list_scenes_handler,
        _place_prop_handler,
        _sample_placements_handler,
        _render_snapshot_handler,
        _reset_scene_handler,
        _robot_state_handler,
        _scene_state_handler,
        _settle_handler,
        _spawn_scene_handler,
        _step_physics_handler,
    )
    _SID = {
        "scene_id": {
            "type": "string",
            # Terse on purpose: 15 of the 17 scene tools repeat this property.
            "description": "From mujoco_spawn_scene.",
        },
    }
    # Tool text must not steer another framework's author toward RoboEval names:
    # rebrand() swaps the brand, and lifecycle names come from the active descriptor.
    from robocommons.core.framework import rebrand
    try:
        from robocommons.core.framework import lifecycle_entrypoints
        _lc = lifecycle_entrypoints()
    except Exception:
        _lc = {}
    _succ = _lc.get("success_entrypoint") or "_success"
    _rst = _lc.get("reset_entrypoint") or "_on_reset"
    _chk = _lc.get("stage_check_prefix") or "_check_"
    # Derived from the sets place_beside uses, so the advertised tokens match the runtime.
    from robocommons.core.direction_semantics import (
        PLANAR_RELATIVE_TOKENS, RELATIVE_TOKENS)
    from robocommons.core.placement_ops._shared import _WORLD_DIRECTIONS
    _abs_dirs = "|".join(sorted(set(_WORLD_DIRECTIONS) - RELATIVE_TOKENS))
    _rel_dirs = "|".join(sorted(PLANAR_RELATIVE_TOKENS))
    # Gap tokens come from the runtime resolver, since a framework may override
    # them. Shown in canonical (increasing gap) order, with extra tokens appended.
    from robocommons.core.compiler.task_spec import gap_tokens as _gap_tokens
    from robocommons.core.measured_prop import _GAP_TOKENS as _GAP_ORDER
    _gaps = set(_gap_tokens())
    _gap_display = "|".join([t for t in _GAP_ORDER if t in _gaps]
                            + sorted(_gaps - set(_GAP_ORDER)))
    specs = [
        ToolDefinition(
            name="mujoco_spawn_scene",
            # The procedure lives in the skill; every turn re-pays these tokens.
            description=rebrand(
                "Spawn a LIVE MuJoCo scene from a RoboEval task class and "
                "get a persistent scene_id handle. Pass code= (authored "
                "task source), code_path= (the scratch .py draft) or module_path= (a reference-task module "
                "path) plus task_name= (the class name). To characterize a "
                "BARE ASSET (no task), pass asset_class= (the registered "
                "prop class name) — spawns a scratch scene for it; "
                "spawn it ONCE and reuse the scene_id."
            ),
            handler=_spawn_scene_handler,
            json_schema={
                "type": "object",
                "properties": {
                    "asset_class": {
                        "type": "string",
                        "description": (
                            "Prop class name to spawn as the only prop on a "
                            "bare support fixture, for "
                            "empirical method characterization (any class "
                            "registered in the active framework's asset "
                            "registry). Use this for asset research; no task "
                            "code needed."
                            # "Spawn once" is already in the tool description.
                        ),
                    },
                    "task_name": {
                        "type": "string",
                        "description": "Task class name to instantiate.",
                    },
                    "code": {
                        "type": "string",
                        "description": "Full Python source containing the class.",
                    },
                    "code_path": {
                        "type": "string",
                        "description": "Absolute .py draft path, as used by probe and validate.",
                    },
                    "module_path": {
                        "type": "string",
                        "description": (
                            "Importable module path OR an absolute .py file "
                            "path holding the class (alternative to code — "
                            "if you already wrote the file, pass its path "
                            "instead of re-sending the source)."
                        ),
                    },
                    "workspace": {
                        "type": "array",
                        "description": (
                            "Optional manifest-declared reachable bench region "
                            "[[x_lo, x_hi], [y_lo, y_hi]] (meters). When given, "
                            "placement free-region bounding is clamped to it — "
                            "pass the domain manifest's workspace so live "
                            "placements match validation. Omit = unbounded."
                        ),
                        "items": {
                            "type": "array",
                            "items": {"type": "number"},
                            "minItems": 2, "maxItems": 2,
                        },
                        "minItems": 2, "maxItems": 2,
                    },
                },
                "required": [],
            },
            tags=("mujoco", "scene"),
        ),
        ToolDefinition(
            name="mujoco_list_scenes",
            description="List open live scenes (scene_id, task, age).",
            handler=_list_scenes_handler,
            json_schema={"type": "object", "properties": {}, "required": []},
            tags=("mujoco", "scene"),
        ),
        ToolDefinition(
            name="mujoco_scene_state",
            description=(
                "Live prop poses, extents, static flags and hinge/slide state. "
                "interiors=true adds measured cavity interior_floor, center, "
                "extents, mouth and selected native body/clearance provenance. "
                "work_surfaces=true measures current "
                "labeled surface refs. part_geometry=true adds raw named geom "
                "candidates and completeness counts for one prop; cross-check with render/source."
            ),
            handler=_scene_state_handler,
            json_schema={
                "type": "object",
                "properties": {
                    **_SID,
                    "prop": {"type": "string",
                             "description": "Optional single prop name."},
                    # No description: the tool description already covers it.
                    "interiors": {"type": "boolean"},
                    "work_surfaces": {
                        "type": "boolean",
                        "description": "Include cached measured surface refs.",
                    },
                    "orientations": {
                        "type": "boolean",
                        "description": "Include orientation proposals with source and "
                                       "probability scope: analytic probabilities are "
                                       "quasistatic distributions; selection weights "
                                       "are preferences. Measured rests are prior "
                                       "observations. Verify this support by settling.",
                    },
                    "part_geometry": {
                        "type": "boolean",
                        "description": "Include raw named geoms for prop=.",
                    },
                },
                "required": ["scene_id"],
            },
            tags=("mujoco", "scene"),
        ),
        ToolDefinition(
            name="mujoco_group_census",
            description=(
                "Partition-aware scene readout: groups movable props by "
                "get_<partition_by>() (e.g. partition_by='color') and returns "
                "per-group membership, xy-centroid, intra-group spread, and the "
                "cross-group minimum centroid distance — normalized by footprint. "
                "Reason over GROUPS not points when verifying sorting/grouping "
                "tasks (≥2 members/group, groups compact + separated)."
            ),
            handler=_group_census_handler,
            json_schema={
                "type": "object",
                "properties": {
                    **_SID,
                    "partition_by": {
                        "type": "string",
                        "description": "Property dimension to group by "
                                       "(prop must expose get_<partition_by>).",
                    },
                },
                "required": ["scene_id", "partition_by"],
            },
            tags=("mujoco", "scene"),
        ),
        ToolDefinition(
            name="mujoco_place_prop",
            description=(
                "Place with native task primitives: on, beside, inside, "
                "position or stack. Direct pose writes may retain prior support "
                "or placement history; settle=true may settle only this prop. "
                "Prefer native semantic placement when changing support. "
                "Re-read the result; this is a local probe."
            ),
            handler=_place_prop_handler,
            json_schema={
                "type": "object",
                "properties": {
                    **_SID,
                    "prop": {"type": "string"},
                    "on": {"type": "string",
                           "description": "Surface prop name for place_on."},
                    "beside": {"type": "string",
                               "description": "Reference prop for place_beside."},
                    "inside": {"type": "string",
                               "description": "Container prop for "
                                              "place_inside (cavity-floor "
                                              "seat)."},
                    "stack": {
                        "type": "array", "items": {"type": "string"},
                        "description": (
                            "Support prop name(s) for stack_on — several "
                            "= saddle stack seated at the supports' "
                            "centroid on the highest support's top."
                        ),
                    },
                    "direction": {
                        # A 3-vector keeps explicit world/robot/viewer vectors
                        # expressible; relative tokens use directions.workspace.
                        "oneOf": [
                            {"type": "string"},
                            {"type": "array", "items": {"type": "number"},
                             "minItems": 3, "maxItems": 3},
                        ],
                        "description": (
                            f"{_abs_dirs}: WORLD axes. {_rel_dirs}: "
                            "RELATIVE TO THE VIEW FROM ROBOT BASE TOWARD THE "
                            "SELECTED WORKSPACE (mujoco_robot_state "
                            "directions.workspace); FAIL LOUD without an exact "
                            "workspace binding/base. Pass a measured 3-vector "
                            "for an explicitly different frame."),
                    },
                    "position": {
                        "type": "array", "items": {"type": "number"},
                        "description": "[x,y,z] for direct set_pose.",
                    },
                    "quat": {
                        "type": "array", "items": {"type": "number"},
                        "description": (
                            "[w,x,y,z]; authored code must pass position with "
                            "quat because the raw prop API may zero position."
                        ),
                    },
                    "gap": {
                        "type": "string",
                        "description": _gap_display,
                    },
                    "settle": {"type": "boolean"},
                    "face_base": {
                        "type": "boolean",
                        "description": (
                            "Yaw the selected affordance toward the robot base; "
                            "verify with robot state and affordance_faces_base."
                        ),
                    },
                    "affordance_name": {
                        "type": "string",
                        "description": "Exact declared grasp-site/joint name.",
                    },
                    "semantic_geom_name": {
                        "type": "string",
                        "description": "Exact geom cross-checked with "
                                       "part_geometry and render/source.",
                    },
                    "semantic_point_local": {
                        "type": "array", "items": {"type": "number"},
                        "minItems": 3, "maxItems": 3,
                        "description": "Last-resort object-local part XYZ, "
                                       "cross-checked against live geometry.",
                    },
                },
                "required": ["scene_id", "prop"],
            },
            tags=("mujoco", "scene", "write"),
        ),
        ToolDefinition(
            name="mujoco_sample_placements",
            description=(
                "Ranked candidate seats for a prop (score "
                "on measured facts, return top-N): relation on|beside|"
                "stack|inside against targets=[...] (stack accepts several "
                "supports). Each row: pose, per-cost breakdown "
                "(collision_depth / reach_deficit / support_overhang, "
                "meters, 0=best; unknown reach/satisfying=null), constraint verdicts. "
                "Pose restored after sampling; place the row you "
                "choose via mujoco_place_prop position=. When nothing "
                "satisfies, the best rows still return flagged "
                "satisfying=false with the binding cost named. "
                "Failures retain cavity, unclipped/reach-clipped regions, stance "
                "and prop aperture evidence; they concern this local setup. "
                f"In {_rst}() pass NO rng= — the funnel resolves the env's "
                "per-episode np_random; a literal default_rng(k) freezes "
                "every episode."
            ),
            handler=_sample_placements_handler,
            json_schema={
                "type": "object",
                "properties": {
                    **_SID,
                    "prop": {"type": "string"},
                    "relation": {
                        "type": "string",
                        # Kept on the parameter schema rather than the top-level
                        # tool description, which has a tight character budget.
                        "description": "on|beside|stack|inside. `inside` "
                                       "seats on the measured cavity floor "
                                       "and returns `mouth` — the world "
                                       "directions that admit this prop at "
                                       "the current joint state. mouth=[] is "
                                       "SEALED: no row satisfies whatever the "
                                       "costs say; open the joint (set_state) "
                                       "and re-sample.",
                    },
                    "targets": {
                        "type": "array", "items": {"type": "string"},
                        "description": "Support/reference prop name(s); "
                                       "stack accepts several supports.",
                    },
                    "n": {
                        "type": "integer",
                        "description": "Rows to return (default 8; 4N "
                                       "candidates sampled).",
                    },
                    "constraints": {
                        "type": "object",
                        "description": "Per-cost max bound, e.g. "
                                       "{\"collision_depth\": 0.0}.",
                    },
                    "seed": {
                        "type": "integer",
                        "description": "Optional rng seed — preview the "
                                       "distribution a seeded init spec "
                                       "will draw.",
                    },
                },
                "required": ["scene_id", "prop", "relation", "targets"],
            },
            tags=("mujoco", "scene"),
        ),
        ToolDefinition(
            name="mujoco_step_physics",
            description="Advance physics n_steps (observe dynamics mid-flight).",
            handler=_step_physics_handler,
            json_schema={
                "type": "object",
                "properties": {
                    **_SID,
                    "n_steps": {"type": "integer", "description": "1-5000."},
                },
                "required": ["scene_id"],
            },
            tags=("mujoco", "scene", "write"),
        ),
        ToolDefinition(
            name="mujoco_settle",
            description=(
                "Settle the whole scene through the active framework; native "
                "recovery may move objects. Returns settle_steps, converged and "
                "prop states; strict=true raises on non-convergence. Re-read "
                "poses, contacts and invariants. Convergence is not goal success: "
                "validate_task_draft replays the matching candidate/schema "
                "through reset, goal staging, scene settle and hold."
            ),
            handler=_settle_handler,
            json_schema={
                "type": "object",
                "properties": {
                    **_SID,
                    "max_steps": {"type": "integer"},
                    "strict": {"type": "boolean"},
                },
                "required": ["scene_id"],
            },
            tags=("mujoco", "scene", "write"),
        ),
        ToolDefinition(
            name="mujoco_check_collision",
            description=(
                "is_colliding(prop_a, prop_b) on the live scene — the "
                f"primitive {_succ}() predicates compose."
            ),
            handler=_check_collision_handler,
            json_schema={
                "type": "object",
                "properties": {
                    **_SID,
                    "prop_a": {"type": "string"},
                    "prop_b": {"type": "string"},
                },
                "required": ["scene_id", "prop_a", "prop_b"],
            },
            tags=("mujoco", "scene"),
        ),
        ToolDefinition(
            name="mujoco_robot_state",
            description=(
                "Current robot configuration, contacts, fixed-geometry clearance and native-point IK. "
                "mechanical uses the SAME centroid/bound-joint solver as validation; "
                "call after each candidate placement/settle and at initial AND goal "
                "with the same base. False is a failed finite search, None is unknown. "
                "stance_proposal is partial construction evidence, not acceptance. "
                "base_pos is the actuated-tree root, not necessarily the arm mount or TCP; "
                "descriptor_base identifies the native base. HORIZONTAL reach estimates "
                "and EXTERIOR-top workspace rectangles are proposals, not IK proof. "
                "For cavity placement use relation=inside sampling. "
                "include_interactions=true opts into slower experimental part/grasp "
                "probes; grasp_feasible and outward do not certify semantic binding "
                "or task impossibility from a current-stance failure. "
                "face_base / orient_affordance_to_base require a grounded part axis. "
                "directions.workspace uses robot-base toward chosen workspace; "
                "robot is base yaw, world is fixed axes. Missing evidence stays unknown."
            ),
            handler=_robot_state_handler,
            json_schema={
                "type": "object",
                "properties": {**_SID, "include_interactions": {
                    "type": "boolean", "default": False,
                    "description": "Opt into experimental part/grasp probes; mechanical evidence is always returned."}},
                "required": ["scene_id"],
            },
            tags=("mujoco", "scene"),
        ),
        ToolDefinition(
            name="mujoco_camera_state",
            description=(
                "Numeric extrinsics of the scene's observation camera (the "
                "RIG camera when the robot carries one): world position, "
                "forward/face direction unit vectors, depression angle, "
                "fovy, and `readable_face_dir` (the SEATABLE direction a "
                "grounded prop's label should face). `directions.viewer` is "
                "for visual/readability reasoning only; spatial relative "
                "placement uses mujoco_robot_state directions.workspace. "
                "Viewer front = toward the camera; top/bottom = image-up, NOT "
                "world +z on a tilted rig. Framework-routed; extrinsics=None "
                "without a camera "
                "module, directions.viewer still observed when a camera "
                "exists."
            ),
            handler=_camera_state_handler,
            json_schema={
                "type": "object",
                "properties": {**_SID},
                "required": ["scene_id"],
            },
            tags=("mujoco", "scene"),
        ),
        ToolDefinition(
            name="mujoco_eval_success",
            description=(
                f"Evaluate the task's {_succ}() on the CURRENT live state, "
                f"tracing only {_chk}* methods actually executed by that call. "
                "Does not execute dormant checks or infer unobserved history."
            ),
            handler=_eval_success_handler,
            json_schema={
                "type": "object",
                "properties": {**_SID},
                "required": ["scene_id"],
            },
            tags=("mujoco", "scene"),
        ),
        ToolDefinition(
            name="mujoco_render_snapshot",
            description=(
                "Render the current state through the selected framework rig to PNG (written under "
                "ROBOCOMMONS_RUNS_DIR/scene_snapshots/). Returns the path — "
                "read the image to visually verify the layout matches "
                "intent (VLM verification loop)."
            ),
            handler=_render_snapshot_handler,
            json_schema={
                "type": "object",
                "properties": {
                    **_SID,
                    "label": {"type": "string",
                              "description": "Filename tag (e.g. 'goal')."},
                    "from_keyframe": {
                        "type": "boolean",
                        "description": (
                            "Default false: observe the current live state. "
                            "True explicitly rewinds to a retained settle keyframe; "
                            "fails if unavailable. Re-read state after a rewind."
                        ),
                    },
                },
                "required": ["scene_id"],
            },
            tags=("mujoco", "scene"),
        ),
        ToolDefinition(
            name="mujoco_reset_scene",
            description="env.reset() — back to the task's initial state.",
            handler=_reset_scene_handler,
            json_schema={
                "type": "object",
                "properties": {**_SID},
                "required": ["scene_id"],
            },
            tags=("mujoco", "scene", "write"),
        ),
        ToolDefinition(
            name="mujoco_exercise_method",
            description=(
                "Exercise a prop's method across a parameter grid in one "
                "call and read back the behavior — the empirical way "
                "to learn an UNSEEN asset's novel API (e.g. the methods "
                "an asset probe lists under requires_agent_probe). "
                "Each kwargs_grid cell is {'args': [...], 'kwargs': {...}} "
                "or a plain kwargs dict. Follow with mujoco_settle + "
                "mujoco_scene_state / mujoco_render_snapshot to observe "
                "physical consequences."
            ),
            handler=_exercise_method_handler,
            json_schema={
                "type": "object",
                "properties": {
                    **_SID,
                    "prop": {"type": "string"},
                    "method": {
                        "type": "string",
                        "description": "Public method name on the prop.",
                    },
                    "kwargs_grid": {
                        "type": "array",
                        "items": {"type": "object"},
                        "description": (
                            "Up to 12 cells; each a kwargs dict or "
                            "{'args': [...], 'kwargs': {...}}."
                        ),
                    },
                },
                "required": ["scene_id", "prop", "method"],
            },
            tags=("mujoco", "scene", "auto_discovery"),
        ),
        ToolDefinition(
            name="mujoco_classify_prop_role",
            description=(
                "Inspect a prop's native physics role without changing the live scene. "
                "Reports a structurally fixed body chain (collidable_pinned), or lifts "
                "its free base in copied MuJoCo data and measures a gravity drop "
                "(kinematic_dynamic). Returns the evidence basis and probed body. "
                "Missing handles, constrained/articulated motion, blocked lift, or an "
                "inconclusive/failed probe return an explicit error, not a pinned guess. "
                "This native probe does not certify placement or framework per-step behavior."
            ),
            handler=_classify_prop_role_handler,
            json_schema={
                "type": "object",
                "properties": {
                    **_SID,
                    "prop": {
                        "type": "string",
                        "description": "Prop name in the scene.",
                    },
                },
                "required": ["scene_id", "prop"],
            },
            tags=("mujoco", "scene", "auto_discovery"),
        ),
        ToolDefinition(
            name="mujoco_close_scene",
            description="Free the scene handle (8-scene cap per process).",
            handler=_close_scene_handler,
            json_schema={
                "type": "object",
                "properties": {**_SID},
                "required": ["scene_id"],
            },
            tags=("mujoco", "scene"),
        ),
    ]
    names = []
    for spec in specs:
        # Idempotent across reloads, like the other register_* functions.
        if reg.has(spec.name):
            reg.unregister(spec.name)
        # ToolDefinition is frozen, so rebrand via replace(); assignment would
        # raise into the suppress and silently skip it.
        with suppress(Exception):
            import dataclasses
            spec = dataclasses.replace(
                spec, description=rebrand(spec.description))
        reg.register(spec)
        names.append(spec.name)
    return names
