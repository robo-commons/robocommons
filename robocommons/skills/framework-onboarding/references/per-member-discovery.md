# Descriptor members and native evidence

The current Protocol and merge logic in `robocommons/core/framework.py` are canonical.
Resolve only the member needed by the decision. Missing data is unknown; `None`
can mean a default, disabled feature or omitted validation depending on the
member. Inspect that caller rather than assuming all missing features behave alike.

| Member/seam | Native evidence and constraint |
|---|---|
| `is_target_env`, task/env bases | Inspect MRO and composition. The task class and class holding MuJoCo state can differ. |
| `instantiate_env` | Execute native example construction with its seed, action and observation configuration. |
| `build_from_config` | For registry/sampler construction, follow getter → config → sampler and emitted companion registration; inspect `build_env_from_registry` and the selected config. |
| `lifecycle_template` | Read native reset and first observation capture. Accepted names: reset_entrypoint, success_entrypoint, step_hook, stage_check_prefix, init_entrypoint, items_entrypoint, task_info_entrypoint; flag: reset_returns_super. Unknown keys fail. |
| `env_hooks` | ABI call fragments, not bare lifecycle names. A non-None override must provide every current key; an empty string opts a fragment out. Defaults contain framework-specific calls. |
| `placement_verbs` | Map native receiver/method contracts to IR op kinds. Partial mappings retain defaults; verify those defaults fit instead of adding native-source aliases. |
| `placement_setters` | Declare actual absolute-pose setters so static checks inspect the calls the task uses. |
| `physics_handle`, `resolve_body_id` | Follow the handles used by native step/render and instance managers. Distinguish root-body IDs, part IDs, scene instances and library keys. |
| `settle`, `step_physics` | Identify native update/control effects. Settling/recovery may move robots or reset poses; zero velocities alone are not rest/support evidence. |
| `emit_episode_spec`, `emit_companions`, `required_task_methods` | Follow the actual benchmark schema/loader. Read pose replay, abstract payloads and reset ordering; structural crawl cannot infer these semantics. |
| Observation capture/replay | Layout must precede the native saved observation. If the consumer applies recorded poses, reset must not resample them. Inspect emitted behavior rather than assume a compiler guard applies to free-form code. |
| Success consumer | Trace dispatch, cache, public info/accessor, termination option and policy/control/physics cadence in the selected consumer. A method's availability does not establish use. |
| `framework_imports`, `codegen_preamble`, `base_class_decl` | Native task examples or base-class contracts; expose the actual task class under its exported name. |
| `utility_modules`, `predicate_vocabulary` | Native support, placement, sampling, articulation, grasp, camera and property readers with useful callers. Inspect declared imports; predicates remain open to task-local extension. |
| `asset_root`, `preset_root`, `task_library_root`, `sandbox_pythonpath` | Resolve native package/resource roots; distinguish absent optional data from failed lookup. |
| `runtime_python`, `project_namespaces`, `repro_provenance` | Executable environment, native namespaces and actual determinism settings; paths alone do not freeze installed contents. |
| `camera_geometry`, `frame_conventions` | Source-backed camera/asset transforms and units, verified against live state and views. |
| `build_probe_env`, surface accessors | A small native construction with the required support/part; check its measured geometry and audit admission. |

Raw-body frameworks can reuse `robocommons.core.measured_prop.MeasuredProp`; inspect
its actual supported operations and limitations. The geometric audit admits
placeable props through `footprint_radius`/`footprint_radius_z`; a missing
wrapper field must not silently erase requested objects from validation.
Placement metadata records intended support/pose. Runtime success still needs
actual support/pose evidence independent of that bookkeeping.
