# Manifest and execution evidence

## Manifest shape

Use an existing `robocommons/domains/*/manifest.yaml` for structure, then fill native
identities and measured/permitted configuration for this framework. A minimal
shape is:

```yaml
domain: <domain>
description: <context>
framework: <module>:<Descriptor>
assets:
  - class: <native registered class>
    role: <requested role>
```

Counts, workspace bounds, constraints and optional `xml_path` entries come from
the request and discovered framework. Do not copy another domain's fixture,
coordinates, color population or capability claims.

## Match the check to the claim

These are distinct scopes, not compulsory chronological rungs:

| Claim | Existing check or execution |
|---|---|
| Adapter shape | `robocommons.core.framework.validate_descriptor(descriptor_spec)` |
| Manifest/selection | `robocommons.domains.manifest.loader.load_manifest(path)`; inspect the resolved framework and registered assets |
| Optional compiler path | Emit/execute a task using the selected descriptor and inspect unsupported/default ABI fragments; AST success alone is not runnable code |
| Native task foundation | Source-backed constructor or `robocommons.core.task_runtime.open_task(packet, seed=..., render=...)`; reset/live-state evidence |
| Scene measurements | `<framework>:mujoco_spawn_scene`, relevant native control/state reads, `<framework>:mujoco_render_snapshot` |
| Mechanical draft result | `<framework>:validate_task_draft` on exact code/schema, preserving failure evidence |
| Named-consumer compatibility | Load exported episode/task through the native evaluation consumer; execute its reset/observation/language/action/step/success contract |

For native consumer execution, inspect the host framework’s evaluation entrypoint
and the emitted native task/config registration (for example, MolmoSpaces
`JsonEvalTaskSampler` or LIBERO’s BDDL environment loader). Feed
the actual exported artifacts and declared resources. Confirm the episode runs
rather than skips, preserves recorded poses when replay is intended, starts
unsolved, resets history, and reproduces a repeated seed while varying permitted
state under another seed. A fresh scratch bootstrap does not prove this round-trip.

### Framework-Specific Consumer Notes

- **LIBERO**: Retrieve the matching concrete problem from native `TASK_MAPPING` (the `register_problem` decorator returns `None`) and subclass it with its arena loaders. Keep the BDDL problem token, `_assert_problem_name` and exported class consistent; validation never composes or renames a replacement class. Read language from the native parser's `language_instruction` tokens in an explicit native property. Declare `ROBOCOMMONS_BDDL_FILE` and deliver its file using `ROBOCOMMONS_RUNTIME_FILES`; a scratch-only BDDL is an incomplete export.
- **MolmoSpaces**: Read model/data via `mj_model` and `current_data` (do not assume `mj_datas[0]`). Custom bundles declare a task-local native `RoboCommonsPredicateTaskConfig` through `episode_spec.task.task_config_cls` and use `robocommons.frameworks.molmospaces.export.open_exported_task`. Preserve authored config fields; do not mutate `TASK_CLASS_TO_CONFIG_CLASS` or register on import. Use `_ROBOCOMMONS_SCENE` or preset/scene-prop hints for authored scene construction, and set `ROBOCOMMONS_CONFIG_NAME` only for a real native experiment.

Record the selected consumer/configuration and how it obtains success. Inspect
termination flags, info fields, cached values and callback cadence actually used;
do not infer them from a different policy implementation. A no-op action tests
the interface, not task completion. Interaction feasibility and learned-policy
competence remain separate claims.

A full `python -m robocommons.cli.author --domain ... --prompt ...` run launches
a live model session. `--pre-resolved-goals` resolves interpretation, not free
local code generation. Use it only within the allocated evaluation/setup scope;
structural tests and descriptor checks do not substitute for its observed result.
