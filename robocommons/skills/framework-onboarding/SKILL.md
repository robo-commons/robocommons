---
name: framework-onboarding
description: "Onboards (registers) a MuJoCo-backed simulation framework into RoboCommons: completes the crawled robocommons_descriptor.py and domain manifest from the framework's own source and executable evidence, and finishes only when the onboarding gate passes. Use when asked to onboard, register or integrate a framework or repo (for example RoboCasa), or when a domain's descriptor is missing or still has TODO(crawl) stubs; robocommons.cli.author launches it automatically before authoring. Not for authoring tasks in an already-registered framework (robocommons-task-authoring)."
---

# Framework onboarding

Input: `$ARGUMENTS` is the domain manifest path, followed by the gate report
when `robocommons.cli.author` launched this session. Deliverables live beside the
manifest: `robocommons_descriptor.py` and `manifest.yaml`. Native source is
read-only; when launched by the CLI, permissions allow writes only in the
manifest's directory and temp.

Commands use `"$ROBOCOMMONS_MCP_PYTHON"` (the framework's interpreter) with the
robocommons checkout on `PYTHONPATH`; the CLI sets both. Elsewhere, use the
framework's interpreter with `PYTHONPATH=<robocommons checkout>`.

Copy this checklist into your notes and keep it current:

```
- [ ] Step 0  gate run; stop here if ok
- [ ] Step 1  native evidence gathered for each gap
- [ ] Step 2  manifest pointers correct, draft regenerated if they changed
- [ ] Step 3  each gap resolved in the descriptor
- [ ] Step 4  gate green and boot probe run (or structured decline)
```

## Step 0: run the gate first

```bash
"$ROBOCOMMONS_MCP_PYTHON" -m robocommons.frameworks.onboarding.auto_register <manifest>
```

Run it; do not read it first. It generates the descriptor when none exists
(deterministic crawl), validates and activates it, and prints
`{"ok", "spec", "gaps"}`. The CLI decides whether to launch this session from
the same check. `"ok": true` means stop: report the spec, with no subagents
and no edits. Otherwise each gap names a member to resolve, and the
`[auto_register]` stderr lines name missed example roots and rejected
members.

## Step 1: gather native evidence for the gaps

Read the gap list, the draft and every `# TODO(crawl):` comment in it. If the
CLI re-crawled a descriptor from an older crawl format, the previous one sits
beside it as `robocommons_descriptor.py.prev`: reuse members it completed where the
new draft still has stubs, and keep the new file's `CRAWL_FORMAT` line. Then
collect facts with file:line evidence from the framework's own source,
examples and tests, never from prior knowledge. For an unfamiliar framework,
run these as parallel Explore subagents, each with a narrow question:

| Seam | Discovers | Feeds |
|---|---|---|
| Boot path | Canonical headless construction from native examples/tests: constructor kwargs, seed, action/observation config; or the config-registry / `make()` paradigm | `instantiate_env` / `build_from_config`; `framework_example_roots` |
| Env lifecycle | Base `reset()` end to end: where the first observation is captured; settle/step utilities; raw physics handle | `lifecycle_template` ordering, `settle`, `step_physics`, `physics_handle` |
| Success read | Measurement methods on props/env, pose getters, body-id resolution | `predicate_vocabulary`, `resolve_body_id`, `MeasuredProp` pointers |
| Eval plugs | The native evaluation consumer: episode schema, recorded-pose replay, abstract task methods | `emit_episode_spec` / `emit_companions` / `required_task_methods` |

Resolve ambiguity empirically: import the class or boot a minimal env in a
`/tmp` scratch script, not by reading longer.

## Step 2: fix manifest pointers before hand edits

The crawl reads `metadata.framework_env_class`, `framework_task_class`,
`framework_prop_classes`, `framework_surface_class`,
`framework_object_manager` and `framework_example_roots`. Example roots that
start with `./` or `../` resolve against the manifest's directory; other
relative roots resolve against the robocommons checkout (the directory containing
`robocommons/`). If Step 1 shows a pointer is wrong or a useful boot example is
missing, fix the manifest, delete `robocommons_descriptor.py`, and re-run the Step 0
gate. Regeneration discards hand edits, so finish this step first.

## Step 3: resolve each gap in the descriptor

- **Raising `TODO(crawl)` stub**: implement it from Step 1 evidence, or delete
  the method when it is optional and the framework lacks the capability.
  Capability probes treat any callable member as supported, so a stub that
  raises is a false advertisement. `validate_descriptor` rejects a missing
  required member, so deleting one shows up at Step 4.
- **`sandbox_pythonpath`**: the directory on `sys.path` that holds the
  framework's top-level package, computed at call time (see the crawled
  `find_spec` form), never a user-absolute literal.
- **Fail-open `return None  # TODO(crawl)` rows** mean the feature is off. Fill
  one only when evidence shows the framework has it; `utility_modules`,
  `task_library_root` and `asset_root` improve authoring when they exist.
- Member semantics and evidence sources:
  [per-member discovery](references/per-member-discovery.md).

If a required member cannot be discovered for this framework, do not invent
it. Finish with status `declined`, naming the member, the evidence gathered
and why it cannot be satisfied. When the cause is how the framework builds its
scene (a hard-coded arena, a physics handle discovery cannot reach, several robot roots, a
scene built outside Python), say that it needs a hand-written descriptor; the
route is in docs/framework_onboarding.md ("Write a descriptor by hand").

## Step 4: gate loop, then boot probe

```bash
"$ROBOCOMMONS_MCP_PYTHON" -m robocommons.frameworks.onboarding.auto_register <manifest>
```

Fix what it reports and re-run until `"ok": true`; this is the exact check the
CLI applies after the session. Its `optional_capabilities` lists which optional
members the descriptor provides; each missing one takes the generic fallback
stated in `OPTIONAL_MEMBERS` (`robocommons/core/framework.py`). Implement one only
when Step 1 evidence shows the framework has it natively. Then exercise the boot once in a fresh `/tmp`
script: resolve the printed spec with `robocommons.core.framework.resolve_framework`,
call `instantiate_env` (or `build_from_config`) on the env/task class with
`seed=0`, and confirm `physics_handle(env)` is not None. A green gate with a
failing boot is not onboarded.

Finish with status `onboarded` and a summary: spec, final gate output, each
hand-completed member with its evidence (file:line), and members left off.

## Anti-patterns (each has burned a real session)

- Hardcoded asset names, color maps or coordinates in the descriptor or
  manifest; measure live or derive from the registry.
- Filesystem-root members that raise; return None so consumers fail open.
- An `instantiate_env` that swallows an error and boots a different env: it
  validates a substitute as if it were the candidate.
- `lifecycle_template` hook names mapped onto native hooks whose real
  signatures take extra positional arguments; compiled tasks become
  unresettable.
- Editing native source or the compiler to fit; adapter glue belongs in the
  descriptor.

## References

- Protocol, `OPTIONAL_MEMBERS` (optional members with their fallbacks) and
  `validate_descriptor`: `robocommons/core/framework.py`
- Complete hand-written descriptors: `robocommons/frameworks/roboeval/descriptor.py`,
  `robocommons/frameworks/libero/descriptor.py`,
  `robocommons/frameworks/molmospaces/descriptor.py`
- Raw-body frameworks with no prop classes: `MeasuredProp` in
  `robocommons/core/measured_prop.py`
- Crawl and gate: `robocommons/frameworks/onboarding/descriptor_crawl.py`,
  `robocommons/frameworks/onboarding/auto_register.py`

Domains use `robocommons_descriptor.py` resolved by
`robocommons.frameworks.onboarding.auto_register.descriptor_path`; edit that
file instead of creating a second descriptor.
