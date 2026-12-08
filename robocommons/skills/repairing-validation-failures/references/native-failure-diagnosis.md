# Diagnose the native failure before changing the task

Use the relevant section for the returned failure. These are distinguishing checks,
not a fixed retry sequence. Keep the full request and failed packet immutable.

Locate the failing implementation before assigning blame: a generated sampler's
exception is a task-construction failure; a wrong bound/contact owner is a reader
failure; a wrong boolean dependency is a predicate failure; an unrelated target is
a scope question. Claim a host/MuJoCo defect only after reproducing it through its
native API independently of the disputed RoboCommons reader or generated reset. A
plausible goal image cannot establish any unexecuted phase or another seed's state.

## Import, constructor or companion failure

Read the traceback to the actual caller/receiver in the configured interpreter.
Separate missing installed assets/packages from authored class, accessor or path
assumptions. Preserve native dependency pins; a missing optional compiler binding
can route to task-local native authoring without dropping its unsupported clause.
The resolving-native-contracts skill owns the concrete class, registry/config and companion contract.
Ship referenced task-local resources beside the exported module and resolve them from
its location. A scratch file or harness-injected replacement class does not establish
that the exported task works. Imports outside the `robocommons.core` runtime layer require
native equivalents or task-local code; moving an import into the host is not a repair.

Check model/data access against the actual receiver and native active-batch API.
A missing `mj_datas` does not mean the model lacks simulation data: a native or
composed receiver may expose `mj_model` with `current_data`. Do not assume batch zero,
cache pre-reset data, or invent accessor aliases in the host to match authored code.
Verify the setter's effect after native update/reset before measuring geometry or IK.

## Initial reset versus goal continuation

An ordinary seeded reset initializes the episode, settles its starting state, then
records reset-relative poses and history. Native reset ordering must preserve that
published state. Goal staging transforms the current episode's goal-owned state;
it must not call initial reset, resample the start, recapture baselines or clear
sticky invariant violations. Check a previously violated invariant still fails after
staging and after subsequent success reads. Initial and goal may share placement
helpers, but they must not share episode initialization side effects.

Inspect every successful return from reset, including fallback and exhausted-search
branches. Each must establish all required settled support, separation and task
constraints. A highest-scoring failed layout is still failed; a false validity flag
cannot accompany normal reset completion. On exhaustion raise a diagnostic naming
the seed, rejected constraint and measured best residual. Preserve deterministic
RNG, bounded retries and native reset semantics; fix the sampler/configuration and
revalidate the failed seed rather than bypassing its guard.

Synthetic positive history is evidence about monitor logic only. Preserve violated
invariants even when the verifier supplies synthetic goal history; never change the
normal reset/step/success path to make a staging test pass.

## Collision, support, orientation or goal hold

Inspect the offending body/geom pair, signed distance, pose, contacts and velocities
at the reported seed/endpoint. Measure the actual collision geometry and its local
frame; visual extents or body-origin height alone do not establish a valid seat.
Read `interior_observation` method, collision representation and verification scope.
An inferred cavity, including a ray-supported floor, does not certify empty contact
volume. For a disputed containment result, independently compare container-owned
collision geometry with the reader's floor and bounds. Verify that rays actually
hit the container rather than occupants or a lid, that contacts resolve to their
movable root, and that rotated mesh bounds reflect native collision vertices rather
than a rotated enclosing box. Hold qpos/qvel fixed while comparing readers; then
exercise an established outside/unsupported control before changing a helper or
tolerance. Restore any scratch diagnostic state before full validation.
Compare the whole object with the usable region and isolate the disputed contact
pair from lids, supports and automatic recovery. AABB extents describe one
frame; their smallest axis is not a lower bound over all rotations. Finite failed
poses or drops show observed non-fit, not global impossibility. An all-orientation
claim needs a verified geometric bound (for example, an inscribed sphere in the
object's collision convex hull bounds directional width) or a native certified
resource with matching geometry, frame and scope. Otherwise report the tested poses
and remaining uncertainty. When a fixed binding contradicts such a bound, report
that exact conflict; preserve the literal predicate. A valid impossibility argument
does not establish the rejected candidate's other predicates or sequence semantics.
Sample usable surface/cavity regions accounting for oriented object extent. Use native
stable poses and semantic axes, with reset-relative orientation measured after settling.

A direct native pose setter may retain earlier support or placement history; use the
host's semantic placement API when changing support and inspect its measured result.
An object-level settle is a local probe: whole-scene settling may recover or reposition
objects. Compare matching episode state and operation order before blaming the harness.
Use `<framework>:validate_task_draft` on the matching candidate and schema to replay reset, goal
staging, native scene settle and hold; reuse existing receipts when sufficient.

Treat orientation, containment, supporting contacts, applicable reach and sustained
success as separate checks. Reapply the native staging/settling sequence and measure
which body moves during hold. Zeroed velocities, frozen bodies, restored goal states,
removed collisions or wider thresholds cannot substitute for physical stability.
A tolerance correction needs native numerical/geometry evidence and boundary controls;
it must preserve the requested relation and the established validation standard.

## Reach and shared robot/workspace configuration

Read the failed target, world point, solver and realized robot base/mount. Compare
initial and goal with one supported configuration. Changing only one endpoint or
repeating a sample under an unchanged restrictive constructor is not a new hypothesis.
Inspect native base, mount and workspace options; verify reconstruction and reset
actually apply the permitted change. Preserve calibration and support geometry.

Distinguish movable task objects, required articulation targets and fixtures observed
only by an invariant. A native fixture can contain a free joint and enter a generic
centroid census even when no manipulation is requested. Preserve the fixture condition;
report the request/body/selector evidence for a validation-scope mismatch rather than
moving an unrelated fixture, clearing a required interaction flag or hiding its check.
`interaction_required` controls part-position reach; it does not erase movable-object
centroid checks or prove contact history. Point IK failure does not prove global motion
impossibility, and a point-IK pass does not prove grasp or connected motion.

## Close the evidence loop

Record one compact comparison: failed claim and packet → changed premise → native
measurement → integrated validation result → remaining unknown. Link full traces,
state and images. A new failure after a boot fix is newly reached evidence, not proof
that the boot fix failed. Retain every attempt; claim only the checks actually run on
the final bytes. Broader semantic quality and policy performance remain post-hoc scope.
