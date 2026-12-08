"""Static checks on a task's schema and code, run without simulation.

The phase checks in ``pipeline.py`` call most of these, and ``runner.py``
calls ``schema_shape_error`` and ``normalize_framework_imports`` before the
phases. The AST checks compare the task schema with the code. Each
``*_error`` function returns a message for the author, or ``""``.

Sections, in order:

- Schema shape and forbidden code text: ``schema_shape_error`` and the
  patterns phase 1 rejects.
- Interaction witnesses: which goal rows require the robot to interact, the
  targets the probes measure, and the checks on them.
- History latches: the success path must remember a witnessed contact or an
  invariant violation.
- Directions and orientation: named-part axes, robot-relative ``beside``
  staging, flat starts for flips, reset-relative directions.
- Schema facts the phase checks read: intent text, cavity assets, declared
  classes, scene bindings and factory names.
- Framework import rewrites applied to code before validation.
- Shared helpers: goal rows, and the methods reachable from an entry point.
"""
from __future__ import annotations

import ast
from contextlib import suppress
import json
import logging
import re
from typing import Any, Dict, List, Optional, Tuple


# ── Schema shape and forbidden code text ─────────────────────────────────────


logger = logging.getLogger("robocommons.validation.pipeline")  # same logger as pipeline.py


_SCHEMA_ROW_SHAPE = {
    "assets": "{cls, handle_name, count, role, properties{xml_path} for donors}",
    "predicates": "{kind, name, references, params}",
    "invariant_predicates": "{kind, name, references, params}",
    "goal_conditions": "{kind, name, references, params}",
}


def schema_shape_error(schema: Any) -> str:
    """Return the first malformed task-schema field, or ``""`` when valid."""
    if schema is None:
        return ("schema missing: pass the task_plan schema object "
                "(assets + predicates, each a list of objects)")
    if not isinstance(schema, dict):
        return f"schema must be an object, got {type(schema).__name__}"
    for key, shape in _SCHEMA_ROW_SHAPE.items():
        if key not in schema:
            continue
        rows = schema[key]
        if not isinstance(rows, (list, tuple)):
            return f"schema.{key} must be a list of objects, got {type(rows).__name__}"
        for i, row in enumerate(rows):
            if not isinstance(row, dict):
                return (f"schema.{key}[{i}] is a {type(row).__name__}, "
                        f"expected an object {shape}")
            if key == "assets":
                continue
            path = f"schema.{key}[{i}]"
            for marker in ("interaction_witness", "interaction_required"):
                if marker in row:
                    return f"{path}: move {marker} into params (boolean true/false)"
            params = row.get("params", {})
            if not isinstance(params, dict):
                return f"{path}.params must be an object"
            for marker in ("interaction_witness", "interaction_required"):
                if marker in params and not isinstance(params[marker], bool):
                    return f"{path}.params.{marker} must be a boolean"
            if params.get("interaction_required") is False and _is_interaction_witness(row):
                return f"{path}: interaction history cannot declare interaction_required=false"
            if "semantic_geom_names" in params:
                return (f"{path}: semantic_geom_names is unsupported; bind a native "
                        "affordance_name for the part, or one semantic_geom_name "
                        "per witness. Keep legitimate alternative contacts in the judge.")
            for selector in ("affordance_name", "semantic_geom_name"):
                if selector in params and (
                        not isinstance(params[selector], str) or not params[selector].strip()):
                    return f"{path}.params.{selector} must be a non-empty string"
    return ""


# Phase 1 rejects code containing these.
# The registry import is assembled from tokens so this file does not contain it.
_FORBIDDEN_PATTERNS: Tuple[Tuple[str, str], ...] = (
    (" ".join(["from", "robocommons.conditionals.registry", "import", "call"]),
     "use direct predicate methods, not registry.call(...)"),
    ("physics.forward()",
     "use settle_environment(max_steps=...), not physics.forward()"),
    ('call("',  # `call("name", ...)` invocation
     "use direct predicate methods, not registry.call(...)"),
    ("success_termination.func",
     "schema field success_termination was dropped — do not reference it"),
)


# ── Interaction witnesses ────────────────────────────────────────────────────


def _is_interaction_witness(row: Dict[str, Any]) -> bool:
    """True if the row is an interaction witness: a fact about how the goal was reached.

    Marked by ``params.interaction_witness`` or a kind such as
    ``*_using_tool``. A staged goal state cannot prove such a fact.
    """
    params = row.get("params")
    if isinstance(params, dict) and params.get("interaction_witness") is True:
        return True
    kind = str(row.get("kind") or "").lower()
    return bool(re.search(r"(?:^|_)(?:using|used_as|with)_tool(?:_|$)", kind))


def _interaction_rows(schema: Optional[Dict[str, Any]]) -> list[dict]:
    """Goal rows plus the invariant rows that are interaction witnesses."""
    rows = _goal_rows(schema)
    if isinstance(schema, dict):
        rows += [row for row in (schema.get("invariant_predicates") or [])
                 if isinstance(row, dict) and _is_interaction_witness(row)]
    return rows


def _requires_interaction(row: dict) -> bool:
    """Whether the row requires the robot to interact.

    True for a witness or ``interaction_required=True``; without the flag,
    true for an articulated goal. Every interaction check uses this rule.
    """
    params = row.get("params") or {}
    if not isinstance(params, dict):
        return False
    if _is_interaction_witness(row):
        return True
    if "interaction_required" in params:
        return params["interaction_required"] is True
    # Without the flag, an articulated goal counts as an interaction.
    return _is_articulated_goal(row)


def _is_articulated_goal(row: dict) -> bool:
    from robocommons.core.compiler.constraint_templates import get_template, SpatialClass
    spatial_class = row.get("spatial_class")
    if not spatial_class:
        try:
            spatial_class = get_template(str(row.get("kind") or "")).spatial_class
        except ValueError:
            return False
    return spatial_class == SpatialClass.ARTICULATED_STATE


def _interaction_prop(params):
    """The prop named by ``prop``, ``articulated`` or ``object`` (without ``self.``).

    None if no key names one or the keys disagree.
    """
    values = {value.removeprefix("self.") for key in ("prop", "articulated", "object")
              if isinstance(value := params.get(key), str) and value.strip()}
    return next(iter(values)) if len(values) == 1 else None


def interaction_witness_targets(schema: Optional[Dict[str, Any]]) -> list[dict]:
    """``{prop, affordance_name | semantic_geom_name}`` for each required interaction.

    Rows that only name a part without requiring interaction are skipped: a
    part selector says what a predicate observes, not what must be touched.
    """
    if not isinstance(schema, dict):
        return []
    out = []
    for row in _interaction_rows(schema):
        if not _requires_interaction(row):
            continue
        params = row.get("params")
        if not isinstance(params, dict):
            continue
        prop = _interaction_prop(params)
        selectors = {key: params[key] for key in (
            "affordance_name", "semantic_geom_name")
            if isinstance(params.get(key), str) and params[key]}
        if isinstance(prop, str) and prop.strip() and len(selectors) == 1:
            target = {"prop": prop.removeprefix("self."), **selectors}
            if target not in out:
                out.append(target)
    return out


def unbound_articulation_obligation(schema: Optional[Dict[str, Any]]) -> str:
    """A review note naming articulated goals that no interaction target binds, or ``""``.

    The note asks for evidence instead of assuming every joint must be operated.
    """
    bound = {target["prop"] for target in interaction_witness_targets(schema)}
    unbound = []
    for row in _goal_rows(schema):
        if not _is_articulated_goal(row):
            continue
        params = row.get("params") or {}
        if params.get("interaction_required") is False:
            continue  # Explicitly retained/pre-satisfied state; review checks intent.
        refs = [_interaction_prop(params),
                *(row.get("references") or [])]
        if any(isinstance(ref, str) and ref.removeprefix("self.") in bound
               for ref in refs):
            continue
        unbound.append(str(row.get("name") or row.get("kind") or "unnamed"))
    if not unbound:
        return ""
    return (
        f"UNVERIFIED interaction scope for articulated goal(s) {unbound}: no "
        "exact reach-evidence binding is declared. Compare the requested "
        "transition with initial/goal joint state and any declared initially "
        "satisfied subgoal. If actuation is required, establish its selected "
        "part reach and relevant travel using native evidence; an already-held "
        "non-interaction condition does not require a grasp. This missing "
        "binding is not evidence that every joint must be operated or that "
        "the task is physically impossible."
    )


def interaction_selector_error(
    code: str, schema: Optional[Dict[str, Any]], *, check_code: bool = True,
) -> str:
    """An error for a part-reach binding without exactly one part selector, else ``""``.

    With ``check_code``, also requires each witness's ``semantic_geom_name``
    to appear in a ``part_in_robot_contact(semantic_geom_name=...)`` call in
    ``code``, as a literal or a string constant.
    """
    marked = []
    for row in _interaction_rows(schema):
        params = row.get("params")
        if (_requires_interaction(row) and isinstance(params, dict) and (
                any(params.get(key) for key in ("affordance_name", "semantic_geom_name"))
                or params.get("interaction_required") is True
                or (_is_interaction_witness(row) and params.get("part")))):
            marked.append((row, params))
    if not marked:
        return ""
    for row, params in marked:
        selectors = [key for key in (
            "affordance_name", "semantic_geom_name") if params.get(key)]
        prop = _interaction_prop(params)
        if not isinstance(prop, str) or not prop.strip() or len(selectors) != 1:
            return (
                "declared part-reach binding has no exact executable part selector: "
                f"predicate {row.get('name') or row.get('kind')!r} "
                f"(kind={row.get('kind')!r}, prop={prop!r}); "
                "bind prop (or articulated) and exactly one census-backed affordance_name "
                "or semantic_geom_name in that row's params. Preserve its "
                "planned name/kind; a selector on a renamed row is not merged. "
                "interaction_required selects part reach; interaction_witness adds "
                "causal/history semantics. Do not add a history flag to repair a "
                "reach binding. If the declaration is unjustified by the task, correct "
                "it instead: ordinary movable-prop centroid reach needs neither flag."
            )
    if not check_code:
        return ""  # Structural contract only; code recognition is review evidence.
    geom_names = {str(params["semantic_geom_name"]) for row, params in marked
                  if _is_interaction_witness(row) and params.get("semantic_geom_name")}
    if not geom_names:
        return ""
    try:
        tree = ast.parse(code)
    except (SyntaxError, TypeError, ValueError):
        return ""  # syntax gate owns this failure
    constants = {
        target.id: node.value.value
        for cls in ast.walk(tree) if isinstance(cls, ast.ClassDef)
        for node in cls.body if isinstance(node, ast.Assign)
        and isinstance(node.value, ast.Constant)
        and isinstance(node.value.value, str)
        for target in node.targets if isinstance(target, ast.Name)
    }
    # Only literal string constants resolve, and names bound more than
    # once are rejected; runtime evidence covers dynamic selectors. Never executes
    # generated code.
    bindings = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Name) and isinstance(node.ctx, (ast.Store, ast.Del)):
            bindings.append(node.id)
        elif isinstance(node, ast.arg):
            bindings.append(node.arg)
        elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            bindings.append(node.name)
        elif isinstance(node, ast.alias):
            bindings.append(node.asname or node.name.split('.')[0])
        elif isinstance(node, ast.ExceptHandler) and node.name:
            bindings.append(node.name)
    module_constants = {
        target.id: node.value.value
        for node in tree.body if isinstance(node, (ast.Assign, ast.AnnAssign))
        and isinstance(node.value, ast.Constant)
        and isinstance(node.value.value, str)
        for target in (node.targets if isinstance(node, ast.Assign) else [node.target])
        if isinstance(target, ast.Name) and bindings.count(target.id) == 1
    }

    def _string(node):
        if isinstance(node, ast.Constant) and isinstance(node.value, str):
            return node.value
        if isinstance(node, ast.Name):
            return module_constants.get(node.id)
        if (isinstance(node, ast.Attribute)
                and isinstance(node.value, ast.Name)
                and node.value.id == "self"):
            return constants.get(node.attr)
        return None

    observed = {
        value for node in ast.walk(tree) if isinstance(node, ast.Call)
        and ((isinstance(node.func, ast.Name)
              and node.func.id == "part_in_robot_contact")
             or (isinstance(node.func, ast.Attribute)
                 and node.func.attr == "part_in_robot_contact"))
        for keyword in node.keywords
        if keyword.arg == "semantic_geom_name"
        if (value := _string(keyword.value))
    }
    if not geom_names.issubset(observed):
        return (
            "UNVERIFIED: interaction witness and contact latch may select different parts; "
            "the static reader cannot bind every declared semantic_geom_name to "
            "a recognized contact call. Native/raw implementations are allowed. "
            "Probe the actual named-part contact and returned success path; "
            "do not insert a dead helper call to satisfy this reader."
        )
    return ""


def interaction_endpoint_error(schema: Optional[Dict[str, Any]]) -> str:
    """An error when every goal row is an interaction witness, so none states the end state.

    Applies only when some row sets ``params.interaction_witness``.
    """
    rows = _goal_rows(schema)
    # Only plans that mark a witness need a separate endpoint; a `*_using_tool`
    # kind encodes both in one relation.
    marked = [row for row in _interaction_rows(schema)
              if isinstance(row.get("params"), dict)
              and row["params"].get("interaction_witness") is True]
    if not marked or any(not _is_interaction_witness(row) for row in rows):
        return ""
    return (
        "interaction witness has no separate endpoint predicate: preserve the "
        "physical outcome as an ordinary goal (for example state_open, inside, "
        "or oriented) and add the causal contact/path fact as a second novel "
        "predicate with params.interaction_witness=true. Goal staging may "
        "synthesize the endpoint; history is falsified independently."
    )


# ── History latches ──────────────────────────────────────────────────────────


def schema_requires_tool_history(schema: Optional[Dict[str, Any]]) -> bool:
    """Whether success requires measured interaction history, not just state."""
    return any(_is_interaction_witness(row) for row in _interaction_rows(schema))


def tool_history_error(code: str, schema: Optional[Dict[str, Any]]) -> str:
    """A message when no contact latch backs a declared interaction witness, else ``""``.

    Recognizes a ``self`` attribute that a contact-calling method on the
    success path writes, the success path reads, and the reset entrypoint
    sets to False. Other monitors need runtime evidence instead.
    """
    if not schema_requires_tool_history(schema):
        return ""
    try:
        tree = ast.parse(code)
        from robocommons.core.framework import lifecycle_entrypoints
        from robocommons.validation.success_traceability import _success_call_graph
        lifecycle = lifecycle_entrypoints()
    except (SyntaxError, TypeError, ValueError):
        return ""  # syntax/lifecycle gates own these failures
    success_name = str(lifecycle.get("success_entrypoint") or "_success")
    reset_name = str(lifecycle.get("reset_entrypoint") or "_on_reset")
    for cls in (n for n in ast.walk(tree) if isinstance(n, ast.ClassDef)):
        methods = {n.name: n for n in cls.body
                   if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef))}
        constants = {
            t.id: n.value.value
            for n in cls.body if isinstance(n, ast.Assign)
            and isinstance(n.value, ast.Constant)
            and isinstance(n.value.value, str)
            for t in n.targets if isinstance(t, ast.Name)
        }

        def _setattr_name(node):
            if isinstance(node, ast.Constant) and isinstance(node.value, str):
                return node.value
            if (isinstance(node, ast.Attribute)
                    and isinstance(node.value, ast.Name)
                    and node.value.id == "self"):
                return constants.get(node.attr)
            return None

        success_reach = _success_call_graph(cls)
        # The reset entrypoint itself must clear history; a helper reached on one
        # branch only can leak the previous episode's witness.
        reset_reach = {reset_name} if reset_name in methods else set()
        evidence_attrs, success_reads, reset_false = set(), set(), set()
        for name in success_reach:
            fn = methods[name]
            calls = {
                n.func.id if isinstance(n.func, ast.Name) else n.func.attr
                for n in ast.walk(fn) if isinstance(n, ast.Call)
                and isinstance(n.func, (ast.Name, ast.Attribute))
            }
            if any(re.search(r"contact|touch|collid", call, re.I)
                   for call in calls):
                evidence_attrs.update(
                    n.attr for n in ast.walk(fn) if isinstance(n, ast.Attribute)
                    and isinstance(n.value, ast.Name) and n.value.id == "self"
                    and isinstance(n.ctx, ast.Store)
                )
                evidence_attrs.update(
                    a for n in ast.walk(fn) if isinstance(n, ast.Call)
                    and isinstance(n.func, ast.Name) and n.func.id == "setattr"
                    and len(n.args) >= 2
                    and isinstance(n.args[0], ast.Name) and n.args[0].id == "self"
                    if (a := _setattr_name(n.args[1]))
                )
            success_reads.update(
                n.attr for n in ast.walk(fn) if isinstance(n, ast.Attribute)
                and isinstance(n.value, ast.Name) and n.value.id == "self"
                and isinstance(n.ctx, ast.Load)
            )
            success_reads.update(
                str(n.args[1].value) for n in ast.walk(fn)
                if isinstance(n, ast.Call) and isinstance(n.func, ast.Name)
                and n.func.id == "getattr" and len(n.args) >= 2
                and isinstance(n.args[0], ast.Name) and n.args[0].id == "self"
                and isinstance(n.args[1], ast.Constant)
                and isinstance(n.args[1].value, str)
            )
            success_reads.update(
                a for n in ast.walk(fn) if isinstance(n, ast.Call)
                and isinstance(n.func, ast.Name) and n.func.id == "getattr"
                and len(n.args) >= 2
                and isinstance(n.args[0], ast.Name) and n.args[0].id == "self"
                if (a := _setattr_name(n.args[1]))
            )
        for name in reset_reach:
            for node in ast.walk(methods[name]):
                if not isinstance(node, (ast.Assign, ast.AnnAssign)):
                    continue
                targets = node.targets if isinstance(node, ast.Assign) else [node.target]
                if not (isinstance(node.value, ast.Constant)
                        and node.value.value is False):
                    continue
                reset_false.update(
                    target.attr for target in targets
                    if isinstance(target, ast.Attribute)
                    and isinstance(target.value, ast.Name)
                    and target.value.id == "self"
                )
            reset_false.update(
                a for n in ast.walk(methods[name]) if isinstance(n, ast.Call)
                and isinstance(n.func, ast.Name) and n.func.id == "setattr"
                and len(n.args) >= 3
                and isinstance(n.args[0], ast.Name) and n.args[0].id == "self"
                and isinstance(n.args[2], ast.Constant)
                and n.args[2].value is False
                if (a := _setattr_name(n.args[1]))
            )
        if evidence_attrs.intersection(success_reads, reset_false):
            return ""
    return (
        "UNVERIFIED: the static reader could not establish causal contact history "
        f"through {reset_name} and {success_name}. It recognizes only simple "
        "attribute latches; dictionaries, numeric monitors and native hooks need "
        "executed positive/negative histories and reset/repeated-read controls. "
        "An endpoint alone is insufficient; do not replace a valid monitor "
        "with a boolean latch merely to satisfy static recognition."
    )


def schema_requires_invariant_history(schema: Optional[Dict[str, Any]]) -> bool:
    """Whether success must remember an episode-constraint violation."""
    return bool(isinstance(schema, dict) and schema.get("invariant_predicates"))


def invariant_history_error(code: str, schema: Optional[Dict[str, Any]]) -> str:
    """An error when episode invariants are checked only at the end, else ``""``.

    Passes when the success path calls ``<check prefix>constraints`` and reads
    and writes a ``self`` attribute that the reset path sets to False: a
    sticky violation latch.
    """
    if not schema_requires_invariant_history(schema):
        return ""
    try:
        tree = ast.parse(code)
        from robocommons.core.framework import lifecycle_entrypoints
        from robocommons.validation.success_traceability import _success_call_graph
        lifecycle = lifecycle_entrypoints()
    except (SyntaxError, TypeError, ValueError):
        return ""  # syntax/lifecycle gates own these failures
    success_name = str(lifecycle.get("success_entrypoint") or "_success")
    reset_name = str(lifecycle.get("reset_entrypoint") or "_on_reset")
    checker_name = str(lifecycle.get("stage_check_prefix") or "_check_") + "constraints"
    for cls in (n for n in ast.walk(tree) if isinstance(n, ast.ClassDef)):
        methods = {n.name: n for n in cls.body
                   if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef))}
        success_reach = _success_call_graph(cls)
        if checker_name not in success_reach:
            continue
        reset_false, success_reads, success_writes = set(), set(), set()
        for name in _reachable_methods(methods, reset_name):
            for node in ast.walk(methods[name]):
                if not isinstance(node, (ast.Assign, ast.AnnAssign)):
                    continue
                targets = node.targets if isinstance(node, ast.Assign) else [node.target]
                if isinstance(node.value, ast.Constant) and node.value.value is False:
                    reset_false.update(
                        target.attr for target in targets
                        if isinstance(target, ast.Attribute)
                        and isinstance(target.value, ast.Name)
                        and target.value.id == "self"
                    )
            reset_false.update(
                str(node.args[1].value) for node in ast.walk(methods[name])
                if isinstance(node, ast.Call)
                and isinstance(node.func, ast.Name) and node.func.id == "setattr"
                and len(node.args) >= 3
                and isinstance(node.args[0], ast.Name) and node.args[0].id == "self"
                and isinstance(node.args[1], ast.Constant)
                and isinstance(node.args[1].value, str)
                and isinstance(node.args[2], ast.Constant)
                and node.args[2].value is False
            )
        for name in success_reach:
            for node in ast.walk(methods[name]):
                if (isinstance(node, ast.Call) and isinstance(node.func, ast.Name)
                        and node.func.id == "getattr" and len(node.args) >= 2
                        and isinstance(node.args[0], ast.Name) and node.args[0].id == "self"
                        and isinstance(node.args[1], ast.Constant)
                        and isinstance(node.args[1].value, str)):
                    success_reads.add(node.args[1].value)
                if (isinstance(node, ast.Attribute)
                        and isinstance(node.value, ast.Name)
                        and node.value.id == "self"):
                    if isinstance(node.ctx, ast.Load):
                        success_reads.add(node.attr)
                    elif isinstance(node.ctx, ast.Store):
                        success_writes.add(node.attr)
                if (isinstance(node, ast.AugAssign)
                        and isinstance(node.target, ast.Attribute)
                        and isinstance(node.target.value, ast.Name)
                        and node.target.value.id == "self"):
                    success_reads.add(node.target.attr)
                    success_writes.add(node.target.attr)
        if reset_false.intersection(success_reads, success_writes):
            return ""
    return (
        "episode invariant has no sticky violation history: endpoint truth at "
        f"{success_name}() cannot prove the constraint held throughout. Clear "
        f"a violation field to False from {reset_name}; on every "
        f"{success_name}() call, latch `violation |= not self.{checker_name}()`; "
        "require `not violation` in the returned success value; and never clear "
        "the latch in a synthetic goal-staging branch."
    )


# ── Directions and orientation ───────────────────────────────────────────────


def schema_requires_semantic_part_axis(
    schema: Optional[Dict[str, Any]],
) -> bool:
    """Whether a typed goal binds a named rigid part to a direction frame."""
    if not isinstance(schema, dict):
        return False
    rows = []
    for key in ("goal_decls", "predicates", "goal_conditions"):
        value = schema.get(key)
        if isinstance(value, (list, tuple)):
            rows.extend(value)
    for row in rows:
        if not isinstance(row, dict):
            continue
        kind = str(row.get("kind") or "").lower()
        params = row.get("params")
        if not isinstance(params, dict):
            continue
        has_part = any(params.get(key) not in (None, "") for key in (
            "part", "affordance_name", "semantic_geom_name",
            "semantic_point_local",
        ))
        has_direction = (any(word in kind for word in (
            "direction", "face", "orient", "point"))
            or any(params.get(key) not in (None, "") for key in (
                "direction", "reference_frame",
            )))
        if has_part and has_direction:
            return True
    return False


def draft_has_matching_part_axis(code: str) -> bool:
    """True if both part-orientation calls name the same part.

    ``orient_affordance_to_base`` and ``affordance_faces_base`` must pass the
    same explicit ``affordance_name``, ``semantic_geom_name`` or
    ``semantic_point_local``, so goal construction and the success check use
    the same axis.
    """
    try:
        tree = ast.parse(code)
    except (SyntaxError, TypeError, ValueError):
        return False
    required = {"orient_affordance_to_base", "affordance_faces_base"}
    explicit = set()
    for node in ast.walk(tree):
        if not isinstance(node, ast.Call):
            continue
        name = (node.func.id if isinstance(node.func, ast.Name) else
                node.func.attr if isinstance(node.func, ast.Attribute) else "")
        if name not in required:
            continue
        for keyword in node.keywords:
            if keyword.arg in {"affordance_name", "semantic_geom_name",
                               "semantic_point_local"}:
                explicit.add((name, keyword.arg,
                              ast.dump(keyword.value,
                                       include_attributes=False)))
    for selector in ("affordance_name", "semantic_geom_name",
                     "semantic_point_local"):
        values = [{value for name, key, value in explicit
                   if name == required_name and key == selector}
                  for required_name in required]
        if values[0] and values[0] == values[1]:
            return True
    return False


def semantic_part_axis_error(
    code: str, schema: Optional[Dict[str, Any]],
) -> str:
    """An error when a named-part direction goal lacks a shared part selector, else ``""``.

    See :func:`schema_requires_semantic_part_axis` and
    :func:`draft_has_matching_part_axis`.
    """
    if (not schema_requires_semantic_part_axis(schema)
            or draft_has_matching_part_axis(code)):
        return ""
    return (
        "named-part direction has no shared explicit part axis: use one exact "
        "affordance_name, semantic_geom_name, or cross-checked object-local "
        "semantic_point_local in both orient_affordance_to_base and "
        "affordance_faces_base; the default averaged affordance is ambiguous."
    )


def relative_direction_staging_error(
    code: str, schema: Optional[Dict[str, Any]],
) -> str:
    """An error when a robot- or workspace-relative ``beside`` goal is not staged as declared.

    Each ``beside`` goal with a relative direction (left, front, ...) needs a
    ``place_beside`` call that passes that direction as a literal string, so
    staging resolves it in the same frame as the check. Else ``""``.
    """
    relative = {"left", "right", "front", "forward", "behind", "back"}
    needed: Dict[str, int] = {}
    for row in _goal_rows(schema):
        params = row.get("params")
        if (str(row.get("kind") or "").lower() != "beside"
                or not isinstance(params, dict)
                or str(params.get("frame") or "").lower()
                not in {"robot", "workspace"}):
            continue
        direction = str(params.get("direction") or "").lower()
        if direction in relative:
            needed[direction] = needed.get(direction, 0) + 1
    if not needed:
        return ""
    try:
        tree = ast.parse(code)
    except (SyntaxError, TypeError, ValueError):
        return ""  # syntax gate owns this
    staged: Dict[str, int] = {}
    for node in ast.walk(tree):
        if not isinstance(node, ast.Call):
            continue
        name = (node.func.id if isinstance(node.func, ast.Name) else
                node.func.attr if isinstance(node.func, ast.Attribute) else "")
        if name != "place_beside":
            continue
        value = next((kw.value for kw in node.keywords
                      if kw.arg == "direction"), None)
        if value is None:
            index = 2 if len(node.args) >= 3 else 1
            value = node.args[index] if len(node.args) > index else None
        if isinstance(value, ast.Constant) and isinstance(value.value, str):
            token = value.value.lower()
            if token in relative:
                staged[token] = staged.get(token, 0) + 1
    missing = [token for token, count in needed.items()
               if staged.get(token, 0) < count]
    if not missing:
        return ""
    return (
        "robot/workspace-relative beside staging was weakened to a world "
        f"axis or fixed vector for {sorted(missing)}: pass the declared "
        "semantic token unchanged to place_beside; its shared runtime "
        "resolver uses the live robot-base→selected-workspace frame."
    )


def flip_start_error(code: str, schema: Optional[Dict[str, Any]]) -> str:
    """An error when a flip or upside-down goal has no flat start, else ``""``.

    Passes when the plan names another start orientation, or the reset path
    (outside goal and restage branches) calls ``place_flat``, or
    ``verified_orientation_reads`` reports ``flat_initial`` for it.
    """
    if not isinstance(schema, dict):
        return ""
    rows = list(schema.get("predicates") or []) + list(
        schema.get("goal_conditions") or [])
    needs_flat = any(
        isinstance(row, dict) and (
            "flip" in str(row.get("kind") or "").lower()
            or (str(row.get("kind") or "").lower() == "oriented"
                and str((row.get("params") or {}).get("orientation") or "").strip().lower()
                .replace("-", "_").replace(" ", "_") == "upside_down")
        ) for row in rows
    )
    if not needs_flat:
        return ""
    initial_blob = json.dumps({
        "initial_state": schema.get("initial_state"),
        "init_decls": (schema.get("metadata") or {}).get("init_decls"),
    }, default=str).lower()
    if re.search(r"\b(upside.down|on.side|edge|vertical)\b", initial_blob):
        return ""  # the user/plan chose a different explicit start
    try:
        tree = ast.parse(code)
        from robocommons.core.framework import lifecycle_entrypoints
        reset_name = str(lifecycle_entrypoints().get("reset_entrypoint")
                         or "_on_reset")
    except (SyntaxError, TypeError, ValueError):
        return ""
    from robocommons.core.framework import active_framework
    from robocommons.core.compiler.native_bindings import verified_orientation_reads

    def initial_nodes(node):
        # Generated resets run with stage=None and restage=False, so flat placement
        # inside a goal/restage branch does not count.
        if isinstance(node, ast.If):
            test, truth = node.test, None
            if isinstance(test, ast.Name) and test.id in {"stage", "restage"}:
                truth = False
            elif (isinstance(test, ast.UnaryOp) and isinstance(test.op, ast.Not)
                  and isinstance(test.operand, ast.Name)
                  and test.operand.id in {"stage", "restage"}):
                truth = True
            elif (isinstance(test, ast.Compare) and len(test.ops) == 1
                  and isinstance(test.left, ast.Name) and test.left.id == "stage"
                  and isinstance(test.comparators[0], ast.Constant)):
                value = test.comparators[0].value
                if isinstance(test.ops[0], (ast.Eq, ast.Is)):
                    truth = value is None
                elif isinstance(test.ops[0], (ast.NotEq, ast.IsNot)):
                    truth = value is not None
            if truth is not None:
                for child in node.body if truth else node.orelse:
                    yield from initial_nodes(child)
                return
        yield node
        for child in ast.iter_child_nodes(node):
            yield from initial_nodes(child)

    for cls in (n for n in ast.walk(tree) if isinstance(n, ast.ClassDef)):
        methods = {n.name: n for n in cls.body
                   if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef))}
        reachable, pending = set(), [reset_name]
        while pending:
            name = pending.pop()
            if name in reachable or name not in methods:
                continue
            reachable.add(name)
            for node in initial_nodes(methods[name]):
                if not isinstance(node, ast.Call):
                    continue
                call = (node.func.id if isinstance(node.func, ast.Name) else
                        node.func.attr if isinstance(node.func, ast.Attribute) else "")
                if call == "place_flat":
                    return ""  # a place_flat call in the reset path is a flat start
                if (isinstance(node.func, ast.Attribute)
                        and isinstance(node.func.value, ast.Name) and node.func.value.id == "self"):
                    pending.append(call)
        if "flat_initial" in verified_orientation_reads(cls, active_framework(), reachable):
            return ""
    return (
        "flip goal has no measured ordinary initial orientation: random XY "
        "placement can preserve an imported storage/edge pose. Use a verified "
        "native flat-placement recipe (or a native place_flat API) from the "
        "ordinary reset/initial-placement path after the XY draw, unless the "
        "user explicitly requested another starting orientation. Static recipe "
        "recognition still requires native physical validation."
    )


def reset_reference_error(code: str, schema: Optional[Dict[str, Any]]) -> str:
    """An error when a reset-relative direction is not captured at reset, else ``""``.

    Applies when a predicate's ``direction_source`` mentions reset. Passes
    when a ``self`` attribute set on the reset path and read on the success
    path has a name like ``reset``, ``initial``, ``baseline`` or ``direction``.
    """
    if not isinstance(schema, dict):
        return ""
    source = json.dumps({
        "predicates": schema.get("predicates"),
        "goal_conditions": schema.get("goal_conditions"),
        "goal_state": schema.get("goal_state"),
    }, default=str).lower()
    if not re.search(r"direction_source.{0,120}reset", source):
        return ""
    try:
        tree = ast.parse(code)
        from robocommons.core.framework import lifecycle_entrypoints
        from robocommons.validation.success_traceability import _success_call_graph
        lifecycle = lifecycle_entrypoints()
    except (SyntaxError, TypeError, ValueError):
        return ""
    reset_name = str(lifecycle.get("reset_entrypoint") or "_on_reset")
    for cls in (n for n in ast.walk(tree) if isinstance(n, ast.ClassDef)):
        methods = {n.name: n for n in cls.body
                   if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef))}
        reset_attrs = {
            target.attr
            for name in _reachable_methods(methods, reset_name)
            for node in ast.walk(methods[name])
            if isinstance(node, (ast.Assign, ast.AnnAssign))
            for target in (node.targets if isinstance(node, ast.Assign)
                           else [node.target])
            if isinstance(target, ast.Attribute)
            and isinstance(target.value, ast.Name)
            and target.value.id == "self"
        }
        success_reads = {
            node.attr
            for name in _success_call_graph(cls)
            if name in methods
            for node in ast.walk(methods[name])
            if isinstance(node, ast.Attribute)
            and isinstance(node.value, ast.Name) and node.value.id == "self"
            and isinstance(node.ctx, ast.Load)
        }
        evidence = reset_attrs & success_reads
        if any(re.search(r"reset|initial|start|baseline|reference|direction|dir", attr, re.I)
               for attr in evidence):
            return ""
    return (
        "reset-relative direction has no reset snapshot in the success dataflow: "
        f"capture the measured direction on self from {reset_name}, then read that "
        "stored value from the returned success path; recomputing the live direction "
        "lets later object rotation change the task definition."
    )


# ── Schema facts the phase checks read ───────────────────────────────────────


# Containment intent, matched precisely ("inside", "into", "put X in the Y"; never
# a bare "in") so stacking and sorting tasks do not match.
_CONTAINMENT_INTENT_RE = re.compile(
    r"\b(insid|into)\b|\b(put|place|load|stow|store|drop)\b[^.]*\b(in|inside|into)\b\s+the\b",
    re.IGNORECASE,
)


def _schema_intent_text(schema: Optional[Dict[str, Any]]) -> str:
    """The schema's natural-language intent fields joined, or '' when there are none."""
    if not isinstance(schema, dict):
        return ""
    parts = [
        str(schema.get(k) or "")
        for k in ("intent", "task_description", "task_instruction",
                  "language_instruction", "instruction", "description")
    ]
    return " ".join(p for p in parts if p)


def _schema_intent_is_containment(schema: Optional[Dict[str, Any]]) -> bool:
    """True when the schema's intent text reads as "put an item inside X"."""
    text = _schema_intent_text(schema)
    return bool(text) and bool(_CONTAINMENT_INTENT_RE.search(text))


def _schema_has_cavity_asset(schema: Optional[Dict[str, Any]]) -> bool:
    """True when any declared asset's stored behavioral model has a measured cavity (``free_space``).

    Any resolution failure counts as False for that asset."""
    if not isinstance(schema, dict):
        return False
    classes: List[str] = _declared_asset_classes(schema)
    if not classes:
        return False
    try:
        from robocommons.domains.hydration.adapter import discover_asset_profile
        from robocommons.assets.fingerprint import surface_hash
        from robocommons.assets.research.behavioral_model import BehavioralModelStore
        store = BehavioralModelStore()
    except Exception:
        return False
    for cls_name in classes:
        try:
            profile = discover_asset_profile(cls_name)
            import_path = getattr(profile, "import_path", "") if profile else ""
            if not import_path:
                continue
            import importlib
            mod = importlib.import_module(import_path)
            cls = getattr(mod, cls_name, None)
            if cls is None:
                continue
            model = store.load(surface_hash(cls))
            if model is not None and model.free_space:
                return True
        except Exception:
            continue
    return False


def _declared_asset_classes(schema: Optional[Dict[str, Any]]) -> List[str]:
    """Unique asset class names from ``assets``, else from ``assets_used``.

    ``assets_used`` is display metadata and never adds to a plan's ``assets``.
    """
    if not isinstance(schema, dict):
        return []

    def _aslist(v):
        # Model-written schemas may give a JSON-encoded string; iterating it would
        # yield one "asset" per character.
        if isinstance(v, str):
            try:
                v = json.loads(v)
            except Exception:
                return [v]  # a bare classname string
            if not isinstance(v, (list, tuple)):
                return [str(v)]
        return list(v or [])

    rows = (_aslist(schema.get("assets")) if "assets" in schema
            else _aslist(schema.get("assets_used")))
    out: List[str] = []
    for a in rows:
        if isinstance(a, dict):
            c = (a.get("cls") or a.get("class") or a.get("class_name")
                 or a.get("name"))
            if c:
                out.append(str(c))
        elif isinstance(a, str):
            out.append(a)
    seen: set = set()
    return [c for c in out if not (c in seen or seen.add(c))]


def _declared_scene_bindings(schema: Optional[Dict[str, Any]]) -> Dict[str, str]:
    """``{asset class: body name}`` for classes declared once with count 1 and a body.

    The body's presence is checked at runtime; it does not prove the body's role.
    """
    rows = (schema or {}).get("assets", [])
    if not isinstance(rows, list):
        return {}
    bindings = {}
    seen = set()
    for row in rows:
        if not isinstance(row, dict) or not isinstance(row.get("cls"), str):
            continue
        cls = row["cls"]
        if cls in seen:
            bindings.pop(cls, None)
            continue
        seen.add(cls)
        props = row.get("properties")
        body = props.get("body") if isinstance(props, dict) else None
        count = row.get("count", 1)
        if (cls and type(count) is int and count == 1
                and isinstance(body, str) and body.strip()):
            bindings[cls] = body
    return bindings


def _recipe_factory_callables(class_names: List[str]) -> Dict[str, str]:
    """``{class: factory name}`` for declared classes built by a differently named factory.

    Such an asset counts as constructed when the factory (e.g. ``make_x(...)``)
    is called. Classes that fail to resolve are left out."""
    out: Dict[str, str] = {}
    try:
        from robocommons.assets.construction_recipe import extract_construction_recipe
        from robocommons.assets.resolve import resolve_prop_class
        from robocommons.core.compiler.task_spec import _construct_target_name
    except Exception:
        return out
    for c in class_names:
        try:
            cls, _ = resolve_prop_class(c)
            if cls is None:
                continue
            call = (extract_construction_recipe(cls).to_dict()
                    .get("construction_call") or "")
            name = _construct_target_name(call)
            if name and name != c:
                out[c] = name
        except Exception:
            continue
    return out


# ── Framework import rewrites ────────────────────────────────────────────────


# Authors often import RoboEvalEnv from roboeval.envs.*; it lives at
# roboeval.roboeval_env. The wrong module does not exist, so the rewrite is safe.
# Fallback when the active descriptor declares no import_rewrites.
_FRAMEWORK_IMPORT_REWRITES = (
    (re.compile(r"\broboeval\.\w+\.roboeval_env\b"), "roboeval.roboeval_env"),
)


def _active_import_rewrites():
    """The active framework's ``(pattern, replacement)`` import rewrites, else the RoboEval default when RoboEval is active."""
    with suppress(Exception):
        from robocommons.core.framework import active_framework
        fw = active_framework()
        fn = getattr(fw, "import_rewrites", None)
        rw = fn() if callable(fn) else None
        if rw:
            return rw
        fw_name = str(getattr(fw, "name", "") or "").lower()
        if fw_name and fw_name != "roboeval":
            return ()
    return _FRAMEWORK_IMPORT_REWRITES


def normalize_framework_imports(code: str) -> str:
    """Rewrite known-wrong framework import paths to their canonical modules.

    Applied to every code string the pipeline validates, so the rewritten code
    is what gets validated and saved.
    """
    if not code:
        return code
    out = code
    for pat, repl in _active_import_rewrites():
        out = pat.sub(repl, out)
    return out


# ── Shared helpers ───────────────────────────────────────────────────────────


def _goal_rows(schema: Optional[Dict[str, Any]]) -> list[dict]:
    if not isinstance(schema, dict):
        return []
    return [row for key in ("predicates", "goal_conditions")
            for row in (schema.get(key) or []) if isinstance(row, dict)]


def _reachable_methods(methods: dict, entry: str) -> set[str]:
    seen, todo = set(), [entry]
    while todo:
        name = todo.pop()
        if name in seen or name not in methods:
            continue
        seen.add(name)
        todo.extend(
            n.func.attr for n in ast.walk(methods[name])
            if isinstance(n, ast.Call) and isinstance(n.func, ast.Attribute)
            and isinstance(n.func.value, ast.Name) and n.func.value.id == "self"
        )
    return seen
