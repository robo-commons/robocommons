"""Intent checks on authored code, grounded in the task's declared assets.

``detect_intent_regression`` flags a revision (child code steered from parent
code) that drops a constraint the parent placed on an asset;
``detect_goal_predicate_consistency`` flags a ``_check_*`` predicate on an
asset that no placement primitive positions. Both are static and pure; the
author loop reports both and, with the intent gate on, fails the commit when
an asset loses its constraint.
"""
from __future__ import annotations

from typing import Any, Dict


def _asset_tokens(a) -> set:
    """Lowercase tokens of one asset's ``cls`` and ``handle_name`` (CamelCase and snake_case split)."""
    import re
    toks: set = set()
    for attr in ("cls", "handle_name"):
        v = getattr(a, attr, None)
        if v:
            toks.update(t.lower() for t in re.findall(
                r"[A-Za-z0-9]+",
                re.sub(r"(?<=[a-z])(?=[A-Z])", "_", str(v))))
    toks.discard("")
    return toks


def _check_method_subjects(code: str, asset_tokens: set) -> Dict[str, set]:
    """Map each ``_check_*`` method in ``code`` to the declared-asset tokens in its name.

    Relation words (``under``, ``right``) drop out because they are not asset tokens."""
    import re

    from robocommons.validation.success_traceability import stage_check_prefix
    pfx = stage_check_prefix()  # never a literal: a stale prefix would read as "no checks"
    out: Dict[str, set] = {}
    for m in re.finditer(rf"def\s+({re.escape(pfx)}[a-z0-9_]+)\s*\(", code or ""):
        name = m.group(1)
        toks = set(name[len(pfx):].split("_"))
        out[name] = toks & asset_tokens
    return out


def detect_intent_regression(
    parent_code: str, child_code: str, asset_tokens: set
) -> Dict[str, Any]:
    """Find declared assets a parent ``_check_*`` constrained that no child check names.

    Coverage is per asset, not per method: renaming or splitting a check keeps
    its asset covered by some child check, while dropping the constraint leaves
    the asset unchecked.

    Returns ``{parent_checks, child_checks, covered_assets, vanished_assets,
    regressed: [{method, vanished_subjects}]}``. Pure; the caller surfaces or gates.
    """
    parent = _check_method_subjects(parent_code, asset_tokens)
    child = _check_method_subjects(child_code, asset_tokens)
    parent_assets: set = set().union(*parent.values()) if parent else set()
    child_assets: set = set().union(*child.values()) if child else set()
    vanished = parent_assets - child_assets
    regressed = [
        {"method": name, "vanished_subjects": sorted(subj & vanished)}
        for name, subj in parent.items()
        if subj & vanished
    ]
    return {
        "parent_checks": sorted(parent),
        "child_checks": sorted(child),
        "covered_assets": sorted(child_assets),
        "vanished_assets": sorted(vanished),
        "regressed": regressed,
    }


_PLACEMENT_PRIMS = (
    "place_on", "place_beside", "stack_on", "drop_from", "set_pose",
    "place_inside", "scatter_on",
)


def _placement_subjects(code: str, asset_tokens: set) -> set:
    """Declared-asset tokens on any line that calls a placement primitive.

    Deliberately generous (whole-line scan): undercounting would accuse a correct task."""
    import re
    placed: set = set()
    for line in (code or "").splitlines():
        if any(p in line for p in _PLACEMENT_PRIMS):
            placed |= (set(re.findall(r"[a-z0-9]+", line.lower())) & asset_tokens)
    return placed


def detect_goal_predicate_consistency(code: str, asset_tokens: set) -> Dict[str, Any]:
    """Find declared assets a ``_check_*`` predicate verifies but no placement positions.

    Returns ``{predicate_assets, placed_assets, unsatisfied}``, where
    ``unsatisfied`` are checked but never placed. Static and pure; the caller
    decides. Matches assets, not individual relations.
    """
    pred = _check_method_subjects(code, asset_tokens)
    pred_assets: set = set().union(*pred.values()) if pred else set()
    placed = _placement_subjects(code, asset_tokens)
    return {
        "predicate_assets": sorted(pred_assets),
        "placed_assets": sorted(placed),
        "unsatisfied": sorted(pred_assets - placed),
    }


def asset_tokens_from_plan(plan) -> set:
    """Lowercase tokens of the plan's declared assets: class names, handle names, variant values."""
    toks: set = set()
    for a in getattr(plan, "assets", []) or []:
        toks |= _asset_tokens(a)  # split CamelCase + snake_case → tokens
        props = getattr(a, "properties", None) or {}
        for key in ("variants", "partition_assignment"):
            vals = props.get(key)
            if isinstance(vals, (list, tuple)):
                toks.update(str(x).lower() for x in vals)
    # drop the empty token
    toks.discard("")
    return toks


__all__ = [
    "asset_tokens_from_plan", "detect_goal_predicate_consistency",
    "detect_intent_regression",
]
