"""
Rule language for a manifest's ``constraints:`` section.

A :class:`Constraint` lists predicates the scene ``requires``, ``forbids`` or
``allows``, gated by a ``when`` expression. Predicates and connectives are
Pydantic models tagged by their ``kind`` field. The full set of connectives
(and, or, not, always, until) is defined, though current domains use only
``always``. ``validate_manifest`` checks that predicates name declared
assets; intake carries the rules into task metadata as ``domain_rules``.
"""
from __future__ import annotations

from typing import List, Literal, Optional, Union

from pydantic import BaseModel, Field


# ----------------------------------------------------------------------------
# Leaf predicates (the verbs)
# ----------------------------------------------------------------------------


class StatePredicate(BaseModel):
    """`state(asset, state_name) == value` — e.g., state(Stove, on) == True."""

    kind: Literal["state"]
    asset: str
    state_name: str
    value: Union[bool, str, int, float] = True

    model_config = {"extra": "forbid"}


class TouchPredicate(BaseModel):
    """`touch(asset[.site])` — gripper or other prop contact with the named site or whole body."""

    kind: Literal["touch"]
    asset: str
    site: Optional[str] = Field(default=None, description="XML <site> name on the asset; None = whole body")

    model_config = {"extra": "forbid"}


class OnPredicate(BaseModel):
    """`on(top, bottom)` — top rests on bottom."""

    kind: Literal["on"]
    top: str
    bottom: str

    model_config = {"extra": "forbid"}


class AdjacentPredicate(BaseModel):
    """`adjacent(a, b, direction?, gap?)` — relational positional check."""

    kind: Literal["adjacent"]
    a: str
    b: str
    direction: Optional[Literal["+x", "-x", "+y", "-y"]] = None
    gap: Optional[Literal["touching", "one_footprint", "two_footprints"]] = None

    model_config = {"extra": "forbid"}


class SupportCountPredicate(BaseModel):
    """Count of in-contact base supporters / supportees for blocks.

    `as_supporter=False` (default) counts how many blocks are directly under the target.
    `as_supporter=True` counts how many blocks are directly stacked on the target.
    `target` selects which block(s) the predicate applies to.
    """

    kind: Literal["support_count"]
    target: Literal["any_block", "any_block_above_surface"] = "any_block"
    as_supporter: bool = False
    min: Optional[int] = None
    max: Optional[int] = None

    model_config = {"extra": "forbid"}


# Discriminated union: the `kind` field tags which predicate.
Predicate = Union[
    StatePredicate,
    TouchPredicate,
    OnPredicate,
    AdjacentPredicate,
    SupportCountPredicate,
]


# ----------------------------------------------------------------------------
# Boolean + temporal connectives
# ----------------------------------------------------------------------------


class AlwaysExpr(BaseModel):
    """`always` — the constraint holds at every time step."""

    kind: Literal["always"] = "always"

    model_config = {"extra": "forbid"}


class AndExpr(BaseModel):
    kind: Literal["and"]
    all_of: List["Expr"]

    model_config = {"extra": "forbid"}


class OrExpr(BaseModel):
    kind: Literal["or"]
    any_of: List["Expr"]

    model_config = {"extra": "forbid"}


class NotExpr(BaseModel):
    kind: Literal["not"]
    body: "Expr"

    model_config = {"extra": "forbid"}


class UntilExpr(BaseModel):
    kind: Literal["until"]
    body: "Expr"
    end_cond: "Expr"

    model_config = {"extra": "forbid"}


Expr = Union[
    AlwaysExpr,
    AndExpr,
    OrExpr,
    NotExpr,
    UntilExpr,
    StatePredicate,
    TouchPredicate,
    OnPredicate,
    AdjacentPredicate,
    SupportCountPredicate,
]


# Resolve forward refs for recursive Pydantic models.
AndExpr.model_rebuild()
OrExpr.model_rebuild()
NotExpr.model_rebuild()
UntilExpr.model_rebuild()


# ----------------------------------------------------------------------------
# Top-level constraint
# ----------------------------------------------------------------------------


class Constraint(BaseModel):
    """One declarative interaction constraint."""

    id: str = Field(..., description="Stable identifier (used in error messages, guardrails).")
    description: str = ""
    when: Union[Expr, str] = Field(
        default="always",
        description="`always` shortcut or a full Expr. Strings 'always' parse as AlwaysExpr.",
    )
    requires: List[Predicate] = Field(default_factory=list)
    forbids: List[Predicate] = Field(default_factory=list)
    allows: List[Predicate] = Field(default_factory=list)
    rationale: str = ""

    model_config = {"extra": "forbid"}
