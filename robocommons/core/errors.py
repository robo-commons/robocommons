"""Exceptions raised by the placement primitives.

They live in the framework-agnostic core so ``robocommons.core.placement_ops``
can raise them without importing a framework.
"""
from __future__ import annotations


class PlacementSamplingError(RuntimeError):
    """Collision-free placement sampling ran out of attempts.

    The counterpart of robosuite's ``RandomizationError``. Raising beats
    returning an overlapping placement, which would settle into
    interpenetration or push props off the surface."""


class PlacementError(RuntimeError):
    """A deterministic grid or line placement does not fit the placement region.

    Raised instead of returning a layout that overruns the region and puts
    props out of reach or off the surface."""


class PrimitiveResolutionError(RuntimeError):
    """A placement primitive cannot resolve its inputs.

    Examples: a direction or gap token, a support prop, a joint name, or a
    measurement the primitive needs. A prop constructed without ``env=self``
    has no robot frame, so the direction tokens 'forward', 'behind', 'left'
    and 'right' cannot resolve.
    """


class MeasuredInfeasibilityError(PrimitiveResolutionError):
    """An established restriction of the declared domain makes a request invalid.

    Missing measurements, incomplete censuses and finite candidate searches must
    use PrimitiveResolutionError or PlacementSamplingError instead.
    """


class UnreachableLayoutError(MeasuredInfeasibilityError):
    """The layout put interactables where the robot base cannot reach or grasp them.

    This is a placement mistake the author can fix, not a physical
    impossibility. As a subclass of ``MeasuredInfeasibilityError`` it is
    still caught by the base-stance retry in ``core/framework.py``. Its
    distinct name matters: the terminal-decline checks in
    ``validation/recovery.py``, ``validation/verdict.py`` and
    ``validation/runner.py`` match the text ``"MeasuredInfeasibilityError"``
    in the error string, which this name does not contain. So once the base
    candidates are exhausted, the error goes to the fix loop to re-author a
    reachable layout instead of ending the run. The parent class stays
    terminal."""


__all__ = ["MeasuredInfeasibilityError", "PlacementError",
           "PlacementSamplingError", "PrimitiveResolutionError",
           "UnreachableLayoutError"]
