"""The blocks domain: tabletop cubes and goal patches, declared by ``manifest.yaml``.

The prop classes (ColoredCube, SemanticCube, GoalPatch, Table) are RoboEval
built-ins, registered in the ``AssetRegistry`` by
``robocommons.frameworks.roboeval.seed_assets``. The domain has no predicates
module of its own: generated tasks check success with the framework's measured
predicates (``is_on``, ``is_inside``, ``is_supported``, ``is_left_of``, ...).
"""
from __future__ import annotations
