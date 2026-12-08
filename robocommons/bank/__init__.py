"""Searchable task evaluation repository, bundle curation, and learned pattern memory.

``robocommons.bank`` turns validated task candidates into self-contained evaluation
bundles under ``results/sessions/`` (and legacy ``results/runs/``), tracks steering
lineage across versions, harvests verified code idioms and novel relations for
future authoring sessions, and exposes keyword/natural-language search over
accepted bundles via ``robocommons.bank.search`` (``robocommons-search``).
"""
from __future__ import annotations
