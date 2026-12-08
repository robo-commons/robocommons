"""
Runtime domain registration and authoring context.

`adapter.py` converts manifests into domain configuration; `context.py`
renders measured asset facts for the authoring prompt.
docs/task_generation.md ("Writing a domain file") covers the domain-file format.
"""
from robocommons.domains.hydration.context import render_asset_facts
from robocommons.domains.hydration.adapter import to_domain_registration, discover_asset_profile
__all__ = [
    "render_asset_facts",
    "to_domain_registration",
    "discover_asset_profile",
]
