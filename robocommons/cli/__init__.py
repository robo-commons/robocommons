"""robocommons.cli — command-line entrypoints for the authoring pipeline.

The developer entrypoint is ``python -m robocommons.cli.author`` (see
author.py); the interactive multi-turn flow is ``robocommons.cli.hitl_loop``
plus the agentic MCP authoring tools
(``robocommons/tools/authoring_tools.py``). Gate-based HITL transports
live in ``robocommons.core.session.hitl_gates``.
"""
