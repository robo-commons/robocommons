"""The Claude Code authoring session: ``claude -p`` with mounted skills, specialist agents,
MCP tools and the stage hook. Uses the Claude Code account login, not ANTHROPIC_API_KEY."""
from robocommons.authoring.claude.agent import ClaudeCLIAuthoringAgent

__all__ = ["ClaudeCLIAuthoringAgent"]
