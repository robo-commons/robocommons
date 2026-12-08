"""Provider-agnostic authoring agent factory.

Single entry point that returns an :class:`AuthoringAgent` for a given
provider. The caller never touches provider-specific imports.

Usage::

    from robocommons.authoring.factory import build_authoring_agent
    from robocommons.core.intake.authoring import AuthoringRequest

    agent = build_authoring_agent(provider="claude_cli")
    result = await agent.author(AuthoringRequest(
        prompt="sort piles of blocks by color into separated bunches",
        domain="blocks",
    ))

Provider selection precedence:
  1. Explicit ``provider`` arg
  2. ``ROBOCOMMONS_AUTHORING_PROVIDER`` env var
  3. Default: ``"claude_cli"``

Provider matrix:

    claude_cli   → subprocess `claude -p`  (Claude Code headless, subscription OAuth)
"""
from __future__ import annotations

import logging
from typing import Any, Callable, Dict, Optional, Tuple

from robocommons.core.env import genv
from robocommons.core.intake.authoring import AuthoringAgent

logger = logging.getLogger(__name__)

DEFAULT_PROVIDER = "claude_cli"
ENV_PROVIDER_VAR = "ROBOCOMMONS_AUTHORING_PROVIDER"


# Canonical provider name (or alias) -> factory `(**kwargs) -> AuthoringAgent`.
# Re-registering a name replaces it, e.g.
#     register_authoring_agent("gemini", _make_gemini, aliases=("gemini-pro",))

_REGISTRY: Dict[str, Callable[..., AuthoringAgent]] = {}
_BUILTIN_REGISTRATIONS_DONE = False


def _canonical(name: str) -> str:
    """Normalize a provider name to its registry key (lowercase, trimmed, '-' -> '_')."""
    return name.lower().strip().replace("-", "_")


def register_authoring_agent(
    name: str,
    factory: Callable[..., AuthoringAgent],
    *,
    aliases: Tuple[str, ...] = (),
) -> None:
    """Register (or replace) a provider and optional aliases.

    Args:
        name: Provider name; stored canonicalized (see ``_canonical``).
        factory: Callable taking kwargs and returning an ``AuthoringAgent``.
            It does its own lazy imports, so registering never imports the adapter.
        aliases: Extra names for the same factory.
    """
    canonical = _canonical(name)
    _REGISTRY[canonical] = factory
    for alias in aliases:
        _REGISTRY[_canonical(alias)] = factory


def _make_claude_cli(**kw: Any) -> AuthoringAgent:
    from robocommons.authoring.claude.agent import ClaudeCLIAuthoringAgent
    return ClaudeCLIAuthoringAgent(**kw)


def _register_builtin_providers() -> None:
    """Register the built-in provider once, on first use rather than at import."""
    global _BUILTIN_REGISTRATIONS_DONE
    if _BUILTIN_REGISTRATIONS_DONE:
        return
    register_authoring_agent("claude_cli", _make_claude_cli, aliases=("claude-cli",))
    _BUILTIN_REGISTRATIONS_DONE = True


def build_authoring_agent(
    *,
    provider: Optional[str] = None,
    **provider_kwargs: Any,
) -> AuthoringAgent:
    """Return an :class:`AuthoringAgent` for ``provider``.

    Args:
        provider: A registered provider name. Defaults to the
            ``ROBOCOMMONS_AUTHORING_PROVIDER`` env var, then ``DEFAULT_PROVIDER``.
        **provider_kwargs: Forwarded to the provider's factory.

    Raises:
        ValueError: ``provider`` is not registered.
        ImportError: the factory's lazy adapter import failed.
    """
    _register_builtin_providers()

    if provider is None:
        provider = genv("AUTHORING_PROVIDER", DEFAULT_PROVIDER)
    canonical = _canonical(provider)

    factory = _REGISTRY.get(canonical)
    if factory is None:
        raise ValueError(
            f"unknown authoring provider {provider!r}. "
            f"Registered: {sorted(set(_REGISTRY))}. "
            f"Register third-party providers via "
            f"`from robocommons.authoring.factory import register_authoring_agent`. "
            f"Providers are not mixed within a run. "
            f"Set via {ENV_PROVIDER_VAR} env var or the 'provider' kwarg."
        )

    return factory(**provider_kwargs)


__all__ = [
    "build_authoring_agent",
    "register_authoring_agent",
    "DEFAULT_PROVIDER",
    "ENV_PROVIDER_VAR",
]
