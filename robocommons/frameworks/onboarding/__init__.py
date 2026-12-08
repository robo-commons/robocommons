"""Onboarding a new simulator framework, plus framework-neutral introspection.

``auto_register`` finds or generates a domain's descriptor and reports what
still blocks authoring; ``descriptor_crawl`` drafts a descriptor from the
framework's classes; ``session`` runs the onboarding skill. The package
re-exports ``introspect_utility_modules`` and ``native_resources`` from
``module_introspector`` lazily (PEP 562), so importing it imports nothing else.
"""

__all__ = ["introspect_utility_modules", "native_resources"]


def __getattr__(name: str):
    if name in __all__:
        from robocommons.frameworks.onboarding import module_introspector
        return getattr(module_introspector, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
