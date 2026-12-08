"""Read a framework's modules and classes by dotted path, for the authoring prompts.

No framework names live here; each descriptor passes its own paths
(``frameworks/roboeval/descriptor.py`` builds its API block this way).

- :func:`native_resources`: pointers into the active framework's source for
  the authoring agents.
- :func:`introspect_utility_modules`: signatures of the public functions
  defined in given modules, for the on-demand inspection tool.
- :func:`build_api_block`: the ``<framework_api>`` prompt block of class
  method signatures.
- ``_marked_predicate_names``: methods marked as measured predicates.
"""

from __future__ import annotations

from contextlib import suppress
import importlib
import inspect
import logging
from pathlib import Path
from typing import Any, List, Optional

logger = logging.getLogger(__name__)


def native_resources(domain: str = "") -> dict:
    """Pointers into the active framework's source for the author, specialists and reviewer.

    Returns ``framework``, ``utility_modules`` (the active domain's, if it is
    ``domain``, then the descriptor's), ``simulation_entrypoint`` and
    ``candidate_loader``, plus ``position_ik`` (where ``ik_feasible`` is
    defined), ``source_root`` and ``task_examples`` when available. They are
    places to look, not a full list of capabilities or proof that a helper
    works. Keep this from importing the framework; agents inspect modules on
    demand in the framework's interpreter.
    """
    from robocommons.core.framework import active_framework
    from robocommons.domains import DomainRegistry

    fw = active_framework()
    modules = []
    with suppress(Exception):  # An unregistered domain can still be explored through the descriptor.
        active = DomainRegistry.get_active()
        if getattr(active, "name", None) == domain:
            modules.extend(active.utility_modules or ())
    with suppress(AttributeError, NotImplementedError):
        modules.extend(fw.utility_modules() or ())
    resources = {"framework": fw.name, "utility_modules": list(dict.fromkeys(modules)),
                 "simulation_entrypoint": "robocommons.core.framework.instantiate_env_seeded",
                 "candidate_loader": "robocommons.core.task_runtime.open_task"}
    # Point at the ik_feasible source rather than promise a pose-IK API: it
    # checks position only.
    solver = getattr(fw, "ik_feasible", None)
    if callable(solver):
        with suppress(OSError, TypeError):  # Native extension/builtin: discovery still has the package root.
            resources["position_ik"] = {
                "file": inspect.getsourcefile(solver), "line": inspect.getsourcelines(solver)[1],
                "query": "world position only; inspect implementation and native caller before pose/grasp reuse",
            }
    for key, method in (("source_root", "sandbox_pythonpath"),
                        ("task_examples", "task_library_root")):
        with suppress(Exception):  # Optional hints must not prevent native package/source discovery.
            path = getattr(fw, method)()
            if path and Path(path).is_dir():
                resources[key] = str(Path(path).resolve())
    return resources


# Modules matching these are kept under any task_scope (shared geometry/IK/robot helpers).
_GENERIC_KEEP_TOKENS = ("utils", "robots", "ik", "geometry", "env_utils")


def _scope_assets(task_scope: Optional[Any]) -> Optional[list[str]]:
    """Lowercased asset names from ``task_scope``, or None (no filtering) if unavailable."""
    if task_scope is None:
        return None
    scope_dict = None
    if hasattr(task_scope, "model_dump"):
        try:
            scope_dict = task_scope.model_dump()
        except Exception:
            scope_dict = None
    if scope_dict is None and isinstance(task_scope, dict):
        scope_dict = task_scope
    if scope_dict is None and hasattr(task_scope, "assets_used"):
        scope_dict = {"assets_used": list(getattr(task_scope, "assets_used", []) or [])}
    if scope_dict is None:
        return None
    raw = scope_dict.get("assets_used") or scope_dict.get("assets-used") or []
    try:
        return [str(a).lower() for a in raw]
    except TypeError:
        return None


def _module_passes_scope(mod_path: str, assets_lower: list[str]) -> bool:
    """True if the module path contains a scoped asset name or a generic utility token.

    An empty ``assets_lower`` keeps every module.
    """
    if not assets_lower:
        return True  # no filter signal -> keep everything
    path_low = mod_path.lower()
    if any(asset in path_low for asset in assets_lower):
        return True
    short = mod_path.rsplit(".", 1)[-1].lower()
    if any(tok in path_low or tok in short for tok in _GENERIC_KEEP_TOKENS):
        return True
    return False


def introspect_utility_modules(
    module_paths: list[str],
    task_scope: Optional[Any] = None,
    max_chars: int = 3000,
) -> str:
    """Introspect framework utility modules and return a formatted API reference.

    Args:
        module_paths: Dotted module paths (e.g., ["roboeval.utils.env_utils"]).
        task_scope: optional task proposal (dict or ``TaskProposalOutput``).
            When given with a non-empty ``assets_used``, keeps only modules
            whose dotted path contains one of those asset names or a generic
            token (utils, robots, ik, geometry, env_utils). When None, keeps
            every module.
        max_chars: truncate the result to this many characters, ending with
            a truncation marker. 0 disables the limit.

    Returns:
        One line per public function defined in the modules (signature and
        first docstring line), or "" when there are none.
    """
    if not module_paths:
        return ""

    # Apply task-scope filter to module list.
    assets_lower = _scope_assets(task_scope)
    if assets_lower is not None:
        scoped_paths = [p for p in module_paths if _module_passes_scope(p, assets_lower)]
    else:
        scoped_paths = list(module_paths)

    if not scoped_paths:
        return ""

    lines: List[str] = [
        "UTILITY API REFERENCE (exact signatures -- use these parameter names):"
    ]

    for mod_path in scoped_paths:
        try:
            mod = importlib.import_module(mod_path)
        except ImportError as exc:
            logger.warning("introspect_utility_modules: could not import %s: %s", mod_path, exc)
            continue

        # Short name: "roboeval.utils.env_utils" -> "env_utils"
        short_name = mod_path.rsplit(".", 1)[-1]

        members = inspect.getmembers(mod, predicate=inspect.isfunction)
        for name, fn in members:
            # Skip imported helpers: they waste prompt budget and can crowd out
            # the framework's own functions.
            if name.startswith("_") or fn.__module__ != mod.__name__:
                continue

            try:
                sig = inspect.signature(fn)
            except (ValueError, TypeError):
                logger.debug("Could not get signature for %s.%s", short_name, name)
                continue

            doc = inspect.getdoc(fn) or ""
            # First line only
            first_line = doc.split("\n")[0].strip() if doc else ""

            sig_str = str(sig)
            if first_line:
                lines.append(f"  {short_name}.{name}{sig_str}: {first_line}")
            else:
                lines.append(f"  {short_name}.{name}{sig_str}")

    # Return empty string if no functions found (only header)
    if len(lines) <= 1:
        return ""

    rendered = "\n".join(lines)
    # Bound one on-demand tool result so a broad module cannot flood context.
    if max_chars and len(rendered) > max_chars:
        cutoff = max(0, max_chars - 60)
        rendered = rendered[:cutoff] + "\n... (truncated)"
    return rendered



def _marked_predicate_names(cls_path: str) -> set:
    """Names of methods on ``cls_path`` marked as advertised measured predicates.

    Reads the ``_robocommons_measured`` or ``_roboeval_measured`` marker attribute
    by convention, importing no marker module. Empty set on import failure.
    """
    try:
        mod_path, cls_name = cls_path.rsplit(".", 1)
        mod = importlib.import_module(mod_path)
        cls = getattr(mod, cls_name)
    except Exception as exc:
        logger.debug("framework_api: marked-predicate scan skipped %s (%s)", cls_path, exc)
        return set()
    names: set = set()
    seen: set = set()
    for klass in getattr(cls, "__mro__", [cls]):
        for method_name, fn in vars(klass).items():
            if method_name in seen:
                continue
            # _robocommons_measured is the neutral marker; _roboeval_measured still works.
            mark = (getattr(fn, "_robocommons_measured", None)
                    or getattr(fn, "_roboeval_measured", None))
            if mark is None:
                continue
            seen.add(method_name)
            if mark.get("kind") == "predicate" and mark.get("advertise", True):
                names.add(method_name)
    return names


def _short_annotation(ann: Any) -> str:
    """Render an annotation compactly (drop module prefixes)."""
    if ann is None:
        return "None"
    s = str(ann)
    # Strip 'typing.' and module prefixes for readability
    s = s.replace("typing.", "")
    s = s.replace("<class '", "").replace("'>", "")
    # Trim very long fully-qualified names
    if len(s) > 60:
        s = s.rsplit(".", 1)[-1]
    return s


def _extract_method_lines(cls_path: str, include: Optional[set]) -> List[str]:
    """Formatted signature lines for methods of ``cls_path``.

    ``include`` names the methods to surface; ``None`` = all public defs.
    Empty list on import failure (caller skips the section)."""
    try:
        mod_path, cls_name = cls_path.rsplit(".", 1)
        mod = importlib.import_module(mod_path)
        cls = getattr(mod, cls_name)
    except Exception as exc:
        logger.debug("framework_api: skip %s (%s)", cls_path, exc)
        return []
    if include is None:
        include = {n for n in dir(cls)
                   if not n.startswith("_") and callable(getattr(cls, n, None))}
    out: List[str] = []
    for name in sorted(include):
        fn = getattr(cls, name, None)
        if fn is None:
            continue
        try:
            sig = inspect.signature(fn)
            # Drop `self`: authors need the call-site shape.
            params = [p for p in sig.parameters.values() if p.name != "self"]
            sig_clean = "(" + ", ".join(str(p) for p in params) + ")"
            ret = sig.return_annotation
            ret_str = ""
            if ret is not inspect.Signature.empty:
                ret_str = f" -> {_short_annotation(ret)}"
        except (TypeError, ValueError):
            continue
        doc = inspect.getdoc(fn) or ""
        first = doc.split("\n")[0].strip() if doc else ""
        line = f"  {name}{sig_clean}{ret_str}"
        if first:
            line += f"  # {first[:90]}"
        out.append(line)
    return out


def build_api_block(
    *,
    sections: List[dict],
    extra_tail: str = "",
    max_chars: int = 5200,
    domain: Optional[str] = None,
) -> str:
    """Build the ``<framework_api>`` prompt block from a descriptor's sections.

    ``sections`` is an ordered list of dicts, each either
      {"text": str}                                — verbatim section, or
      {"title": str, "cls_path": str,
       "include": set|None,                        — None = all public defs
       "banner_note": str (optional, "\\n"-terminated)}
                                                   — signatures introspected
                                                     live; skipped when the
                                                     class fails to import.
    ``max_chars`` truncates the ``<framework_api>`` block only. ``extra_tail``
    (hand-written conventions) goes after it in its own
    ``<construction_contract>`` block, so truncation never cuts it. Relations
    learned from earlier tasks (``render_learned_predicates_block``) come last,
    scoped to ``domain`` when given. Returns "" when no section and no
    ``extra_tail`` renders.
    """
    rendered_sections: List[str] = []
    for spec in sections:
        if "text" in spec:
            rendered_sections.append(spec["text"])
            continue
        lines = _extract_method_lines(spec["cls_path"], spec.get("include"))
        if lines:
            rendered_sections.append(
                spec["title"] + "\n" + spec.get("banner_note", "")
                + "\n".join(lines)
            )

    rendered = ""
    if rendered_sections:
        rendered = ("<framework_api>\n" + "\n\n".join(rendered_sections)
                    + "\n</framework_api>")
        if max_chars and len(rendered) > max_chars:
            cutoff = max(0, max_chars - 80)
            rendered = (
                rendered[:cutoff]
                + "\n# ... (framework_api truncated to budget)\n</framework_api>"
            )

    if extra_tail:
        contract = ("<construction_contract>\n" + extra_tail.rstrip()
                    + "\n</construction_contract>")
        rendered = (rendered + "\n\n" + contract) if rendered else contract

    if not rendered:
        return ""

    # Append verified relations learned from prior tasks (own block and budget).
    with suppress(Exception):
        from robocommons.bank.predicate_patterns import render_learned_predicates_block
        learned = render_learned_predicates_block(domain=domain)
        if learned:
            rendered = rendered + "\n\n" + learned

    return rendered

