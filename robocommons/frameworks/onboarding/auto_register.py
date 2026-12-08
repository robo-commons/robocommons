"""Discover, generate, and validate a domain-local ``FrameworkDescriptor``.

High-level role:
  Entrypoint and readiness gate for zero-shot framework onboarding. Given a
  domain directory and manifest metadata, ensures ``robocommons_descriptor.py``
  exists, validates against the ``FrameworkDescriptor`` protocol, activates it
  process-wide, and reports any remaining authoring blockers.

Low-level layout:
  1. Path & activation helpers: ``descriptor_path``, ``_package_path``,
     ``_activate``, ``_emit_descriptor_activated``.
  2. ``ensure_framework_descriptor`` / ``_ensure``: loads a cached descriptor
     or runs ``validate_and_cache_construction`` -> ``discover_descriptor_draft``
     -> ``render_descriptor_draft`` (defaulting ``example_roots="auto"``).
  3. Readiness gates: ``crawl_outdated`` (``CRAWL_FORMAT`` check) and
     ``onboarding_gaps`` (stub/TODO and ``sandbox_pythonpath`` checks, exempting
     ``build_probe_env`` on zero-``framework_prop_classes`` domains).
"""
from __future__ import annotations

import ast
from contextlib import suppress
import importlib
import json
import re
import sys
from pathlib import Path
from typing import Optional

__all__ = ["crawl_outdated", "ensure_framework_descriptor", "onboarding_gaps"]


def descriptor_path(domain_dir: Path) -> Path:
    """Path of the domain's descriptor module (``robocommons_descriptor.py``)."""
    return Path(domain_dir) / "robocommons_descriptor.py"


def _stderr(msg: str) -> None:
    print(f"[auto_register] {msg}", file=sys.stderr, flush=True)


def _package_path(domain_dir: Path) -> str:
    """Dotted package path of ``domain_dir`` (e.g. robocommons.domains.kitchen_robocasa).

    Walks up while parents are packages and puts the top package's parent on
    sys.path so the module can be imported."""
    p = domain_dir.resolve()  # absolute, so the walk ends at the root
    parts = [p.name]          # (Path('.').parent is itself: an infinite loop)
    while p != p.parent and (p.parent / "__init__.py").is_file():
        p = p.parent
        parts.insert(0, p.name)
    anchor = str(p.parent)
    if anchor not in sys.path:
        sys.path.insert(0, anchor)
    return ".".join(parts)


def _activate(spec: str) -> Optional[str]:
    from robocommons.core.framework import set_framework_by_name, validate_descriptor
    report = validate_descriptor(spec)
    if not report["ok"]:
        _stderr(f"descriptor {spec!r} rejected: {report['errors']}")
        return None
    for warning in report.get("warnings") or ():
        _stderr(f"descriptor warning: {warning}")
    if set_framework_by_name(spec):
        return spec
    _stderr(f"descriptor spec {spec!r} did not activate")
    return None


def _evidence_from_draft(draft: dict) -> str:
    """Short provenance of the crawl's main choices, for the run bundle."""
    parts = []
    for k in ("physics_handle", "resolve_body_id", "settle", "env_hooks",
              "placement_style", "base_class_decl"):
        v = draft.get(k)
        val = v[0] if isinstance(v, tuple) else v
        if val is not None:
            parts.append(f"{k}={str(val)[:40]}")
    return "; ".join(parts)


def _emit_descriptor_activated(framework: str, spec: Optional[str],
                               source: str, evidence: str) -> None:
    """Emit a DescriptorActivated event for the run bundle; never raises."""
    if not spec:
        return
    with suppress(Exception):
        from robocommons.core.session.event_loop import (
            DescriptorActivated, emit_event_sync)
        emit_event_sync(DescriptorActivated(
            framework=str(framework), spec=str(spec),
            source=str(source), evidence=str(evidence)[:1000]))


def ensure_framework_descriptor(domain_dir: Path, metadata: dict, *,
                                domain: str) -> Optional[str]:
    """Activate the domain's FrameworkDescriptor, generating one if there is no file yet.

    Generation crawls the manifest's ``framework_env_class`` and writes the
    descriptor (and an empty ``__init__.py`` if missing) into ``domain_dir``.
    Returns the activated ``'module:Class'`` spec, or None; errors are logged
    to stderr, not raised. A caller with an explicit framework request must
    reject None rather than use a default."""
    try:
        return _ensure(Path(domain_dir), metadata or {}, domain)
    except Exception as exc:
        _stderr(f"AUTO-REGISTER FAILED for domain {domain!r} "
                f"({type(exc).__name__}: {exc}); "
                f"escalation: the agentic framework-onboarding skill")
        return None


def _ensure(domain_dir: Path, metadata: dict, domain: str) -> Optional[str]:
    desc_path = descriptor_path(domain_dir)
    init_path = domain_dir / "__init__.py"

    # A descriptor file already on disk wins.
    if desc_path.is_file():
        text = desc_path.read_text()  # the Descriptor class, not a helper above it
        m = (re.search(r"^class\s+(\w+Descriptor)\b", text, re.MULTILINE)
             or re.search(r"^class\s+(\w+)", text, re.MULTILINE))
        if not m:
            _stderr(f"{desc_path} exists but defines no class — regenerate it "
                    f"(delete the file) or fix it by hand")
            return None
        if not init_path.exists():
            init_path.write_text("")
        mod_name = f"{_package_path(domain_dir)}.{desc_path.stem}"
        importlib.invalidate_caches()
        if mod_name in sys.modules:
            importlib.reload(sys.modules[mod_name])
        activated = _activate(f"{mod_name}:{m.group(1)}")
        _emit_descriptor_activated(domain, activated, "cached",
                                   f"persisted {desc_path.name}")
        return activated

    # Otherwise generate one from the manifest's framework pointers.
    env_class = metadata.get("framework_env_class")
    if not env_class:
        return None  # no env class, nothing to generate from

    from robocommons.frameworks.onboarding.descriptor_crawl import (
        discover_descriptor_draft,
        render_descriptor_draft,
    )

    kwargs: dict = {}
    for meta_key, kw in (("framework_task_class", "task_class_path"),
                         ("framework_surface_class", "surface_class_path"),
                         ("framework_object_manager", "object_manager_path")):
        if metadata.get(meta_key):
            kwargs[kw] = str(metadata[meta_key])
    roots = metadata.get("framework_example_roots") or ()
    if roots:
        import robocommons
        base = Path(robocommons.__file__).resolve().parents[1]  # dir containing robocommons/
        resolved = []
        for r in roots:
            p = Path(r)
            # Relative roots: domain_dir, repo root, then CWD. Log a miss: it
            # loses scene_for_preset evidence.
            cand = p if p.is_absolute() else (domain_dir / p)
            if not cand.is_dir() and not p.is_absolute() and (base / p).is_dir():
                cand = base / p
            if not cand.is_dir() and not p.is_absolute() and Path.cwd().joinpath(p).is_dir():
                cand = Path.cwd() / p
            if not cand.is_dir():
                import sys as _sys
                print(f"[auto_register] example root {r!r} not found "
                      f"(tried {cand}) — scene/boot evidence from it is lost",
                      file=_sys.stderr, flush=True)
                continue
            resolved.append(str(cand))
        kwargs["example_roots"] = resolved
    else:
        kwargs["example_roots"] = "auto"

    # A private physics handle (robosuite's env.sim) is invisible to the static
    # crawl, and without it the draft cannot use measured_raw placement; find it
    # on a validated boot. Ledger-cached; fail-open.
    robot_base_body = None
    rig_camera = None
    try:
        from robocommons.frameworks.onboarding.descriptor_crawl import validate_and_cache_construction
        out = validate_and_cache_construction(
            str(env_class),
            kwargs.get("example_roots", "auto"),
            task_class_path=kwargs.get("task_class_path"),
        )
        recipe = out.get("recipe") or {}
        seam = recipe.get("control_seam")
        if seam:
            kwargs["control_seam"] = seam
        rig_camera = recipe.get("rig_camera")
        if rig_camera:
            kwargs["rig_camera"] = rig_camera
        # From the same boot; absent means no robot member is drafted.
        robot_base_body = recipe.get("robot_base_body")
    except Exception as exc:
        _stderr(f"control-seam research skipped "
                f"({type(exc).__name__}: {exc}) — drafting statically")

    draft = discover_descriptor_draft(
        str(env_class),
        tuple(metadata.get("framework_prop_classes") or ()),
        framework_name=domain, **kwargs)
    class_name = "".join(w.capitalize() for w in domain.split("_")) + "Descriptor"
    src = render_descriptor_draft(
        draft, class_name=class_name,
        # Manifest override; empty means the current interpreter.
        runtime_python=str(metadata.get("runtime_python") or ""),
        robot_base_body=robot_base_body,
        rig_camera=rig_camera,
    )

    if not init_path.exists():
        init_path.write_text("")
    desc_path.write_text(src)

    mod_name = f"{_package_path(domain_dir)}.{desc_path.stem}"
    importlib.invalidate_caches()
    if mod_name in sys.modules:  # regenerated in this process: replace the class
        importlib.reload(sys.modules[mod_name])
    else:
        importlib.import_module(mod_name)  # importable module, not file-location exec
    spec = f"{mod_name}:{class_name}"

    # Warn, without blocking, when this shadows a named descriptor whose
    # eval-plug members the crawl cannot draft.
    with suppress(Exception):
        from robocommons.core.framework import resolve_framework as _rf
        _named = _rf(domain)
        if _named is not None and type(_named).__module__ != mod_name:
            _dropped = [m for m in ("emit_companions", "emit_episode_spec")
                        if callable(getattr(_named, m, None))]
            if _dropped:
                _stderr(
                    f"GENERATED descriptor SHADOWS named descriptor "
                    f"{type(_named).__name__} which carries eval-plug members "
                    f"{_dropped} the crawl cannot draft — authored tasks would "
                    f"validate GREEN yet be undispatchable. Keep `framework: "
                    f"{domain}` NAMED in the manifest unless you port the "
                    f"eval plug by hand.")
    activated = _activate(spec)
    _emit_descriptor_activated(domain, activated, "generated",
                               _evidence_from_draft(draft))
    return activated


def crawl_outdated(domain_dir: Path) -> bool:
    """True when the persisted descriptor's CRAWL_FORMAT stamp is missing or
    older than the crawler's (crawl/render.py). False when there is no file."""
    from robocommons.frameworks.onboarding.crawl.render import CRAWL_FORMAT
    try:
        tree = ast.parse(descriptor_path(domain_dir).read_text())
    except (OSError, SyntaxError):
        return False
    stamps = [n.value.value for n in tree.body
              if isinstance(n, ast.Assign) and isinstance(n.value, ast.Constant)
              and [ast.unparse(t) for t in n.targets] == ["CRAWL_FORMAT"]]
    return not (stamps and isinstance(stamps[0], int) and stamps[0] >= CRAWL_FORMAT)


def onboarding_gaps(domain_dir: Path, spec: Optional[str], *,
                    metadata: Optional[dict] = None) -> list[str]:
    """What still blocks authoring on a generated descriptor; an empty list means ready.

    ``cli.author`` launches the framework-onboarding session while this is
    non-empty, and the skill runs this module's ``__main__`` to check its own
    work. ``validate_descriptor`` (applied by ``_activate``) checks the
    descriptor's shape; this adds what that cannot see: an outdated
    ``CRAWL_FORMAT``, methods whose stub raises ``NotImplementedError`` or a
    ``TODO(crawl)`` error (exempting ``build_probe_env`` when the manifest
    declares zero ``framework_prop_classes``), and a missing
    ``sandbox_pythonpath`` source root."""
    if not spec:
        return ["no descriptor validated and activated; see the [auto_register] lines above"]
    desc = descriptor_path(domain_dir)
    try:
        tree = ast.parse(desc.read_text())
    except (OSError, SyntaxError) as exc:
        return [f"{desc}: {exc}"]
    if metadata is None:
        manifest_file = Path(domain_dir) / "manifest.yaml"
        if manifest_file.is_file():
            with suppress(Exception):
                import yaml
                raw = yaml.safe_load(manifest_file.read_text()) or {}
                if isinstance(raw, dict):
                    metadata = raw.get("metadata") if isinstance(raw.get("metadata"), dict) else raw
    has_prop_classes = bool((metadata or {}).get("framework_prop_classes"))
    gaps = []
    if crawl_outdated(domain_dir):
        gaps.append("CRAWL_FORMAT: descriptor predates the crawler's current format; an "
                    f"authoring run re-crawls it and keeps this file as {desc.name}.prev")
    # A raising stub is still callable(), so capability probes (e.g.
    # task_spec._framework_clone_capable) read it as supported and crash later.
    # Exceptions:
    # - config-registry paradigm: instantiate_env raises and build_env_from_registry
    #   falls back to a real build_from_config.
    # - fixture + donor-MJCF domains (zero framework_prop_classes): build_probe_env
    #   is never called with native prop classes.
    defs = {n.name: n for n in ast.walk(tree) if isinstance(n, ast.FunctionDef)}

    def raises(fn) -> bool:
        body = [s for s in fn.body if not (isinstance(s, ast.Expr)
                                           and isinstance(s.value, ast.Constant))]
        stub = (len(body) == 1 and isinstance(body[0], ast.Raise)
                and "NotImplementedError" in ast.unparse(body[0]))
        return stub or any(isinstance(n, ast.Raise) and "TODO(crawl)" in ast.unparse(n)
                           for n in ast.walk(fn))

    for name, fn in defs.items():
        if name == "build_probe_env" and not has_prop_classes:
            continue
        if raises(fn) and not (name == "instantiate_env" and "build_from_config" in defs
                               and not raises(defs["build_from_config"])):
            gaps.append(f"{name}: stub raises NotImplementedError; implement it from "
                        "native evidence, or delete it if it is optional and the "
                        "framework lacks the capability")
    from robocommons.core.framework import resolve_framework
    fw = resolve_framework(spec)
    getter = getattr(fw, "sandbox_pythonpath", None)
    try:
        root = getter() if callable(getter) else None
    except Exception as exc:
        root, gaps = None, gaps + [f"sandbox_pythonpath raised {type(exc).__name__}: {exc}"]
    if not root or not Path(root).is_dir():
        gaps.append("sandbox_pythonpath: no native source root, so authoring agents get "
                    "no native source map")
    return gaps


if __name__ == "__main__":
    # Gate CLI: python -m robocommons.frameworks.onboarding.auto_register <manifest.yaml>
    # Same metadata localization as cli.author (DomainManifest.from_yaml).
    from robocommons.core.intake.manifest_input import DomainManifest
    manifest = Path(sys.argv[1]).resolve()
    dm = DomainManifest.from_yaml(str(manifest))
    found = ensure_framework_descriptor(manifest.parent, dm.metadata, domain=dm.domain)
    gaps = onboarding_gaps(manifest.parent, found, metadata=dm.metadata)
    from robocommons.core.framework import optional_capabilities, resolve_framework
    fw = resolve_framework(found) if found else None
    # Informational: optional members (core/framework.py OPTIONAL_MEMBERS) the
    # descriptor provides natively; missing ones take a generic fallback.
    print(json.dumps({"ok": not gaps, "spec": found, "gaps": gaps,
                      **({"optional_capabilities": optional_capabilities(fw)} if fw else {})},
                     indent=2))
    sys.exit(0 if not gaps else 1)
