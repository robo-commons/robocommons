"""Command-line entry point for manifest-driven task authoring.

    $ python -m robocommons.cli.author \\
        --domain kitchen \\
        --prompt "Put the apple on the plate"
    $ robocommons-author \\
        --domain blocks \\
        --prompt "Stack the red cube on the blue cube"

Only argument parsing and result printing; the work is done by
:class:`SandboxedOrchestrator`.
"""
from __future__ import annotations

from robocommons.core.env import state_dir

import argparse
import asyncio
from contextlib import suppress
import importlib.util
import json
import sys
from pathlib import Path

from robocommons.core.intake.manifest_input import (
    AssetSpec, ConstraintDecl, DomainManifest,
)
from robocommons.authoring.orchestrator import OrchestrationConfig, SandboxedOrchestrator


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="robocommons.cli.author",
        description="Manifest-driven task authoring for the active framework.",
    )
    p.add_argument(
        "--domain", "-d", required=True, type=Path,
        help="Shipped domain name (blocks, kitchen, kitchen_libero, kitchen_molmo, kitchen_robocasa) or path to a DomainManifest YAML file.",
    )
    p.add_argument(
        "--check", action="store_true",
        help="Check manifest, native imports, declared asset files and MCP startup "
             "without starting Claude or generating a task.",
    )
    p.add_argument(
        "--preset", default="",
        help="Use another scene preset for this run, e.g. --domain blocks --preset "
             "workbench. RoboEval domains only; checked against available_presets "
             "when the domain lists them. For MolmoSpaces, set preset in a copy of "
             "the domain file.",
    )
    p.add_argument(
        "--asset", action="append", default=[], metavar="CLS=XML",
        help="Add a brand-new on-disk asset to THIS session (repeatable): "
             "CLS=path/to.xml. The class is machine-wrapped + registered and "
             "rides the existing xml_path arbitration — lets a session author "
             "with any asset without editing the manifest. e.g. "
             "--asset Widget=xmls/props/widget.xml",
    )
    p.add_argument(
        "--prompt", "-p", default="",
        help="End-user natural-language task description (base authoring). "
             "Omit when using --modify, or in --interactive mode (you'll be asked).",
    )
    p.add_argument(
        "--modify", "-m", default="",
        help="Steer a prior task with a plain-English change (e.g. "
             "\"now push the toaster lever\"). Defaults to the most recent run; "
             "pass --parent-run <run_id> to steer a specific earlier one.",
    )
    p.add_argument(
        "--parent-run", default="",
        help="run_id of the bundle to modify (resolved under results/sessions and results/runs).",
    )
    p.add_argument(
        "--parent-run-dir", default="",
        help="Explicit path to the parent bundle directory.",
    )
    p.add_argument(
        "--steer-mode", default="auto", choices=["auto", "add", "replace"],
        help="How a --modify turn is applied: auto (default) and add keep the "
             "existing request and add the change; replace builds the request "
             "from the change alone. Only used with --modify.",
    )
    p.add_argument(
        "--provider", default="claude_cli",
        choices=["claude_cli"],
        help="Code-author provider.",
    )
    p.add_argument(
        "--semantic-gate", action=argparse.BooleanOptionalAction, default=None,
        help="After export, independently review semantics and feed findings back "
             "for progress-backed repair/revalidation within a shared budget. "
             "Default: mechanical validation only. "
             "Also enabled by ROBOCOMMONS_SEMANTIC_GATE=1; never retracts exported files.",
    )
    p.add_argument(
        "--mechanical-gate", action=argparse.BooleanOptionalAction, default=None,
        help="Require mechanical pass (default on). Off keeps diagnostics and exported "
             "artifacts without claiming mechanical validity; semantic gating is independent.",
    )
    p.add_argument(
        "--interpreter", default="session", choices=["session"],
        help="Tool-enabled authoring session that interprets and implements the task request.",
    )
    p.add_argument(
        "--pre-resolved-goals", default="",
        help="JSON array of {kind, params} goal dicts the author must satisfy.",
    )
    # None keeps OrchestrationConfig's budgets, shared with the MCP tools and -i.
    p.add_argument("--max-turns", type=int, default=None)
    p.add_argument("--cpu-seconds", type=int, default=None)
    p.add_argument("--wall-seconds", type=float, default=None)
    p.add_argument(
        "--lineage-root", default=str(state_dir() / "lineage"),
        help="Lineage index root.",
    )
    p.add_argument(
        "--no-auto-approve", action="store_true",
        help="Disable auto-approve of plan mode flag (default: auto-approve).",
    )
    p.add_argument(
        "--interactive", "-i", action="store_true",
        help="Multi-turn human-in-the-loop: review the plan before codegen, then "
             "modify-or-new-task after validation (reuses author/modify + the HITL "
             "gate router). ASKS you for the first task if --prompt is omitted "
             "(the preferred flow); steer at the gates from there.",
    )
    return p


def _resolve_domain_arg(value: str):
    """The manifest path for ``--domain``: a name like ``blocks`` maps to the in-repo domain.

    Paths pass through; an unknown name exits listing the available domains."""
    from pathlib import Path
    p = Path(value)
    if p.suffix in (".yaml", ".yml") or p.exists():
        return value
    domains_root = Path(__file__).resolve().parents[1] / "domains"
    candidate = domains_root / value / "manifest.yaml"
    if candidate.is_file():
        return str(candidate)
    available = sorted(
        d.name for d in domains_root.iterdir()
        if (d / "manifest.yaml").is_file()
    )
    raise SystemExit(
        f"[cli.author] unknown domain {value!r}. Pass a manifest path "
        f"or one of the registered domains: {available}"
    )


def load_authoring_domain(
    domain_arg: str, *, preset: str = "", extra_assets: tuple = (),
    onboard: bool = True, record_session: bool = True,
) -> "DomainManifest":
    """Load a domain name or path as an authoring-ready intake DomainManifest.

    The loader shared by the CLI and the MCP authoring tools: from_yaml,
    framework activation (generating a descriptor if needed), reference-corpus
    discovery and unseen-asset registration. Returns the intake DomainManifest,
    not the pydantic one ``load_manifest`` returns.

    ``preset`` overrides the scene preset for this session and must be in the
    manifest's ``available_presets`` when it lists them. ``extra_assets`` are
    ``CLS=path/to.xml`` strings added as xml_path assets. With ``onboard``, a
    descriptor that fails ``onboarding_gaps`` launches the onboarding session
    and the domain is reloaded once with ``onboard=False``."""
    manifest_path = _resolve_domain_arg(domain_arg)
    domain = DomainManifest.from_yaml(manifest_path)
    # Name-based lookups in this process, the MCP server and sandbox children
    # resolve the domain to this file (domains.manifest.loader.resolve_manifest_path).
    from robocommons.core.env import set_runtime_env
    if record_session:
        set_runtime_env("MANIFEST_PATH", domain.metadata["manifest_source"])
    _own_preset = domain.preset
    if preset:
        _avail = domain.metadata.get("available_presets") or []
        if _avail and preset not in _avail and preset != domain.preset:
            raise SystemExit(
                f"[cli.author] preset {preset!r} not in this domain's "
                f"available_presets={list(_avail)}. Pass one of those, or a "
                f"manifest that does not pin the list."
            )
        # Frozen dataclass: set both the field and metadata['preset'] so the
        # compiler and the hydration loader agree.
        object.__setattr__(domain, "preset", preset)
        domain.metadata["preset"] = preset
        # An explicit --preset is a request field; validation checks the code uses it.
        domain.metadata["preset_override"] = preset
        _note = "" if _avail else (
            " (manifest lists no available_presets — trusting the framework "
            "resolver)"
        )
        print(f"[cli.author] preset override -> {preset}{_note}",
              file=sys.stderr)
    if extra_assets:
        # Added before unseen-asset registration below, so they are wrapped and
        # registered like manifest xml_path assets.
        _new: list = []
        for _entry in extra_assets:
            _s = str(_entry)
            if "=" not in _s:
                raise SystemExit(
                    f"[cli.author] --asset must be CLS=path/to.xml, got {_s!r}")
            _cls, _xml = (x.strip() for x in _s.split("=", 1))
            if not _cls or not _xml:
                raise SystemExit(
                    f"[cli.author] --asset {_s!r}: both CLS and XML required")
            _new.append(AssetSpec(cls=_cls, properties={"xml_path": _xml}))
        object.__setattr__(
            domain, "assets", tuple(domain.assets) + tuple(_new))
        # Recorded in the task's replay command.
        domain.metadata["session_assets"] = [f"{a.cls}={a.properties['xml_path']}" for a in _new]
        print(f"[cli.author] session assets added: {[s.cls for s in _new]}",
              file=sys.stderr)
    # The MCP server's tools reload this domain by name; pass them this
    # session's --preset and --asset choices too (tools.authoring_tools._resolve_domain).
    # Tool lookups pass record_session=False so they never replace the session's.
    if record_session:
        _record_session_options(name=domain.domain, manifest=domain.metadata["manifest_source"],
                                preset=preset or "", assets=[str(a) for a in extra_assets])
    # Same loading steps as domains.manifest.loader.load_manifest.
    from robocommons.domains.manifest.loader import (
        _autodiscover_reference_corpus,
        activate_framework_for_manifest,
    )
    fw_spec = domain.metadata.get("framework")
    activated = False
    if fw_spec:
        try:
            activated = activate_framework_for_manifest(fw_spec)
        except ValueError:
            if not domain.metadata.get("framework_env_class"):
                raise
        print(f"[cli.author] framework={fw_spec} "
              f"{'ACTIVATED' if activated else 'unresolved -> default'}",
              file=sys.stderr)
    # No importable descriptor but an env class: crawl one, save it beside the
    # manifest, validate and activate it.
    if not activated and domain.metadata.get("framework_env_class"):
        from pathlib import Path

        from robocommons.frameworks.onboarding.auto_register import (
            ensure_framework_descriptor,
            onboarding_gaps,
        )
        _dir = Path(manifest_path).resolve().parent
        _spec = ensure_framework_descriptor(_dir, domain.metadata, domain=domain.domain)
        _gaps = onboarding_gaps(_dir, _spec, metadata=domain.metadata)
        _pkg = str(domain.metadata["framework_env_class"]).split(":")[0].split(".")[0]
        if not _spec and importlib.util.find_spec(_pkg) is None:
            # Infrastructure, not onboarding: no session can install the framework.
            raise ValueError(f"Framework package {_pkg!r} is not importable from "
                             f"{sys.executable}; run in the framework's environment.")
        if _gaps:
            # /framework-onboarding loads from <checkout>/.claude/skills, which only
            # an authoring session mounts otherwise; mount it before it is needed.
            from robocommons.authoring.claude.agent import _ensure_skill_mounts
            from robocommons.core.env import repo_root
            _ensure_skill_mounts(Path(repo_root()).resolve())
        if _gaps and onboard:
            _onboard_framework(Path(manifest_path), _gaps)
            return load_authoring_domain(domain_arg, preset=preset,
                                         extra_assets=extra_assets, onboard=False)
        if _gaps:
            raise ValueError(
                f"Framework {domain.domain!r} is not onboarded: {_gaps}. Run "
                f"/framework-onboarding {manifest_path}, or an authoring run of "
                f"robocommons.cli.author (not --check), which launches it.")
        print(f"[cli.author] framework AUTO-REGISTERED spec={_spec}", file=sys.stderr)
    from robocommons.core.framework import active_framework, validate_domain_options
    validate_domain_options(domain.metadata)
    # --preset swaps the preset file a domain boots, so it needs an adapter that
    # resolves preset files (RoboEval's preset_asset_types). MolmoSpaces takes its
    # house from the domain file; LIBERO tasks boot their own BDDL file.
    if preset and preset != _own_preset and not callable(
            getattr(active_framework(), "preset_asset_types", None)):
        raise SystemExit(
            f"[cli.author] --preset is not supported for domain {domain.domain!r}: it applies to "
            f"RoboEval domains. For MolmoSpaces, set 'preset: {preset}' in a copy of the domain file.")
    if not domain.metadata.get("reference_corpus"):
        with suppress(Exception):
            _corpus = _autodiscover_reference_corpus(domain.domain)
            if _corpus:
                domain.metadata["reference_corpus"] = _corpus
                print(f"[cli.author] reference_corpus auto-discovered "
                      f"({len(_corpus)} tasks)", file=sys.stderr)
    # from_yaml, unlike load_manifest, does not register unseen assets; do it
    # here so xml_path assets get their articulated wrappers.
    try:
        from robocommons.frameworks.roboeval.unseen_assets import register_unseen_assets_from_manifest
        wrapped = register_unseen_assets_from_manifest(domain)
        if wrapped:
            print(f"[cli.author] auto-registered unseen assets {wrapped}",
                  file=sys.stderr)
    except Exception as exc:
        print(f"[cli.author] unseen-asset auto-register skipped ({exc})",
              file=sys.stderr)
    domain.metadata["domain_assets"] = [
        {
            "cls": a.cls,
            "role": a.role,
            "count": a.count,
            "properties": dict(a.properties or {}),
        }
        for a in getattr(domain, "assets", ())
    ]
    print(f"[cli.author] domain={domain.domain} "
          f"assets={len(domain.assets)} invariants={len(domain.constraints)}",
          file=sys.stderr)
    return domain


ONBOARDING_ROUNDS = 2


def _onboard_framework(manifest: Path, gaps: list) -> None:
    """Run onboarding sessions until ``onboarding_gaps`` reports none.

    Stops early when the agent declines (raises ValueError) or after
    ``ONBOARDING_ROUNDS`` rounds. Each round re-reads the manifest, which the
    session may correct. A descriptor that ``crawl_outdated`` flags is
    re-crawled first; the previous one stays beside it as
    <descriptor>.py.prev for the session to consult."""
    from robocommons.frameworks.onboarding.session import run_onboarding_session
    from robocommons.frameworks.onboarding.auto_register import (
        crawl_outdated,
        ensure_framework_descriptor,
        onboarding_gaps,
    )
    domain_dir = manifest.resolve().parent
    if crawl_outdated(domain_dir):
        from robocommons.frameworks.onboarding.auto_register import descriptor_path
        desc = descriptor_path(domain_dir)
        desc.replace(desc.with_name(desc.name + ".prev"))
        meta = DomainManifest.from_yaml(str(manifest))
        gaps = onboarding_gaps(domain_dir, ensure_framework_descriptor(
            domain_dir, meta.metadata, domain=meta.domain), metadata=meta.metadata)
        if not gaps:
            return
    session = None
    for _ in range(ONBOARDING_ROUNDS):
        receipt = run_onboarding_session(manifest, gaps, resume=session)
        print(f"[cli.author] onboarding round: status={receipt['status']} "
              f"cost_usd={receipt['cost_usd']} transcript={receipt['transcript']}"
              + ("" if receipt["status"] == "onboarded"
                 else f" summary={receipt['summary'][:500]!r}"), file=sys.stderr)
        session = receipt["session_id"]
        meta = DomainManifest.from_yaml(str(manifest))
        gaps = onboarding_gaps(manifest.resolve().parent, ensure_framework_descriptor(
            manifest.resolve().parent, meta.metadata, domain=meta.domain),
            metadata=meta.metadata)
        if not gaps:
            return  # the gate, not the agent's self-report, decides
        if receipt["status"] == "declined":
            raise ValueError(f"Framework onboarding declined: {receipt['summary']} "
                             f"(members: {receipt['declined_members']})")
        if not session:
            return


def _print_domain_assets(domain) -> None:
    """Print the domain's manifest assets grouped by role for interactive mode."""
    from robocommons.core.session.hitl_gates import _fmt_assets

    assets = [
        {
            "cls": a.cls,
            "role": a.role,
            "count": a.count,
            "properties": dict(a.properties or {}),
        }
        for a in getattr(domain, "assets", ())
    ]
    if not assets:
        return
    preset = (getattr(domain, "preset", None)
              or dict(getattr(domain, "metadata", {}) or {}).get("preset"))
    robot = dict(getattr(domain, "metadata", {}) or {}).get("robot")
    header = [f"domain={domain.domain}"]
    if preset:
        header.append(f"preset={preset}")
    if robot:
        header.append(f"robot={robot}")
    print(f"\nAvailable manifest assets ({', '.join(header)}):")
    by_role: dict[str, list[dict]] = {}
    for a in assets:
        role = str(a.get("role") or "prop")
        by_role.setdefault(role, []).append({**a, "role": ""})
    for role, group in by_role.items():
        print(f"  {role:<12}: {_fmt_assets(group)}")
    if preset:
        print(f"  scene       : native fixtures in preset {preset!r} "
              "(e.g. sink, stove, cabinet, microwave) may also be referenced")


def _interactive_start(prompt_arg: str, reader=input) -> str:
    """The --interactive starting task: ``prompt_arg`` if set, else asked via ``reader``.

    Returns "" on a blank answer or EOF."""
    start = (prompt_arg or "").strip()
    if start:
        return start
    try:
        return reader("\nWhat task should I build? (plain English)\n> ").strip()
    except EOFError:
        return ""


def _cached_work_surfaces(scene_xml: str, words=()) -> list:
    """Measured work surfaces for a scene, cached on disk by scene content and ``words``.

    Fixtures are static, so the scout boot runs once per scene revision.
    ``words`` (the session's asset vocabulary) feed the surface describer.
    Delete the workspace_cache directory to force a re-measure."""
    import hashlib

    from robocommons.bank.paths import framework_state_root

    blob = scene_xml.encode()
    with suppress(OSError):  # scene_xml may be a PATH (hash the file) or inline XML
        p = Path(scene_xml)
        if len(scene_xml) < 1024 and p.is_file():
            blob = p.read_bytes()
    key = hashlib.sha256(
        blob + "|".join(sorted(str(w) for w in words)).encode()
    ).hexdigest()[:16]
    # Bump the suffix when the row shape changes.
    cache = framework_state_root("workspace_cache") / f"{key}_v3.json"
    if cache.is_file():
        with suppress(Exception):  # corrupt cache → re-measure
            rows = json.loads(cache.read_text())
            print(f"[cli.author] work surfaces from cache ({len(rows)} rows;"
                  f" delete {cache.parent} to re-measure)", file=sys.stderr)
            return rows
    import robocommons.core.scene_assembly as sa
    print("[cli.author] measuring work surfaces (one scout boot)...",
          file=sys.stderr)
    env = sa.RawSceneEnv(scene_xml)
    # Map the domain's asset words onto scene bodies for the describer (fail-open).
    with suppress(Exception):
        _als = {}
        for w in (words or ()):
            b = sa._match_scene_body(env.mj_model, w)
            if b:
                _als[str(w)] = str(b)
        if _als:
            env.object_manager = sa.AliasObjectManager(env.mj_model, _als)
    rows = sa.enumerate_work_surfaces(
        env, progress=lambda n: print(f"  measuring {n}...", file=sys.stderr))
    rows = sa.describe_work_surfaces(env, rows)
    if rows:
        with suppress(Exception):  # best-effort write, never blocks the menu
            cache.parent.mkdir(parents=True, exist_ok=True)
            cache.write_text(json.dumps(rows, default=float))
    return rows


def _record_session_options(**updates) -> None:
    """Merge ``updates`` into ROBOCOMMONS_SESSION_DOMAIN_OPTIONS for child processes."""
    import os
    from robocommons.core.env import genv, set_runtime_env
    try:
        current = json.loads(genv("SESSION_DOMAIN_OPTIONS", "", environ=os.environ) or "{}")
    except ValueError:
        current = {}
    if "manifest" in updates:
        current = {}  # a new session domain starts clean
    set_runtime_env("SESSION_DOMAIN_OPTIONS", json.dumps({**current, **updates}))


def _choose_workspace(domain, reader=input) -> None:
    """Let the human pick a measured work surface of the preset scene.

    Stores the first 12 surfaces in ``domain.metadata['work_surfaces']`` and the
    pick in ``domain.metadata['workspace_binding']``. Enter or any failure
    leaves the binding automatic."""
    try:
        preset = (getattr(domain, "preset", None)
                  or dict(getattr(domain, "metadata", {}) or {}).get("preset"))
        if not preset:
            return
        import robocommons.core.scene_assembly as sa
        meta = dict(getattr(domain, "metadata", {}) or {})
        kwargs = sa.build_preset_env_kwargs(preset, robot=meta.get("robot"))
        if not kwargs:
            return
        _words = [str(getattr(a, "cls", "") or "")
                  for a in getattr(domain, "assets", ())]
        rows = _cached_work_surfaces(kwargs["scene_xml"],
                                     words=[w for w in _words if w])
        if not rows:
            return
        print("\nAvailable work surfaces (measured compatible):")
        for i, r in enumerate(rows, 1):
            lab = r.get("label")
            if lab:
                # Hashed body names are illegible, so lead with the label.
                print(f"  [{i}] {lab}   [{r['body']}]")
            else:  # row without a describer label
                (x0, x1), (y0, y1) = r["rect"]
                tag = (" (articulated)" if r.get("articulated") else "")
                kind = ("top" if r["kind"] == "top" else "interior floor")
                print(f"  [{i}] {r['body']} — {kind} @ z={r['plane_z']:.2f}, "
                      f"clear {x1 - x0:.2f}×{y1 - y0:.2f} m{tag}")
        # The top rows go to the HITL gate and interpreter so they can list and
        # resolve the same refs.
        domain.metadata["work_surfaces"] = [
            {k: r[k] for k in ("ref", "label", "body", "kind", "plane_z")
             if k in r}
            for r in rows[:12]]
        while True:
            pick = reader("Choose a workspace (Enter = automatic binding)\n"
                          "> ").strip()
            if not pick:
                return
            if pick.isascii() and pick.isdigit() and 1 <= int(pick) <= len(rows):
                break
            print(f"  Enter a number from 1 to {len(rows)}, or press Enter.")
        row = rows[int(pick) - 1]
        word = next((a.cls for a in getattr(domain, "assets", ())
                     if getattr(a, "role", "") in ("surface",
                                                   "support_surface")), None)
        domain.metadata["workspace_binding"] = {
            "word": word, "body": row["body"], "kind": row["kind"],
            "plane_z": round(float(row["plane_z"]), 3),
            **({"ref": row["ref"]} if row.get("ref") else {}),
            **({"label": row["label"]} if row.get("label") else {}),
        }
        # Tool calls reload the domain, and steers inherit approved picks.
        domain.metadata["approved_field_edits"] = {
            **(domain.metadata.get("approved_field_edits") or {}),
            "workspace_binding": domain.metadata["workspace_binding"]}
        _record_session_options(workspace_binding=domain.metadata["workspace_binding"])
        print(f"[cli.author] workspace = "
              f"{row.get('label') or row['body']} ({row['kind']})",
              file=sys.stderr)
    except (EOFError, KeyboardInterrupt):
        return
    except Exception as exc:
        print(f"[cli.author] workspace menu skipped: "
              f"{type(exc).__name__}: {exc}", file=sys.stderr)


def build_config(args) -> OrchestrationConfig:
    """Parsed CLI args → config; an omitted flag keeps the config default."""
    given = {k: getattr(args, k) for k in (
        "max_turns", "cpu_seconds", "wall_seconds", "semantic_gate", "mechanical_gate")
        if getattr(args, k) is not None}
    return OrchestrationConfig(
        provider=args.provider,
        auto_approve_plan=not args.no_auto_approve,
        lineage_root=str(args.lineage_root),
        steer_mode=args.steer_mode,
        **given,
    )


def main(argv=None) -> int:
    args = build_parser().parse_args(argv)

    # --check reports the onboarding gate; it never launches a session.
    try:
        domain = load_authoring_domain(
            args.domain, preset=args.preset, extra_assets=tuple(args.asset),
            onboard=not args.check)
    except ValueError as exc:
        if not args.check:
            raise
        print(json.dumps({"ok": False, "errors": [str(exc)]}, indent=2))
        return 1

    if args.check:
        from robocommons.cli.setup_check import check_setup
        report = check_setup(domain)
        print(json.dumps(report, indent=2))
        return 0 if report["ok"] else 1

    # --interactive: show manifest assets and work-surface menu, then ask for
    # the starting task when --prompt is omitted.
    interactive_start = None
    if args.interactive:
        _print_domain_assets(domain)
        _choose_workspace(domain)
        interactive_start = _interactive_start(args.prompt)
        if not interactive_start:
            print("[cli.author] no task given — nothing to build.",
                  file=sys.stderr)
            return 2

    pre_resolved = ()
    if args.pre_resolved_goals:
        try:
            raw = json.loads(args.pre_resolved_goals)
            pre_resolved = tuple(
                ConstraintDecl(kind=str(e["kind"]), params=dict(e.get("params", {})))
                for e in raw
            )
        except Exception as exc:
            print(f"[cli.author] failed to parse --pre-resolved-goals: {exc}",
                  file=sys.stderr)
            return 2

    config = build_config(args)
    # The interactive driver owns the gate loop and reuses the loaded domain.
    if args.interactive:
        if args.modify:
            print("[cli.author] note: in --interactive mode you steer by typing "
                  "'MODIFY <change>' at a gate — the --modify flag is ignored here.",
                  file=sys.stderr)
        from robocommons.cli.hitl_loop import run_interactive
        return asyncio.run(run_interactive(domain, config, interactive_start))

    orchestrator = SandboxedOrchestrator(config)
    if args.modify:
        # Without a parent pointer the orchestrator uses the most recent run bundle.
        if not (args.parent_run or args.parent_run_dir):
            print("[cli.author] MODIFY without a parent pointer — defaulting "
                  "to the most recent run bundle", file=sys.stderr)
        else:
            print(f"[cli.author] MODIFY parent="
                  f"{args.parent_run or args.parent_run_dir}", file=sys.stderr)
        result = asyncio.run(orchestrator.modify(
            domain, args.modify,
            parent_run_id=args.parent_run,
            parent_run_dir=args.parent_run_dir,
        ))
    else:
        if not args.prompt:
            print("[cli.author] need --prompt (base) or --modify (steering)",
                  file=sys.stderr)
            return 2
        result = asyncio.run(orchestrator.author(
            domain, args.prompt, pre_resolved_goals=pre_resolved,
        ))

    print(json.dumps({
        "ok": result.ok,
        "semantic_accepted": result.semantic_accepted,
        "semantic_gate_enabled": config.semantic_gate,
        "acceptance": config.acceptance(result),
        "stage_failed": result.stage_failed,
        "run_id": result.run_id,
        "run_dir": result.run_dir,
        "version_id": result.version_id,
        "error": result.error,
        # Required artifacts present/missing in the winning bundle.
        "artifact_completeness": (
            (result.stage_outcomes.get("artifact_curator") or {})
            .get("completeness")
        ),
        "stages": result.stage_outcomes,
    }, indent=2, default=str))
    if config.acceptance(result)["accepted"]:
        return 0
    # 75 = EX_TEMPFAIL: an infra limit, so queues retry rather than record a FAIL.
    return 75 if "INFRA_LIMIT" in str(result.error or "") else 1


if __name__ == "__main__":
    sys.exit(main())
