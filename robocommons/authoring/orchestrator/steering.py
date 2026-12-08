"""Iterative task steering, parent-bundle resolution, and replay provenance.

:class:`_SteeringMixin` implements :meth:`~_SteeringMixin.modify` on
``SandboxedOrchestrator`` so users can evolve an exported task across turns
while preserving lineage. Higher-level flow merges cumulative user intent via
``IntentLedger`` and forwards parent code and session state into best-of-N
authoring and semantic review; lower-level helpers (:meth:`~_SteeringMixin._load_parent_bundle`,
:func:`_manifest_domain`, :meth:`~_SteeringMixin._build_repro`) locate prior run
bundles on disk and record git/environment reproducibility metadata.
"""
from __future__ import annotations

from contextlib import suppress
from typing import Any, Dict, Optional

from robocommons.core.env import host_root
from robocommons.core.intake.manifest_input import DomainManifest

from robocommons.authoring.orchestrator.config import OrchestrationResult


def _manifest_domain(path) -> str:
    """The top-level ``domain:`` value of a run_manifest.yaml, or '' if absent."""
    with suppress(Exception):
        for line in path.read_text().splitlines():
            if line.startswith("domain:"):
                import yaml  # the writer quotes names YAML would misread, e.g. 'on'
                return str(yaml.safe_load(line).get("domain") or "")
    return ""


class _SteeringMixin:
    async def modify(
        self,
        domain: DomainManifest,
        modification: str,
        *,
        parent_run_id: str = "",
        parent_run_dir: str = "",
        field_edits: Optional[Dict[str, Any]] = None,
        session_dir: str = "",
    ) -> OrchestrationResult:
        """Author a new version of a prior bundle's task with ``modification`` applied.

        1. Loads the parent bundle (intent, ``code/task.py``, run id, session)
           by ``parent_run_dir``, else ``parent_run_id``, else the newest
           bundle (see :meth:`_load_parent_bundle`).
        2. Builds the request from the session's intent ledger: the user's
           earlier turns plus this modification (see ``config.steer_mode``).
        3. Authors with the parent's code in the prompt (``<parent_code>``),
           so the working structure is kept and only the modification
           changes. Best-of-N and repair work as in :meth:`author`.
        4. Validates and writes a new bundle whose
           ``run_manifest.additional["lineage"]`` records ``parent_run_id``
           and ``modification``.

        Each version is its own bundle; the lineage pointers rebuild the
        chain (base ← mod1 ← mod2 …). ``field_edits`` are applied to the plan
        as given. ``session_dir`` defaults to the parent's session folder.
        """
        from robocommons.core.session.event_loop import (
            CollectingEventSink, SessionStart, emit_event,
            reset_current_event_sink, set_current_event_sink,
        )

        parent = self._load_parent_bundle(
            parent_run_id=parent_run_id, parent_run_dir=parent_run_dir,
            domain_name=getattr(domain, "domain", ""),
        )
        # A steer runs in its parent's scene, but the domain was loaded from this
        # invocation's options: refuse a different preset or missing --asset additions.
        _pmeta = parent.get("metadata") or {}
        _pdomain = parent.get("domain") or ""
        # The framework as each domain file names it (short name, module:Class or env class).
        _dmeta = getattr(domain, "metadata", None) or {}
        _pfw = _pmeta.get("framework") or _pmeta.get("framework_env_class") or ""
        _dfw = _dmeta.get("framework") or _dmeta.get("framework_env_class") or ""
        if _pfw and _dfw and _pfw != _dfw:
            raise ValueError(f"The parent task was made for framework {_pfw!r}, not {_dfw!r}; "
                             f"pass the domain file it was made with.")
        if _pdomain and _pdomain != getattr(domain, "domain", _pdomain):
            raise ValueError(f"The parent task belongs to domain {_pdomain!r}; "
                             f"pass --domain {_pdomain} to modify it.")
        if _pmeta.get("preset") and _pmeta["preset"] != getattr(domain, "preset", None):
            from robocommons.core.framework import active_framework
            _how = (f"pass --preset {_pmeta['preset']}"
                    if callable(getattr(active_framework(), "preset_asset_types", None))
                    else f"use a domain file with 'preset: {_pmeta['preset']}'")
            raise ValueError(f"The parent task used preset {_pmeta['preset']!r}; {_how} to modify it.")
        _have = set((getattr(domain, "metadata", None) or {}).get("session_assets") or ())
        _missing = [a for a in _pmeta.get("session_assets") or () if a not in _have]
        if _missing:
            raise ValueError("The parent task added " + ", ".join(_missing)
                             + "; pass --asset for each to modify it.")
        # The intent ledger accumulates the user's own words across all turns,
        # without our REPLAN failure text; without it, fall back to concatenation.
        _steer_mode = getattr(self.config, "steer_mode", "auto") or "auto"
        _ledger = None
        try:
            from robocommons.authoring.intent_ledger import IntentLedger, IntentTurn, strip_replan_noise
            _ledger = IntentLedger.load(parent.get("session_dir", ""))
            # One session folder can hold several tasks, so start from the
            # parent's own recorded turns, else its intent (older bundles).
            _ledger.turns = [IntentTurn(i, str(t.get("role") or "modification"), str(t.get("nl")))
                             for i, t in enumerate(parent.get("turns") or [])
                             if isinstance(t, dict) and str(t.get("nl") or "").strip()]
            _ledger.seed_from_intent(
                parent.get("intent", ""), task_lineage=parent.get("run_id", ""),
            )
            if _steer_mode == "replace":
                # The new text is the whole task: restart the ledger from it.
                _new_base = (strip_replan_noise(modification)
                             or modification.strip())
                _ledger.turns = [IntentTurn(turn=0, role="base", nl=_new_base)]
            elif modification.strip():
                # In 'auto' mode a replace-phrased steer still names the
                # task from the cumulative text; upgrade by having the interpreter
                # return its ADD/REPLACE decision as a field (needs an A/B check).
                # Field-only edits (empty modification) add no ledger turn.
                _ledger.add_modification(modification)
        except Exception:
            _ledger = None
        # Save this turn only once its plan is approved: a rejected or edited
        # plan raises PlanGateStop out of the gate, so it never reaches the
        # ledger. The bundle writer reads the ledger, so save before export.
        _gate = getattr(self, "_plan_gate", None)
        if _ledger is not None and callable(_gate):
            def _gate_then_save(plan, _gate=_gate, _ledger=_ledger):
                out = _gate(plan)
                with suppress(Exception):
                    _ledger.save()
                return out
            self._plan_gate = _gate_then_save
        elif _ledger is not None:
            with suppress(Exception):
                _ledger.save()
        _cumulative = _ledger.render() if _ledger is not None else ""
        if _steer_mode == "replace":
            merged_nl = _cumulative or modification.strip()
        else:
            merged_nl = _cumulative or (
                f"{parent['intent']}\n\n"
                f"MODIFICATION: {modification}"
            )

        sink = CollectingEventSink()
        token = set_current_event_sink(sink)
        try:
            await emit_event(SessionStart(
                provider=self.config.provider, domain=domain.domain,
            ))
            # Same best-of-N and recovery as a fresh author; every candidate gets
            # the parent's code and the modification.
            import time
            generation_started = time.monotonic()
            result = await self._best_of_n_author(
                domain, merged_nl, (), sink,
                steering={
                    "modification": modification,
                    "parent_code": parent["code"],
                    "parent_run_id": parent["run_id"],
                    # The caller's session wins; else the parent bundle's.
                    "session_dir": session_dir or parent.get("session_dir", ""),
                    "parent_session": parent.get("provider_session", ""),
                    # A mode other than "auto" also goes into the interpreter's metadata.
                    "steer_mode": _steer_mode,
                    # Applied to the plan as given, not re-derived by the model.
                    # An auto/add steer keeps the parent's approved workspace pick;
                    # step indices are not carried, since the child's steps can differ.
                    "field_edits": {**({"workspace_binding": _pmeta["approved_field_edits"]["workspace_binding"]}
                                       if _steer_mode != "replace" and "workspace_binding"
                                       in (_pmeta.get("approved_field_edits") or {}) else {}),
                                    **(field_edits or {})},
                },
            )
            result.stage_outcomes["generation_elapsed_s"] = round(
                time.monotonic() - generation_started, 3)
            return await self._semantic_feedback(result, domain, merged_nl, (), sink)
        finally:
            reset_current_event_sink(token)
            if callable(_gate):
                self._plan_gate = _gate

    def _load_parent_bundle(
        self, *, parent_run_id: str = "", parent_run_dir: str = "",
        domain_name: str = "",
    ) -> Dict[str, str]:
        """Read a prior bundle's code, intent, run id and session links.

        Without a run dir or id, uses the newest bundle (same domain if any).
        Raises FileNotFoundError when the parent's code is missing and
        ValueError when there are no bundles; never falls back to a fresh author."""
        from pathlib import Path
        from robocommons.core.session.artifact_bundle import (
            _root, _sessions_root, find_run_dir, session_dir_for_run_dir,
        )

        if parent_run_dir:
            run_dir = Path(parent_run_dir).expanduser().resolve()
        elif parent_run_id:
            # Finds both <runs root>/<run_id> and <sessions root>/*/<task_name>.
            run_dir = find_run_dir(parent_run_id) or (
                _root() / parent_run_id
            )
        else:
            # No parent given: steer the newest bundle in either layout.
            manifests: list = []
            for root, pattern in (
                (_root(), "*/run_manifest.yaml"),
                (_sessions_root(), "*/*/run_manifest.yaml"),
            ):
                with suppress(OSError):
                    if root.is_dir():
                        # Only bundles whose export finished can be steered.
                        from robocommons.bank.search import export_complete
                        manifests.extend(m for m in root.glob(pattern)
                                         if export_complete(m.parent))
            # The newest finished task in this domain; a steer never crosses domains.
            if domain_name:
                manifests = [m for m in manifests
                             if _manifest_domain(m) == domain_name]
                if not manifests:
                    raise ValueError(f"No finished task in domain {domain_name!r} to modify; "
                                     f"pass --parent-run or --parent-run-dir.")
            if not manifests:
                raise ValueError(
                    "modify() requires parent_run_id or parent_run_dir "
                    "(no prior run bundles found to default to)"
                )
            run_dir = max(
                manifests, key=lambda m: m.stat().st_mtime,
            ).parent
        code_path = run_dir / "code" / "task.py"
        manifest_path = run_dir / "run_manifest.yaml"
        if not code_path.is_file():
            raise FileNotFoundError(
                f"parent bundle code not found: {code_path}"
            )
        intent = ""
        provider_session = ""
        run_id = run_dir.name
        if manifest_path.is_file():
            with suppress(Exception):
                import yaml
                rm = yaml.safe_load(manifest_path.read_text()) or {}
                intent = str(rm.get("intent", ""))
                run_id = str(rm.get("run_id", run_id))
                provider_session = str(
                    (rm.get("additional") or {}).get("provider_session", ""))
        import json
        turns: list = []
        with suppress(Exception):
            turns = json.loads((run_dir / "plan" / "history.json").read_text())["turns"]
        metadata: dict = {}
        domain_name = ""
        with suppress(Exception):
            _schema = json.loads((run_dir / "code" / "task.schema.json").read_text())
            domain_name = str(_schema.get("domain") or "")
            metadata = _schema["metadata"]
        if not provider_session:
            # Warn: without the parent's provider session the steer starts cold.
            import sys as _sys
            print(f"[steer] resume=cold run_id={run_id} — parent bundle has no "
                  f"provider_session; this steer starts FRESH agentic context "
                  f"(older bundle, or the author round returned no session_id)",
                  file=_sys.stderr)
        return {
            "code": code_path.read_text(encoding="utf-8"),
            "intent": intent,
            # The parent's user turns (plan/history.json); [] for older bundles.
            "turns": turns if isinstance(turns, list) else [],
            # The parent's domain and scene options (preset, --asset additions).
            "domain": domain_name,
            "metadata": metadata if isinstance(metadata, dict) else {},
            "run_id": run_id,
            "run_dir": str(run_dir),
            # The steer joins the parent's session folder ('' starts a new one).
            "session_dir": session_dir_for_run_dir(run_dir),
            # Resumed by the steer's first author call ('' = cold start).
            "provider_session": provider_session,
        }

    def _build_repro(
        self, domain: DomainManifest, natural_language: str,
    ) -> Dict[str, Any]:
        """Provenance for replaying the run: CLI command, repo SHAs and dirty
        state, and selected settings.

        Git fields are empty when git fails."""
        import hashlib
        import os
        import subprocess

        def _git_state(cwd: str) -> tuple[str, bool, str]:
            if not cwd:
                return "", False, ""
            try:
                sha = subprocess.run(
                    ["git", "rev-parse", "HEAD"],
                    cwd=cwd, capture_output=True, text=True, timeout=5,
                ).stdout.strip()
                status = subprocess.run(
                    ["git", "status", "--porcelain", "--untracked-files=all"],
                    cwd=cwd, capture_output=True, timeout=5,
                ).stdout
                diff = subprocess.run(
                    ["git", "diff", "--binary", "HEAD"], cwd=cwd,
                    capture_output=True, timeout=5,
                ).stdout
                return sha, bool(status.strip()), (
                    hashlib.sha256(diff).hexdigest() if diff else "")
            except Exception:
                return "", False, ""

        from pathlib import Path as _P
        # parents[3] is the RoboCommons repo root.
        robocommons_root = str(_P(__file__).resolve().parents[3])
        # Record a RoboEval checkout only; host_root falls back to any Git repo.
        _host = host_root()
        roboeval_root = (str(_host) if _host is not None
                         and (_host / "roboeval" / "__init__.py").is_file() else "")
        robocommons_sha, robocommons_dirty, robocommons_diff = _git_state(robocommons_root)
        roboeval_sha, roboeval_dirty, roboeval_diff = _git_state(roboeval_root)
        manifest_source = str(
            domain.metadata.get("manifest_source", ""),
        )
        # Shell-quoted, with this session's scene preset and --asset additions.
        _argv = ["python", "-m", "robocommons.cli.author",
                 "--domain", manifest_source or "<manifest.yaml>"]
        if domain.metadata.get("preset_override"):
            _argv += ["--preset", str(domain.metadata["preset_override"])]
        for _asset in domain.metadata.get("session_assets") or ():
            _argv += ["--asset", str(_asset)]
        _argv += ["--prompt", natural_language, "--provider",
                  str(self.config.provider), "--interpreter", "session"]
        import shlex
        cli = shlex.join(_argv)
        repro: Dict[str, Any] = {
            "cli": cli,
            "manifest_source": manifest_source,
            "provider": self.config.provider,
            "interpreter": "session",
            "robocommons_sha": robocommons_sha,
            "robocommons_dirty": robocommons_dirty,
            "robocommons_tracked_diff_sha256": robocommons_diff,
            "roboeval_sha": roboeval_sha,
            "roboeval_dirty": roboeval_dirty,
            "roboeval_tracked_diff_sha256": roboeval_diff,
            "source_replayable": bool(
                robocommons_sha and not robocommons_dirty
                and (not roboeval_root or (roboeval_sha and not roboeval_dirty))
            ),
            # genv reads several prefixes, so snapshot each of them.
            "env": {
                k: os.environ[k]
                for base in (
                    "SETTLE_PAST_N", "SETTLE_STRICT",
                    "AGENT_WALL_TIMEOUT_S",
                    "VISUAL_REVIEW", "SEATBELT",
                )
                for k in ("ROBOCOMMONS_" + base, "ROBOEVAL_" + base)
                if k in os.environ
            },
        }
        with suppress(Exception):
            # Each framework descriptor may add its own settle knobs.
            from robocommons.core.framework import active_framework
            _prov = getattr(active_framework(), "repro_provenance", None)
            if callable(_prov):
                repro.update(_prov() or {})
        return repro
