"""Curate validated task candidates, native framework companions, and version lineage.

High-level overview
-------------------
:class:`BundleWriter` (registered as the ``artifact_curator`` pipeline stage)
commits one authored and validated task candidate into a self-contained bundle
directory under ``<sessions_root>/<session_dir>/<TaskName>/``.

Bundle layout
-------------
- ``run_manifest.yaml`` — top-level :class:`RunManifest` recording ``run_id``,
  ``version_id``, ``verdict``, replay provenance, steering lineage, layout seed,
  frozen-body diagnostics, and generator-free runtime import check results.
- ``plan/`` — ``02_task_plan.yaml`` (serialized :class:`TaskPlan`) plus
  ``history.json`` when multi-turn user steering history is present.
- ``code/`` — ``task.py`` (exported task class, scanned to ensure zero generator
  imports) and ``task.schema.json`` (the exact schema validated with ``task.py``).
- ``snapshots/`` — ``initial.{png,json}`` and ``goal.{png,json}`` renders and
  physical probe payloads (deduplicating inline ``scene_xml`` against
  ``code/scene.xml`` when identical).
- ``validation/`` — ``timeline.json`` containing P1–P6 validation results.
- ``review/`` — ``alignment.json`` and semantic review packet artifacts.
- ``events/`` — ``stream.jsonl`` (one ``AuthoringEvent`` JSON object per line).
- ``commit/`` — ``version_id.txt`` and ``commit_manifest.json`` summarizing
  :meth:`BundleLayout.completeness`.

Native companion emission, lineage & idiom harvesting
-----------------------------------------------------
- **Native companions**: when the active :class:`FrameworkDescriptor` implements
  ``emit_episode_spec``, ``BundleWriter`` writes ``code/episode_spec.json``,
  ``code/benchmark.json`` (deduplicated multi-seed initial states),
  ``code/frozen_observation.json``, and self-contained ``code/scene.xml``
  (with bundled mesh/texture assets, ``initial``/``goal`` MuJoCo viewer
  keyframes, and optional ``code/scene_metadata.json``).
- **Lineage indexing**: appends member verdicts to the session's
  ``session_manifest.yaml``, updates the cross-run lineage index via
  :func:`append_lineage_index`, and writes human-readable :class:`TaskVersion`
  records under ``<lineage_root>/versions/``.
- **Idiom & predicate harvesting**: accepted bundles populate the searchable
  evaluation repository (:mod:`robocommons.bank.search`), while verified asset
  API snippets and novel goal predicates are harvested across runs by
  :mod:`robocommons.bank.harvest` and :mod:`robocommons.bank.predicate_patterns`.
"""
from __future__ import annotations

from contextlib import suppress
import hashlib
import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, Optional

from pydantic import BaseModel, Field as PydField

from robocommons.core.session.artifact_bundle import (
    RunManifest, append_lineage_index,
    for_run_id, make_run_id, write_run_manifest,
)
from robocommons.core.compiler.task_plan import TaskPlan
from robocommons.authoring.stages.base import register_stage


class TaskVersion(BaseModel):
    """One committed task version, saved to ``{lineage_root}/versions/{version_id}.json``.

    Written by :class:`BundleWriter` for people to read; no code loads these
    files.
    """

    version_id: str
    parent_version_id: Optional[str] = None
    domain: str
    assets_used: list[str]
    structure_type: str
    partition_property: Optional[str] = None
    alignment_score: float
    validation_success: bool
    modification_history: list[dict] = PydField(default_factory=list)
    created_at: str
    registry_signature_hash: Optional[str] = None
    task_schema: dict
    code: str
    goal_state_code: str = ""
    success_method_review: dict = PydField(default_factory=dict)
    validation_timeline: dict = PydField(default_factory=dict)

    def model_post_init(self, __context: Any) -> None:
        """Sort ``assets_used`` so equality on the lineage tuple is order-free."""
        if list(self.assets_used) != sorted(self.assets_used):
            object.__setattr__(self, "assets_used", sorted(self.assets_used))

    def save(self, lineage_dir: Path) -> Path:
        """Persist to ``{lineage_dir}/versions/{version_id}.json``; return the path."""
        versions_dir = Path(lineage_dir) / "versions"
        versions_dir.mkdir(parents=True, exist_ok=True)
        path = versions_dir / f"{self.version_id}.json"
        path.write_text(self.model_dump_json(indent=2))
        return path


def _parent_version_id(lineage_root: Path, parent_run_id: str) -> Optional[str]:
    """The parent's version id when the lineage index records it, else None.

    Read from the parent's run manifest, so index entries written before the
    index stored real run ids still match."""
    if not parent_run_id:
        return None
    with suppress(Exception):
        entries = json.loads((lineage_root / "index.json").read_text(encoding="utf-8"))
        for version, entry in entries.items():
            if isinstance(entry, dict) and entry.get("run_id") == parent_run_id:
                return version
        from robocommons.core.session.artifact_bundle import find_run_dir
        import yaml
        run_dir = find_run_dir(parent_run_id)
        version = (yaml.safe_load((run_dir / "run_manifest.yaml").read_text()) or {}).get("version_id")
        if version in entries:
            return str(version)
    return None


@dataclass(frozen=True)
class BundleInputs:
    plan: TaskPlan
    code: str
    validation: Dict[str, Any]
    """JSON-safe dict — typically ``ValidatorOutput.timeline`` plus
    summary fields (ok, verdict, alignment_score, render_ok)."""
    provider: str = ""
    task_schema: Dict[str, Any] = field(default_factory=dict)
    """Exact schema judged with ``code``; empty falls back to ``plan``."""
    natural_language: str = ""
    lineage_root: Optional[str] = None
    # These fields populate review/, events/, snapshots/. See
    # `robocommons/core/session/artifact_bundle.py` for canonical layout.
    review_data: Dict[str, Any] = field(default_factory=dict)
    """Reviewer verdict + score + reason + pillar scores. Routes to
    review/alignment.json. Empty dict → an empty placeholder file is
    written so consumers can deterministically expect the path."""
    event_log: list = field(default_factory=list)
    """List of typed AuthoringEvent payloads. Routes to
    events/stream.jsonl, one event per line. Empty list → an empty
    JSONL file is written."""
    repro: dict = field(default_factory=dict)
    """Replay provenance written into
    run_manifest.additional['repro']: exact CLI, manifest source, git
    SHAs, dirty-state evidence, settle policy, model/env knobs. Exact source
    replayability is stated by ``source_replayable``."""
    snapshot_renders: Dict[str, bytes] = field(default_factory=dict)
    """Map ``{"initial": <png_bytes>, "goal": <png_bytes>}``. Empty dict
    → no PNGs written (snapshots/ stays empty)."""
    snapshot_probes: Dict[str, Any] = field(default_factory=dict)
    """Map ``{"initial": <probe_payload_json>, "goal": <probe_payload_json>}``.
    Written to snapshots/<phase>.json beside the optional PNG. Their
    ``episode_export`` also feeds the native episode spec."""
    parent_run_id: str = ""
    """Lineage: the run_id this version was modified
    from. Empty for base versions. Written to run_manifest.additional
    ['lineage']."""
    modification: str = ""
    """The steering request that produced this version. Written to
    run_manifest.additional['lineage']['modification']."""
    provider_session_id: str = ""
    """The winning candidate's provider session, saved so a later steering
    turn can resume that authoring context. Empty when the provider returned
    none."""
    session_dir: str = ""
    """Session folder name. The bundle goes to
    ``<sessions root>/<session_dir>/<task_name>/`` (one folder per steering
    session, one task-named subfolder per version) and a member entry is
    appended to the session's ``session_manifest.yaml``. Empty: a new session
    folder named from the task."""


def _frozen_bodies(pose_sets: list, welded=(), declared=()) -> list:
    """Declared movable bodies that hold one pose across seeds while others vary.

    Catches the partial freeze the whole-row collapse check cannot see. Judges
    the same set as the validator's ``_check_phase6_randomization``: declared
    movables minus welded fixtures (an undeclared non-welded body is the
    support surface, identical by design).

    Each ``pose_sets`` row is one seed's ``{raw_body_name: [x,y,z,qw,qx,qy,qz]}``
    from the probe export; ``welded``/``declared`` use the same raw names. A
    body is frozen when its position spread is at most 1e-3 of the widest
    spread. Returns [] when nothing or everything is frozen, or there is too
    little to compare.

    Position only, so a yaw-only draw reads as frozen; add a
    quaternion check when a yaw-only task ships.
    With no declared set this falls back to non-welded bodies and
    can flag the support surface; make declared_movable_bodies mandatory in
    the episode export to drop the fallback.
    """
    rows = [r for r in pose_sets if isinstance(r, dict) and r]
    if len(rows) < 2:
        return []
    names = set(rows[0]) - set(welded)
    if declared:
        names &= set(declared)
    for r in rows[1:]:
        names &= set(r)
    if len(names) < 2:
        return []
    spread = {}
    for n in names:
        try:
            pts = [[float(v) for v in r[n][:3]] for r in rows]
        except (TypeError, ValueError, IndexError):
            return []
        spread[n] = max(
            sum((a - b) ** 2 for a, b in zip(p, q)) ** 0.5
            for p in pts for q in pts)
    # widest == 0 is a full collapse, which the whole-row check reports.
    widest = max(spread.values())
    if widest <= 0.0:
        return []
    return sorted(n for n, s in spread.items() if s <= 1e-3 * widest)


def _scene_xml_ref_payload(
    probe_json: Any, canonical_xml: Optional[str],
    written_xml: Optional[str] = None,
) -> tuple:
    """Replace a snapshot's inline scene XML with a reference to ``code/scene.xml``.

    Returns ``(payload, verdict)`` with verdict "deduped", "divergent" or "".
    Only XML identical to the canonical copy is replaced; divergent XML stays
    inline. ``probe_json`` is not mutated.
    """
    if not canonical_xml or not isinstance(probe_json, dict):
        return probe_json, ""
    exp = probe_json.get("episode_export")
    if not isinstance(exp, dict) or "scene_xml" not in exp:
        return probe_json, ""
    xml = str(exp["scene_xml"])
    if xml != canonical_xml:
        return probe_json, "divergent"
    # Hash the file as written, which may include spliced viewer keyframes.
    raw = (written_xml if written_xml is not None else xml).encode("utf-8")
    out = dict(probe_json)
    out["episode_export"] = {
        **exp,
        "scene_xml": {
            "scene_xml_ref": "code/scene.xml",
            "sha256": hashlib.sha256(raw).hexdigest(),
            "bytes": len(raw),
        },
    }
    return out, "deduped"


def _merge_additional(inputs: "BundleInputs") -> Dict[str, Any]:
    """Build run_manifest.additional from repro, lineage and provider session."""
    add: Dict[str, Any] = {}
    if inputs.repro:
        add["repro"] = inputs.repro
    if inputs.parent_run_id or inputs.modification:
        add["lineage"] = {
            "parent_run_id": inputs.parent_run_id,
            "modification": inputs.modification,
        }
    if inputs.provider_session_id:
        add["provider_session"] = inputs.provider_session_id
    return add


@dataclass(frozen=True)
class BundleOutput:
    ok: bool
    run_id: str = ""
    run_dir: str = ""
    version_id: str = ""
    error: Optional[str] = None
    bundle_paths: Dict[str, str] = field(default_factory=dict)
    artifact_completeness: Dict[str, Any] = field(default_factory=dict)
    """The ``BundleLayout.completeness`` record: present/missing required
    artifacts + counts. Also persisted in commit/commit_manifest.json."""


@dataclass
class BundleWriter:
    """Write the exact candidate, evidence and native resources into one task bundle."""

    provider_name: str = "subagent.artifact_curator.adapter"
    inputs_type: type = BundleInputs
    outputs_type: type = BundleOutput
    tools_scoped: tuple = ()
    deterministic: bool = True

    @staticmethod
    def _resolve_session_dir(inputs: BundleInputs) -> str:
        """``inputs.session_dir``, or a new session name when the caller gave none.

        Every bundle lands under ``results/sessions/``.
        """
        if inputs.session_dir:
            return inputs.session_dir
        from robocommons.core.session.artifact_bundle import make_session_dir_name
        return make_session_dir_name(inputs.plan.task_name)

    async def run(self, inputs: BundleInputs) -> BundleOutput:
        run_id = make_run_id(
            task_name=inputs.plan.task_name,
            provider=inputs.provider,
        )
        # The folder is named by task (steering renames the class); run_id
        # stays the identifier in the manifest and lineage.
        from robocommons.core.session.artifact_bundle import _sessions_root
        session_dir = self._resolve_session_dir(inputs)
        session_root = _sessions_root() / session_dir
        folder = inputs.plan.task_name or run_id
        if (session_root / folder).exists():
            folder = f"{folder}_{run_id.split('_')[-1]}"
        layout = for_run_id(folder, root=session_root)
        layout.ensure_dirs()

        try:
            import yaml
            layout.plan_task_plan.write_text(
                yaml.safe_dump(inputs.plan.to_dict(), sort_keys=False),
                encoding="utf-8",
            )
        except ImportError:
            layout.plan_task_plan.write_text(
                json.dumps(inputs.plan.to_dict(), indent=2, default=str),
                encoding="utf-8",
            )

        from robocommons.core.task_runtime import write_task_source
        write_task_source(layout.code_task, inputs.code or "")
        # Export the schema that was validated; compiler diagnostics must not
        # drop an intended predicate after validation.
        _schema = dict(inputs.task_schema or inputs.plan.to_dict())
        # A steered version's user turns from the session's intent ledger, else
        # parsed from the request; written to schema["turns"] and plan/history.json.
        # A fresh task skips the ledger, which may hold another task of the session.
        _turns = []
        try:
            from robocommons.authoring.intent_ledger import IntentLedger, parse_intent_chain
            if inputs.session_dir and inputs.parent_run_id:
                _turns = [{"turn": t.turn, "role": t.role, "nl": t.nl}
                          for t in IntentLedger.load(inputs.session_dir).turns]
            if not _turns and (inputs.natural_language or "").strip():
                _turns = [{"turn": t.turn, "role": t.role, "nl": t.nl}
                          for t in parse_intent_chain(inputs.natural_language)]
        except Exception:
            _turns = []
        if _turns:
            _schema["turns"] = _turns
            with suppress(OSError):
                (layout.plan_task_plan.parent / "history.json").write_text(
                    json.dumps({"turns": _turns}, indent=2),
                    encoding="utf-8",
                )
        layout.code_schema.write_text(
            json.dumps(_schema, indent=2, default=str),
            encoding="utf-8",
        )

        # When the active framework has emit_episode_spec, write its native
        # episode spec so the framework's own eval runner can load the bundle.
        wrote_episode_spec = False
        episode_export_error = None
        _ees = None
        canonical_scene_xml: Optional[str] = None
        written_scene_xml: Optional[str] = None
        _frozen_props: list = []
        try:
            from robocommons.core.framework import active_framework
            _ees = getattr(active_framework(), "emit_episode_spec", None)
            if callable(_ees):
                import inspect
                _params = inspect.signature(_ees).parameters
                _exports_joints = "scene_joint_qpos" in _params or any(
                    p.kind == inspect.Parameter.VAR_KEYWORD for p in _params.values())
                # object_poses must come from the initial probe: goal poses
                # would start the eval already solved. Other keys fall back to
                # the goal export.
                _exp_goal = (((inputs.snapshot_probes or {}).get("goal") or {})
                             .get("episode_export") or {})
                _exp_init = (((inputs.snapshot_probes or {}).get("initial") or {})
                             .get("episode_export") or {})
                _initial_error = (((inputs.snapshot_probes or {}).get("initial") or {})
                                  .get("episode_export_error"))
                if _initial_error:
                    raise ValueError(f"initial episode export failed: {_initial_error}")
                if _exp_goal and not _exp_init:
                    raise RuntimeError(
                        "initial-state episode_export missing (goal export "
                        "present) — refusing to ship goal poses as the "
                        "task-start state"
                    )
                _exp = {**_exp_goal, **_exp_init}
                if _exp.get("robot_export_error"):
                    raise ValueError(_exp["robot_export_error"])
                _task_name = getattr(inputs.plan, "task_name", "") or ""
                if not _task_name:
                    raise RuntimeError(
                        "plan.task_name empty — a 'task.' spec import can "
                        "only fail at eval time"
                    )
                _ees_kwargs = dict(
                    # The bundle module is code/task.py.
                    task_cls=f"task.{_task_name}",
                    # language_instruction reflects steering edits; intent/NL are fallbacks.
                    task_description=str(
                        getattr(inputs.plan, "language_instruction", "")
                        or getattr(inputs.plan, "intent", "")
                        or inputs.natural_language or ""
                    ),
                    robot_base_pose=_exp.get("robot_base_pose"),
                    object_poses=_exp.get("object_poses"),
                    **({"scene_joint_qpos": _exp_init["scene_joint_qpos"]}
                       if _exports_joints and "scene_joint_qpos" in _exp_init else {}),
                    **({"resolved_aliases": _exp["resolved_aliases"]}
                       if "resolved_aliases" in _exp else {}),
                    scene_xml_path=(
                        "scene.xml" if _exp.get("scene_xml") else ""
                    ),
                    # Measured mount height; omitted when absent so descriptors
                    # without the kwarg still work.
                    **({"robot_base_size": _exp.get("robot_base_size")}
                       if "robot_base_size" in _exp and (
                           _exp["robot_base_size"] is not None
                           or _exp.get("robot_base_size_measured") is True) else {}),
                    # Native bodies pruned from the scene, so eval reproduces the prune.
                    **({"removed_objects": _exp.get("removed_objects")}
                       if _exp.get("removed_objects") else {}),
                    # The layout seed actually used, so the layout replays.
                    **({"seed": _exp.get("layout_seed")}
                       if _exp.get("layout_seed") is not None else {}),
                )
                def _emit_spec(_kw):
                    try:
                        return _ees(**_kw)
                    except ModuleNotFoundError:
                        # This env lacks the framework's deps: emit in the
                        # framework's runtime instead (kwargs are plain JSON).
                        from robocommons.core.sandbox import run_in_framework_runtime
                        return run_in_framework_runtime(
                            "import json, sys\n"
                            "from robocommons.core.framework import active_framework\n"
                            "_kw = json.load(sys.stdin)\n"
                            "_fw = active_framework()\n"
                            "print(json.dumps(_fw.emit_episode_spec(**_kw)))\n",
                            _kw,
                            timeout_s=120,
                        )

                _spec = _emit_spec(_ees_kwargs)
                if _spec:
                    if _exp.get("scene_xml"):
                        # Kept unmodified: the snapshot dedup below compares against it.
                        canonical_scene_xml = str(_exp["scene_xml"])
                        # The written scene.xml gets "initial" and "goal" keyframes
                        # so `python -m mujoco.viewer` shows the probed poses; both
                        # qpos must have the same length (same model).
                        _viewer_xml = canonical_scene_xml
                        # A copied task must not depend on its session's asset pool.
                        from robocommons.core.session.scene_assets import bundle_scene_assets
                        _viewer_xml = bundle_scene_assets(
                            _viewer_xml, layout.code_dir,
                            source_dir=_exp.get("scene_asset_dir") or layout.code_dir)
                        _q_init = _exp_init.get("qpos")
                        _q_goal = _exp_goal.get("qpos")
                        if (_q_init and _q_goal
                                and len(_q_init) == len(_q_goal)
                                and "<keyframe" not in _viewer_xml
                                and "</mujoco>" in _viewer_xml):
                            _kf = (
                                "  <keyframe>\n"
                                + "".join(
                                    '    <key name="%s" qpos="%s"/>\n'
                                    % (_nm, " ".join(
                                        repr(float(_v)) for _v in _qv))
                                    for _nm, _qv in (
                                        ("initial", _q_init),
                                        ("goal", _q_goal)))
                                + "  </keyframe>\n")
                            _viewer_xml = _viewer_xml.replace(
                                "</mujoco>", _kf + "</mujoco>", 1)
                        (layout.code_dir / "scene.xml").write_text(
                            _viewer_xml, encoding="utf-8",
                        )
                        # Native loaders look for scene_metadata.json beside scene.xml.
                        if _exp.get("scene_metadata") is not None:
                            (layout.code_dir / "scene_metadata.json").write_text(
                                json.dumps(_exp["scene_metadata"], indent=2),
                                encoding="utf-8")
                        written_scene_xml = _viewer_xml
                    (layout.code_dir / "episode_spec.json").write_text(
                        json.dumps(_spec, indent=2, default=str),
                        encoding="utf-8",
                    )
                    wrote_episode_spec = True
                    # code/benchmark.json is a flat list of EpisodeSpec dicts.
                    # Row 0 is the episode_spec.json row; rows 1..N use each
                    # seed's settled poses, since eval replays literal poses.
                    # A failure here leaves a 1-row benchmark and must not skip
                    # the frozen-observation write below.
                    _specs = [_spec]
                    try:
                        for _s, _poses in sorted(
                                (_exp_init.get("object_poses_by_seed") or {}
                                 ).items(), key=lambda _kv: int(_kv[0])):
                            if not _poses:
                                continue  # that seed's boot failed
                            _row = _emit_spec({**_ees_kwargs,
                                               "object_poses": _poses,
                                               "seed": int(_s),
                                               **({"scene_joint_qpos": _exp_init[
                                                   "scene_joint_qpos_by_seed"][str(_s)]}
                                                  if "scene_joint_qpos" in _ees_kwargs else {})})
                            if _row:
                                _specs.append(_row)
                    except Exception as _bm_exc:
                        import sys as _sys_bm
                        print(f"[curator] benchmark rows 1..N skipped "
                              f"({type(_bm_exc).__name__}: {_bm_exc})",
                              file=_sys_bm.stderr, flush=True)
                    # Rows that differ only in ``seed`` are one episode, since
                    # eval replays literal poses (e.g. a task with a hard-coded
                    # RNG seed). Collapse them rather than raise, so the row
                    # count is honest. Compare whole rows minus ``seed`` so the
                    # check does not depend on the framework's spec schema.
                    if len(_specs) > 1:
                        _seen_p, _distinct = set(), []
                        for _row in _specs:
                            _pk = json.dumps(
                                {_k: _v for _k, _v in _row.items()
                                 if _k != "seed"},
                                sort_keys=True, default=str)
                            if _pk in _seen_p:
                                continue
                            _seen_p.add(_pk)
                            _distinct.append(_row)
                        if len(_distinct) != len(_specs):
                            import sys as _sys_bm2
                            print(f"[curator] benchmark.json: {len(_specs)} "
                                  f"seeded boots collapsed to {len(_distinct)} "
                                  f"DISTINCT exported initial state(s). This "
                                  f"comparison covers the full emitted spec, "
                                  f"not unexported runtime state.",
                                  file=_sys_bm2.stderr, flush=True)
                        _specs = _distinct
                    # Rows that all differ can still hold one body fixed. Recorded
                    # in run_manifest.additional rather than raised.
                    _frozen_props = _frozen_bodies(
                        [_exp_init.get("object_poses") or {}]
                        + [_p for _, _p in sorted(
                            (_exp_init.get("object_poses_by_seed")
                             or {}).items(), key=lambda _kv: int(_kv[0]))],
                        welded=_exp_init.get("welded_bodies") or (),
                        declared=_exp_init.get(
                            "declared_movable_bodies") or ())
                    if _frozen_props:
                        import sys as _sys_bm3
                        print(f"[curator] benchmark.json: prop(s) "
                              f"{_frozen_props} hold the SAME pose across "
                              f"every seeded boot while their siblings "
                              f"re-drew — this task is only partly "
                              f"per-episode random",
                              file=_sys_bm3.stderr, flush=True)
                    (layout.code_dir / "benchmark.json").write_text(
                        json.dumps(_specs, indent=2, default=str),
                        encoding="utf-8",
                    )
                    # The emitted reset places objects before super().reset()
                    # freezes the layout, so these measured start poses are
                    # what the framework freezes.
                    (layout.code_dir / "frozen_observation.json").write_text(
                        json.dumps({
                            "object_poses": _exp_init.get("object_poses")
                            or {},
                            "init_qpos": (_spec.get("robot") or {})
                            .get("init_qpos"),
                            "robot_base_pose": _exp.get("robot_base_pose"),
                            "layout_seed": _exp.get("layout_seed"),
                            # Present only when the probe ran the framework's own reset.
                            **({"frozen_config":
                                _exp.get("frozen_config")}
                               if _exp.get("frozen_config") else {}),
                        }, indent=2, default=str),
                        encoding="utf-8",
                    )
        except Exception as _ees_exc:
            episode_export_error = f"{type(_ees_exc).__name__}: {_ees_exc}"
            import sys as _sys_ees
            print(
                f"[curator] episode_spec emission skipped "
                f"({type(_ees_exc).__name__}: {_ees_exc})",
                file=_sys_ees.stderr, flush=True,
            )

        layout.validation_timeline.write_text(
            json.dumps(inputs.validation, indent=2, default=str),
            encoding="utf-8",
        )

        # Always written, even empty, so consumers can rely on the path.
        layout.review_alignment.write_text(
            json.dumps(inputs.review_data, indent=2, default=str),
            encoding="utf-8",
        )

        # events/stream.jsonl (one event per line).
        with layout.events_stream.open("w", encoding="utf-8") as ev_fh:
            for ev in (inputs.event_log or []):
                try:
                    ev_fh.write(json.dumps(ev, default=str) + "\n")
                except (TypeError, ValueError):
                    # Best-effort: never fail the curator on a bad event.
                    ev_fh.write(json.dumps({"_unserializable": repr(ev)}) + "\n")

        # snapshots/{initial,goal}.{png,json}; PNGs and probe JSON are independent.
        import sys as _sys
        for phase_name, png_bytes in (inputs.snapshot_renders or {}).items():
            if not png_bytes:
                continue
            target = layout.snapshots_dir / f"{phase_name}.png"
            try:
                target.write_bytes(png_bytes)
            except (OSError, TypeError) as exc:
                # Log loudly so a snapshot-less bundle does not look complete.
                print(
                    f"[curator] snapshot PNG write FAILED for {target} "
                    f"({type(exc).__name__}: {exc})",
                    file=_sys.stderr, flush=True,
                )
        for phase_name, probe_json in (inputs.snapshot_probes or {}).items():
            target = layout.snapshots_dir / f"{phase_name}.json"
            # Embedded XML identical to code/scene.xml becomes a reference.
            payload, xml_verdict = _scene_xml_ref_payload(
                probe_json, canonical_scene_xml, written_scene_xml,
            )
            if xml_verdict == "divergent":
                print(
                    f"[curator] snapshot {phase_name}.json scene_xml DIFFERS "
                    f"from extracted code/scene.xml — keeping its inline "
                    f"copy (non-duplicate data is never destroyed)",
                    file=_sys.stderr, flush=True,
                )
            try:
                target.write_text(
                    json.dumps(payload, indent=2, default=str),
                    encoding="utf-8",
                )
            except (OSError, TypeError) as exc:
                print(
                    f"[curator] snapshot probe write FAILED for {target} "
                    f"({type(exc).__name__}: {exc})",
                    file=_sys.stderr, flush=True,
                )

        # Review evidence is bundled before review; its absence never loses code.
        try:
            from robocommons.validation.semantic_review import write_review_packet
            write_review_packet(
                layout.run_dir, code=inputs.code or "",
                schema=dict(inputs.task_schema or inputs.plan.to_dict()),
                plan=inputs.plan.to_dict())
        except Exception as exc:
            print(f"[curator] review packet unavailable: {exc}", file=_sys.stderr, flush=True)

        verdict = str(inputs.validation.get("verdict", "unknown"))
        # Scan every exported .py, including descriptor-written companions: a
        # validation pass does not excuse a runtime import of the generator.
        from robocommons.validation.codegen_guards import scan_generator_imports
        import ast
        runtime_errors = []
        for path in sorted(layout.code_task.parent.rglob("*.py")):
            try:
                source = path.read_text(encoding="utf-8")
                ast.parse(source, filename=str(path))
                findings = scan_generator_imports(source)
                runtime_errors.extend(
                    f"{path.relative_to(layout.code_task.parent)}:{f.line}: {f.message}"
                    for f in findings)
            except (SyntaxError, UnicodeError) as exc:
                runtime_errors.append(f"{path.name}: {exc}")
        if runtime_errors:
            verdict = "fail"
        version_id = f"{inputs.plan.task_name.lower()}_{run_id.split('_')[-1]}"
        _additional = _merge_additional(inputs)
        _additional["runtime_import_check"] = {
            "ok": not runtime_errors, "errors": runtime_errors,
            "scope": "Exported Python source; transitive native dependencies require an isolated consumer check.",
        }
        # The seed that replays this bundle's layout draw.
        _seed = None
        for _ph in ("initial", "goal"):
            _seed = (((inputs.snapshot_probes or {}).get(_ph) or {})
                     .get("episode_export") or {}).get("layout_seed")
            if _seed is not None:
                break
        if _seed is not None:
            _additional["layout_seed"] = int(_seed)
        if _frozen_props:
            # Bodies that stay fixed across seeds, i.e. randomization is partial.
            _additional["frozen_props"] = list(_frozen_props)
        rm = RunManifest(
            run_id=run_id,
            task_name=inputs.plan.task_name,
            domain=inputs.plan.domain,
            provider=inputs.provider,
            intent=inputs.plan.intent or inputs.natural_language,
            verdict=verdict,
            version_id=version_id,
            additional=_additional,
        )
        write_run_manifest(layout, rm)

        # The commit manifest records which required artifacts exist; an
        # incomplete bundle is kept for diagnosis but reported as a failure.
        layout.commit_version_id.write_text(version_id, encoding="utf-8")
        comp = layout.completeness(
            # Expect the spec whenever the framework can emit one, so a failed
            # emission reads as incomplete.
            expect_episode_spec=callable(_ees),
        )
        if comp["missing"]:
            print(
                f"[curator] bundle INCOMPLETE {layout.run_dir}: "
                f"{comp['n_present']}/{comp['n_required']} present, "
                f"missing={comp['missing']}",
                file=_sys.stderr, flush=True,
            )
        export_errors = []
        if comp["missing"]:
            export_errors.append("Required bundle artifacts missing: " + ", ".join(comp["missing"]))
        if episode_export_error:
            export_errors.append("Episode export: " + episode_export_error)
        if runtime_errors:
            export_errors.append("Generator-dependent runtime export: " + "; ".join(runtime_errors))
        layout.commit_manifest.write_text(
            json.dumps({
                "run_id": run_id,
                "version_id": version_id,
                "verdict": verdict,
                "task_name": inputs.plan.task_name,
                "provider": inputs.provider,
                "artifact_completeness": comp,
                # Non-empty: the bundle is kept for diagnosis; search skips it.
                "export_errors": export_errors,
                "runtime_import_check": _additional["runtime_import_check"],
            }, indent=2),
            encoding="utf-8",
        )

        # Append this version and its validator/visual/review verdicts to
        # session_manifest.yaml.
        with suppress(Exception):  # the ledger must never fail the curator
            import yaml as _yaml
            from robocommons.core.session.artifact_bundle import _sessions_root
            smf = (_sessions_root() / session_dir
                   / "session_manifest.yaml")
            sm = {}
            if smf.is_file():
                sm = _yaml.safe_load(smf.read_text()) or {}
            sm.setdefault("session_id", session_dir)
            visual = dict(
                (inputs.review_data or {}).get("visual", {}) or {}
            )
            members = sm.setdefault("members", [])
            members.append({
                "task_name": inputs.plan.task_name,
                "folder": layout.run_id,
                "run_id": run_id,
                "intent": inputs.plan.intent or inputs.natural_language,
                "modification": inputs.modification,
                "parent_run_id": inputs.parent_run_id,
                "validator_verdict": verdict,
                "visual_verdict": visual.get("verdict"),
                "visual_score": visual.get("score"),
                "visual_reason": visual.get("reason"),
                "review_flag": (inputs.review_data or {}).get(
                    "review_flag"
                ),
            })
            smf.write_text(_yaml.safe_dump(sm, sort_keys=False))

        if inputs.lineage_root:
            with suppress(Exception):  # the index must never fail the curator
                append_lineage_index(
                    layout, lineage_root=Path(inputs.lineage_root),
                    version_id=version_id, verdict=verdict, run_id=run_id,
                )
            # Per-version record in versions/*.json for humans.
            with suppress(Exception):  # must never fail the curator
                from datetime import datetime, timezone
                _meta = inputs.plan.metadata or {}
                TaskVersion(
                    version_id=version_id,
                    parent_version_id=_parent_version_id(
                        Path(inputs.lineage_root), inputs.parent_run_id),
                    domain=inputs.plan.domain,
                    assets_used=[a.cls for a in inputs.plan.assets],
                    structure_type=str(_meta.get("structure_type", "") or ""),
                    partition_property=_meta.get("partition_property"),
                    alignment_score=float(inputs.validation.get("alignment_score", 0) or 0),
                    validation_success=(str(verdict) == "pass"),
                    created_at=datetime.now(timezone.utc).isoformat(),
                    task_schema=_schema,
                    code=inputs.code,
                    success_method_review=dict(inputs.review_data or {}),
                    validation_timeline=dict(inputs.validation or {}),
                ).save(Path(inputs.lineage_root))

        return BundleOutput(
            ok=not export_errors,
            error="; ".join(export_errors) or None,
            run_id=run_id,
            run_dir=str(layout.run_dir),
            version_id=version_id,
            artifact_completeness=comp,
            bundle_paths={
                "plan": str(layout.plan_task_plan),
                "code": str(layout.code_task),
                "schema": str(layout.code_schema),
                "validation": str(layout.validation_timeline),
                "manifest": str(layout.run_manifest),
            },
        )


def _make(**_kw: Any) -> BundleWriter:
    return BundleWriter()


register_stage("artifact_curator", "adapter", _make)


__all__ = [
    "BundleInputs", "BundleOutput", "BundleWriter",
]
