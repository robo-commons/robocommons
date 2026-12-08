"""Paths and helpers for a run's artifact bundle.

:class:`BundleLayout` names every path in one bundle; the curator in
``robocommons/bank/bundle_writer.py`` writes the files. Bundles live in the
session tree: ``<sessions root>/<session>/<TaskName>/`` (see
:func:`_sessions_root`). :func:`find_run_dir` also checks the flat runs root,
``<runs root>/<run_id>/`` (see :func:`_root`).

Layout of one bundle, as the curator writes it:

    <TaskName>/
    ├── run_manifest.yaml               ← RunManifest
    ├── plan/
    │   ├── 02_task_plan.yaml
    │   └── history.json                ← the request's user turns
    ├── code/
    │   ├── task.py
    │   ├── task.schema.json
    │   ├── scene.xml, episode_spec.json, ...  ← when the framework emits them
    │   └── revisions/                  ← created empty
    ├── validation/
    │   └── timeline.json
    ├── snapshots/
    │   ├── initial.png, initial.json
    │   └── goal.png, goal.json
    ├── review/
    │   └── alignment.json
    ├── events/
    │   └── stream.jsonl                ← one AuthoringEvent per line
    └── commit/
        ├── version_id.txt
        └── commit_manifest.json        ← includes BundleLayout.completeness()
"""
from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, Optional


def _root() -> Path:
    """The flat runs root.

    In order: the ``RUNS_DIR`` setting, ``<repo root>/results/runs``, then
    ``./.<framework>/runs`` if the repo root setting is empty.
    """
    from robocommons.core.env import genv
    env = genv("RUNS_DIR")
    if env:
        return Path(env).expanduser().resolve()
    repo_root = genv("REPO_ROOT")
    if repo_root:
        return Path(repo_root).expanduser().resolve() / "results" / "runs"
    # Resolved at call time so the active framework names the dot-dir.
    from robocommons.core.framework import framework_name
    return Path.cwd() / f".{framework_name()}" / "runs"


def make_run_id(*, task_name: str, provider: str = "") -> str:
    """Generate a unique run_id: ``<task_name_lower>_<provider>_<8 hex>``.

    The hex is a SHA-256 prefix of task name, provider and the current time
    in nanoseconds, so two calls give different ids.
    """
    import time
    seed = f"{task_name}:{provider}:{time.time_ns()}".encode("utf-8")
    short = hashlib.sha256(seed).hexdigest()[:8]
    safe_task = (task_name or "task").lower().replace(" ", "_")
    safe_prov = (provider or "unknown").lower().replace(" ", "_")
    return f"{safe_task}_{safe_prov}_{short}"


# ─── Layout primitives ──────────────────────────────────────────────────────


@dataclass(frozen=True)
class BundleLayout:
    """The paths of one bundle, all under ``root / run_id``.

    Build with :func:`for_run_id`. Nothing is created on disk until
    :meth:`ensure_dirs` is called.
    """

    run_id: str
    root: Path

    @property
    def run_dir(self) -> Path:
        return self.root / self.run_id

    @property
    def run_manifest(self) -> Path:
        return self.run_dir / "run_manifest.yaml"

    @property
    def plan_dir(self) -> Path:
        return self.run_dir / "plan"

    @property
    def code_dir(self) -> Path:
        return self.run_dir / "code"

    @property
    def revisions_dir(self) -> Path:
        return self.code_dir / "revisions"

    @property
    def validation_dir(self) -> Path:
        return self.run_dir / "validation"

    @property
    def snapshots_dir(self) -> Path:
        return self.run_dir / "snapshots"

    @property
    def review_dir(self) -> Path:
        return self.run_dir / "review"

    @property
    def events_dir(self) -> Path:
        return self.run_dir / "events"

    @property
    def commit_dir(self) -> Path:
        return self.run_dir / "commit"

    # ─── Specific files ─────────────────────────────────────────────────

    @property
    def plan_task_plan(self) -> Path:
        return self.plan_dir / "02_task_plan.yaml"

    @property
    def code_task(self) -> Path:
        return self.code_dir / "task.py"

    @property
    def code_schema(self) -> Path:
        return self.code_dir / "task.schema.json"

    @property
    def validation_timeline(self) -> Path:
        return self.validation_dir / "timeline.json"

    @property
    def snapshot_initial(self) -> Path:
        return self.snapshots_dir / "initial.png"

    @property
    def snapshot_goal(self) -> Path:
        return self.snapshots_dir / "goal.png"

    @property
    def review_alignment(self) -> Path:
        return self.review_dir / "alignment.json"

    @property
    def events_stream(self) -> Path:
        return self.events_dir / "stream.jsonl"

    @property
    def commit_version_id(self) -> Path:
        return self.commit_dir / "version_id.txt"

    @property
    def commit_manifest(self) -> Path:
        return self.commit_dir / "commit_manifest.json"

    # ─── Completeness check ─────────────────────────────────────────────

    def completeness(
        self,
        expect_episode_spec: bool = False,
    ) -> Dict[str, Any]:
        """Report which required bundle files exist and are non-empty.

        ``code/episode_spec.json`` is required only when
        ``expect_episode_spec`` is True. Reads only.

        Returns ``{'present': [...], 'missing': [...], 'n_present': int,
        'n_required': int}`` with paths relative to ``run_dir``.
        """
        required = {
            "plan/02_task_plan.yaml": self.plan_task_plan,
            "code/task.py": self.code_task,
            "code/task.schema.json": self.code_schema,
            "validation/timeline.json": self.validation_timeline,
            "review/alignment.json": self.review_alignment,
            "run_manifest.yaml": self.run_manifest,
            "snapshots/initial.png": self.snapshot_initial,
            "snapshots/goal.png": self.snapshot_goal,
            "snapshots/initial.json": self.snapshots_dir / "initial.json",
            "snapshots/goal.json": self.snapshots_dir / "goal.json",
        }
        if expect_episode_spec:
            required["code/episode_spec.json"] = self.code_dir / "episode_spec.json"
        present = [
            name for name, p in required.items()
            if p.is_file() and p.stat().st_size > 0
        ]
        missing = [name for name in required if name not in present]
        return {
            "present": present,
            "missing": missing,
            "n_present": len(present),
            "n_required": len(required),
        }

    # ─── Side-effect ops ─────────────────────────────────────────────────

    def ensure_dirs(self) -> None:
        """Create the directory tree. Idempotent."""
        for d in (
            self.plan_dir, self.code_dir, self.revisions_dir,
            self.validation_dir, self.snapshots_dir, self.review_dir,
            self.events_dir, self.commit_dir,
        ):
            d.mkdir(parents=True, exist_ok=True)


def for_run_id(run_id: str, *, root: Optional[Path] = None) -> BundleLayout:
    """Construct a :class:`BundleLayout` for ``run_id`` under ``root``.

    ``run_id`` is the bundle's folder name; the curator passes the task name
    and a session folder as ``root``. ``root`` defaults to the flat runs
    root from :func:`_root`.
    """
    return BundleLayout(run_id=run_id, root=root or _root())


# ─── Sessions ───────────────────────────────────────────────────────────────
#
#   results/sessions/session_<YYYYMMDD_HHMMSS>_<uid>/  ← one session
#       session_manifest.yaml                          ← member ledger
#       <TaskNameV1>/   ← base version bundle
#       <TaskNameV2>/   ← each steering turn adds a member
#
# run_id stays the identifier in run_manifest.yaml and lineage; folders use the
# task name, which each steering turn changes.

def _sessions_root() -> Path:
    """The sessions root: SESSIONS_DIR, else beside RUNS_DIR, else under the state root."""
    from robocommons.core.env import genv
    env = genv("SESSIONS_DIR")
    if env:
        return Path(env).expanduser().resolve()
    runs_env = genv("RUNS_DIR")
    if runs_env:
        return Path(runs_env).expanduser().resolve().parent / "sessions"
    from robocommons.core.env import state_root
    return state_root() / "results" / "sessions"


def make_session_dir_name(task_name: str = "") -> str:
    """Return a new session folder name, ``session_<YYYYMMDD_HHMMSS>_<4 hex>``.

    One session folder per authoring request. The task name is on the
    member folders inside it, so ``task_name`` is accepted but not used."""
    import time
    import uuid
    return f"session_{time.strftime('%Y%m%d_%H%M%S')}_{uuid.uuid4().hex[:4]}"


def persist_dispatch_failure(
    kind: str, task: str, argv, stdout: str, stderr: str, note: str = "",
) -> Optional[Path]:
    """Save a failed Claude CLI author call's raw output, for diagnosis.

    The caller keeps only truncated copies in memory, so this writes the
    argv, a note, and the last 20,000 characters of stdout and stderr to one
    JSON file under ``<sessions root>/authoring_failures/``. Used for both
    timeouts and non-zero exits. Returns the path, or None if the write
    failed; never raises."""
    try:
        import json
        import time
        import uuid
        root = _sessions_root() / "authoring_failures"
        root.mkdir(parents=True, exist_ok=True)
        safe = "".join(ch if ch.isalnum() or ch in "-_" else "_"
                       for ch in (task or "task"))[:60]
        # Concurrent best-of-N candidates share a name, so add a uid.
        p = (root / f"{time.strftime('%Y%m%d_%H%M%S')}_{safe}_{kind}"
                    f"_{uuid.uuid4().hex[:6]}.json")
        p.write_text(json.dumps({
            "kind": kind,
            "task": task,
            "argv": [str(a) for a in (argv or [])],
            "note": note[:2000],
            "stdout_tail": (stdout or "")[-20000:],
            "stderr_tail": (stderr or "")[-20000:],
        }, indent=1))
        return p
    except Exception:
        return None


def session_dir_for_run_dir(run_dir: Path) -> str:
    """Session folder name for a bundle path, '' when not session-placed."""
    run_dir = Path(run_dir).resolve()
    try:
        rel = run_dir.relative_to(_sessions_root())
    except ValueError:
        return ""
    return rel.parts[0] if rel.parts else ""


def find_run_dir(run_id: str) -> Optional[Path]:
    """Find a bundle by run_id, or return None.

    1. The flat runs root: ``<runs root>/<run_id>/``.
    2. The session tree: any ``<sessions root>/*/*/run_manifest.yaml`` whose
       ``run_id`` field matches (there the folder is named by task).
    """
    flat = _root() / run_id
    if flat.is_dir():
        return flat
    sroot = _sessions_root()
    if not sroot.is_dir():
        return None
    for manifest in sroot.glob("*/*/run_manifest.yaml"):
        try:
            import yaml
            data = yaml.safe_load(manifest.read_text()) or {}
            if str(data.get("run_id", "")) == run_id:
                return manifest.parent
        except Exception:
            continue
    return None


# ─── run_manifest.yaml writer ───────────────────────────────────────────────


@dataclass
class RunManifest:
    """Contents of ``run_manifest.yaml``: the run's identity, verdict and version."""

    run_id: str
    task_name: str = ""
    domain: str = ""
    provider: str = ""
    intent: str = ""
    started_at: str = ""
    ended_at: str = ""
    verdict: str = ""
    version_id: Optional[str] = None
    legacy_session_dir: Optional[str] = None
    """Path to an older run directory for this run. The curator leaves it None."""

    legacy_lineage_path: Optional[str] = None
    """Path to an older lineage version record. The curator leaves it None."""

    additional: Dict[str, Any] = field(default_factory=dict)


def write_run_manifest(
    layout: BundleLayout,
    manifest: RunManifest,
) -> Path:
    """Write ``run_manifest.yaml``, creating the bundle directories. Idempotent."""
    try:
        import yaml  # type: ignore[import-untyped]
    except ImportError:  # pragma: no cover
        # Without PyYAML, write JSON, which is valid YAML.
        layout.ensure_dirs()
        layout.run_manifest.write_text(
            json.dumps(manifest.__dict__, indent=2, default=str),
            encoding="utf-8",
        )
        return layout.run_manifest

    layout.ensure_dirs()
    layout.run_manifest.write_text(
        yaml.safe_dump(manifest.__dict__, sort_keys=False, default_flow_style=False),
        encoding="utf-8",
    )
    return layout.run_manifest


# ─── Lineage index pointer ──────────────────────────────────────────────────


def append_lineage_index(
    layout: BundleLayout,
    *,
    lineage_root: Path,
    version_id: str,
    verdict: str,
    run_id: str = "",
) -> Path:
    """Record ``version_id`` → this bundle in ``<lineage_root>/index.json``.

    The index maps each version to its run_id, run_dir and verdict. An
    existing entry for ``version_id`` is replaced.
    """
    from robocommons.utils.process import exclusive_file_lock
    lineage_root = Path(lineage_root).expanduser().resolve()
    index_path = lineage_root / "index.json"
    lineage_root.mkdir(parents=True, exist_ok=True)

    # Runs in separate processes share this file: lock the read-modify-write
    # and replace the file atomically.
    with open(lineage_root / "index.json.lock", "a") as lock, exclusive_file_lock(lock):
        entries: Dict[str, Any] = {}
        if index_path.is_file():
            try:
                entries = json.loads(index_path.read_text(encoding="utf-8"))
                if not isinstance(entries, dict):
                    entries = {}
            except json.JSONDecodeError:
                entries = {}

        entries[version_id] = {
            # The run_id in run_manifest.yaml (what --parent-run takes), not the folder name.
            "run_id": run_id or layout.run_id,
            "run_dir": str(layout.run_dir),
            "verdict": verdict,
        }
        temporary = index_path.with_name(index_path.name + ".tmp")
        temporary.write_text(json.dumps(entries, indent=2, sort_keys=True), encoding="utf-8")
        temporary.replace(index_path)
    return index_path


__all__ = [
    "BundleLayout",
    "RunManifest",
    "make_run_id",
    "for_run_id",
    "make_session_dir_name",
    "session_dir_for_run_dir",
    "find_run_dir",
    "write_run_manifest",
    "append_lineage_index",
]
