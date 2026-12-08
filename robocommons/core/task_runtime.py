"""Load and boot a generated task with a seed, for probes and independent experiments.

Call inside a sandboxed worker, not in the orchestrator, since it imports and
runs generated code. It loads and boots tasks; it does not explore, build
goals or judge acceptance.
"""
from __future__ import annotations

from robocommons.core.env import genv

from contextlib import contextmanager
import ast
import hashlib
import importlib.util
import inspect
import json
import os
from pathlib import Path, PurePosixPath
import sys
import tempfile
import time
import uuid

from pydantic import BaseModel, ConfigDict, Field


class TaskClassNotFound(LookupError):
    """The module imported, but did not provide the requested task class."""


class CandidateExecution(BaseModel):
    """What is needed to re-run a candidate: code and schema hashes, framework,
    interpreter and PYTHONPATH.

    ``identity`` hashes these fields. Equal identities mean the same inputs,
    not that the candidate works.
    """

    model_config = ConfigDict(extra="forbid", strict=True, frozen=True)
    version: int = 1
    task_name: str = Field(min_length=1, pattern=r"^[A-Za-z_]\w*$")
    code_sha256: str = Field(pattern=r"^[a-f0-9]{64}$")
    schema_sha256: str = Field(pattern=r"^[a-f0-9]{64}$")
    framework: str = Field(min_length=1)
    python: str = Field(min_length=1)
    pythonpath: list[str]

    @property
    def identity(self) -> str:
        return digest(self.model_dump())

    @classmethod
    def from_record(cls, record):
        data = dict(record)
        identity = data.pop("identity")
        spec = cls.model_validate(data)
        if spec.version != 1 or spec.identity != identity:
            raise ValueError("Unsupported or changed candidate execution record")
        return spec


def digest(value) -> str:
    raw = value if isinstance(value, str) else json.dumps(
        value, sort_keys=True, separators=(",", ":"), allow_nan=False)
    return hashlib.sha256(raw.encode()).hexdigest()


# Metadata the orchestrator adds after authoring starts; it describes the
# contract without changing it, so contract_digest ignores it.
_DERIVED_PLAN_METADATA = ("ir_expressibility",)


def contract_digest(plan) -> str:
    """Digest of a task contract for checkpoint matching; ignores derived observations."""
    contract = plan
    if isinstance(plan, dict) and isinstance(plan.get("metadata"), dict):
        contract = {**plan, "metadata": {k: v for k, v in plan["metadata"].items()
                                         if k not in _DERIVED_PLAN_METADATA}}
    return digest(contract)


def candidate_execution(code: str, task_name: str, schema: dict) -> dict:
    from robocommons.core.sandbox import framework_runtime_environment
    python, env = framework_runtime_environment()
    record = CandidateExecution(
        task_name=task_name, code_sha256=digest(code), schema_sha256=digest(schema),
        framework=genv('FRAMEWORK', environ=env), python=python,
        pythonpath=env["PYTHONPATH"].split(os.pathsep))
    return {**record.model_dump(), "identity": record.identity}


def read_candidate_packet(path, *, task_name="") -> dict:
    """Read a saved candidate packet and check its code and schema against the
    recorded hashes. Executes nothing.

    Raises ValueError if the packet is malformed, the hashes do not match, or
    ``task_name`` differs from the recorded one.
    """
    packet = json.loads(Path(path).read_text())
    if not isinstance(packet, dict):
        raise ValueError("Candidate packet must be an object")
    code, schema = packet.get("code"), packet.get("schema")
    if not isinstance(code, str) or not code.strip() or not isinstance(schema, dict):
        raise ValueError("Candidate packet needs source code and an object schema")
    record = packet.get("execution")
    if not isinstance(record, dict) or "identity" not in record:
        raise ValueError("Candidate packet has missing or incomplete execution metadata; "
                         "use the original immutable packet")
    spec = CandidateExecution.from_record(record)
    if digest(code) != spec.code_sha256 or digest(schema) != spec.schema_sha256:
        raise ValueError("Candidate bytes/schema changed; saved packets are immutable")
    if (packet.get("task_name", spec.task_name) != spec.task_name
            or task_name and task_name != spec.task_name):
        raise ValueError("Candidate task_name differs from its execution record")
    return packet


def execution_environment(record):
    from robocommons.core.sandbox import framework_runtime_environment
    spec = CandidateExecution.from_record(record)
    python, env = framework_runtime_environment(python_executable=spec.python, env_overrides={
        "ROBOCOMMONS_FRAMEWORK": spec.framework,
        "PYTHONPATH": os.pathsep.join(spec.pythonpath),
    })
    # Use exactly the recorded path, without the caller's own checkout prepended.
    env["PYTHONPATH"] = os.pathsep.join(spec.pythonpath)
    return python, env


def _temporary_resource_reads(tree) -> list[str]:
    """Literal temp-file paths the task reads, which would break once the task moves.

    Checks Path/open reads of literals and module-level string constants only;
    files the task also writes are ignored. A heuristic, not a proof.
    """
    constants = {target.id: node.value.value for node in tree.body
                 if isinstance(node, ast.Assign) and isinstance(node.value, ast.Constant)
                 and isinstance(node.value.value, str)
                 for target in node.targets if isinstance(target, ast.Name)}

    def literal(node):
        if isinstance(node, ast.Constant) and isinstance(node.value, str):
            return node.value
        if isinstance(node, ast.Name):
            return constants.get(node.id)
        if isinstance(node, ast.Call) and node.args and (
                isinstance(node.func, ast.Name) and node.func.id == "Path"
                or isinstance(node.func, ast.Attribute) and node.func.attr == "Path"):
            return literal(node.args[0])
        return None

    temp_roots = [
        "/tmp/", "/private/tmp/", "/var/tmp/", "/var/folders/", "/private/var/folders/",
    ]
    for candidate_tmp in (tempfile.gettempdir(), str(Path(tempfile.gettempdir()).resolve())):
        if candidate_tmp:
            sep = "\\" if "\\" in candidate_tmp else "/"
            prefix = candidate_tmp.rstrip("/\\") + sep
            if prefix not in temp_roots:
                temp_roots.append(prefix)

    reads, writes = set(), set()
    for node in ast.walk(tree):
        if not isinstance(node, ast.Call):
            continue
        value, destinations = None, reads
        if isinstance(node.func, ast.Name) and node.func.id == "open" and node.args:
            mode = node.args[1] if len(node.args) > 1 else next(
                (kw.value for kw in node.keywords if kw.arg == "mode"), ast.Constant("r"))
            if isinstance(mode, ast.Constant) and isinstance(mode.value, str):
                value = literal(node.args[0])
                destinations = writes if any(flag in mode.value for flag in "wax") else reads
        elif isinstance(node.func, ast.Attribute) and node.func.attr in {
                "read_text", "read_bytes", "write_text", "write_bytes"}:
            value = literal(node.func.value)
            destinations = writes if node.func.attr.startswith("write_") else reads
        if value and any(value.startswith(prefix) for prefix in temp_roots):
            destinations.add(value)
    return sorted(reads - writes)


def write_task_source(path, code):
    """Write the task source and its declared text files, without executing code.

    A module-level literal ``ROBOCOMMONS_RUNTIME_FILES = {relative_path: text}``
    declares small text files the task
    needs. They are part of the source, so the source hash covers them, and
    each is written beside ``path`` before the module is imported. Nothing
    else is discovered, read or rewritten; installed framework assets are not
    bundled this way. Raises ValueError if the task reads temporary-file
    paths, or a declared file is unsafe, reserved or over the limits (128
    files, 2 MiB in total).
    """
    path = Path(path)
    try:
        tree = ast.parse(code)
    except SyntaxError:
        path.write_bytes(code.encode("utf-8"))  # the compile check reports syntax errors
        return
    temporary_reads = _temporary_resource_reads(tree)
    if temporary_reads:
        raise ValueError(
            f"Task reads temporary resources: {temporary_reads}. Package required text in "
            "ROBOCOMMONS_RUNTIME_FILES and resolve it relative to __file__; "
            "a scratch path is not an exported companion.")
    declarations = [node.value for node in tree.body
                    if isinstance(node, (ast.Assign, ast.AnnAssign))
                    and any(isinstance(target, ast.Name) and target.id == "ROBOCOMMONS_RUNTIME_FILES"
                            for target in (node.targets if isinstance(node, ast.Assign)
                                           else [node.target]))]
    if len(declarations) > 1:
        raise ValueError("ROBOCOMMONS_RUNTIME_FILES must have one literal declaration")
    files = ast.literal_eval(declarations[0]) if declarations else {}
    if not isinstance(files, dict) or len(files) > 128:
        raise ValueError("ROBOCOMMONS_RUNTIME_FILES must be a dict of at most 128 text files")
    root = path.parent.resolve()
    reserved = {path.name, "task.py", "task.schema.json", "candidate.py",
                "candidate.schema.json", "_agent_proposal.py", "episode_spec.json"}
    reserved = {name.casefold() for name in reserved}
    staged = []
    for name, content in files.items():
        if not isinstance(name, str) or not isinstance(content, str):
            raise ValueError("ROBOCOMMONS_RUNTIME_FILES keys and contents must be strings")
        rel = PurePosixPath(name)
        if (not rel.parts or rel.is_absolute() or str(rel) != name
                or any(char in name for char in ("\\", ":", "\0"))
                or any(part in {".", ".."} or part.startswith(".") for part in rel.parts)
                or rel.parts[0].casefold() in reserved):
            raise ValueError(f"Unsafe or reserved runtime file: {name!r}")
        target = root / name
        if any(p.is_symlink() for p in (target, *target.parents) if p != root and p.is_relative_to(root)):
            raise ValueError(f"Runtime file must not traverse symlinks: {name!r}")
        staged.append((target, content.encode("utf-8")))
    if sum(len(data) for _, data in staged) > 2 * 1024 * 1024:
        raise ValueError("Runtime text files exceed 2 MiB; use installed native assets")
    names = {str(target).casefold() for target, _ in staged}
    if len(names) != len(staged) or any(str(parent).casefold() in names
                                      for target, _ in staged for parent in target.parents):
        raise ValueError("Runtime file paths conflict with a parent file")
    for target, data in staged:
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(data)
    path.write_bytes(code.encode("utf-8"))


def load_task_class(path, task_name):
    """Import ``path`` as a fresh module and return its ``task_name`` class.

    Import errors propagate, after the module is removed from
    ``sys.modules``. Raises TaskClassNotFound if the class is missing.
    """
    name = "_robocommons_task_" + uuid.uuid4().hex
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise ImportError(f"Cannot load task source: {path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    try:
        spec.loader.exec_module(module)
        cls = getattr(module, task_name, None)
        if cls is None:
            raise TaskClassNotFound(f"class {task_name!r} not found in module")
        if not isinstance(cls, type):
            raise TypeError(f"{task_name!r} did not resolve to a task class")
        return cls
    except BaseException:
        sys.modules.pop(name, None)
        raise


def instantiate_task(cls, seed=0, workspace=None, *, render=True, resolution=(1200, 1200)):
    """Construct the task and return ``(env, reset_done)``.

    A framework env is built with its seeded reset, so ``reset_done`` is True;
    any other class is constructed bare and :func:`boot_task` resets it.
    """
    from robocommons.core.framework import active_framework, instantiate_env_seeded
    if active_framework().is_target_env(cls):
        kwargs = {"seed": seed, "workspace": workspace, "resolution": resolution}
        if not render:
            kwargs["render"] = False
        return instantiate_env_seeded(cls, **kwargs), True
    return cls(), False  # non-framework fixtures reset themselves


def boot_task(cls, seed=0, workspace=None, **kwargs):
    env, reset_done = instantiate_task(cls, seed, workspace, **kwargs)
    if not reset_done:
        try:
            params = inspect.signature(env.reset).parameters.values()
            seeded = any(p.name == "seed" or p.kind == p.VAR_KEYWORD for p in params)
            env.reset(**({"seed": seed} if seeded else {}))
        except BaseException:
            close = getattr(env, "close", None)
            if callable(close):
                close()
            raise
    return env


def lifecycle_entry(env, key, default):
    from robocommons.core.framework import lifecycle_entrypoints
    return getattr(env, lifecycle_entrypoints().get(key) or default, None)


def observe_success_control(env, measure):
    """Record an unchanged full judge beside independently measured premises.

    ``measure()`` returns JSON data: ``state`` and a nonempty ``preconditions``
    map of bool/None. The agent chooses the state readers and experiment; this
    helper does not infer support, identity, visibility, or semantic acceptance.
    Call AFTER the intervention/settling, at the point being challenged. Repeat
    at chosen ordinary-runtime steps for temporal questions. Do not use the judge
    or the same disputed proxy to establish the independent preconditions.
    """
    def snapshot():
        # Copy the measurement before the success call can mutate it.
        record = json.loads(json.dumps(measure(), allow_nan=False))
        if not isinstance(record, dict) or not isinstance(record.get("state"), dict):
            raise ValueError("measure must provide a JSON state object")
        checks = record.get("preconditions")
        if (not isinstance(checks, dict) or not checks or
                any(value is not None and type(value) is not bool for value in checks.values())):
            raise ValueError("preconditions must be a nonempty map of bool/None measurements")
        return record

    started = time.monotonic()
    judge = lifecycle_entry(env, "success_entrypoint", "_success")
    if not callable(judge):
        raise ValueError("Recorded framework success entrypoint is not callable")
    before = snapshot()
    result = bool(judge())
    after = snapshot()
    checks = [*before["preconditions"].values(), *after["preconditions"].values()]
    same_checks = before["preconditions"].keys() == after["preconditions"].keys()
    met = False if any(value is False for value in checks) else (
        None if not same_checks or any(value is None for value in checks) else True)
    return {"before": before, "after": after, "preconditions_met": met,
            "full_judge_result": result, "elapsed_s": round(time.monotonic() - started, 6),
            "scope": "One full-judge observation; premises are agent-authored measurements, "
                     "not an independent semantic verdict or physical-feasibility proof."}


@contextmanager
def open_task(packet_path, *, seed=0, render=False, state=None):
    """Open a saved draft/review packet in a fresh worker's simulation.

    Example: ``with open_task(packet) as task: ...``. The agent chooses the
    experiment and uses native/framework/MuJoCo APIs on the unchanged task.
    ``state='initial'/'goal'`` restores that exact captured state after boot;
    otherwise this performs a fresh seeded reset. ``restore_task_state`` can
    revisit captures in the same warm task. Replaying state is not a new reset
    or policy-observation conformance test.
    """
    if state is not None and state not in ('initial', 'goal'):
        raise ValueError("Captured state must be 'initial' or 'goal'")
    packet = read_candidate_packet(packet_path)
    spec = CandidateExecution.from_record(packet["execution"])
    code, schema = packet["code"], packet["schema"]
    if Path(sys.executable).resolve() != Path(spec.python).resolve():
        raise RuntimeError(f"Use the recorded framework interpreter: {spec.python}")
    # Only effective before mujoco is imported; callers use fresh worker processes.
    if not render and "mujoco" not in sys.modules:
        os.environ["MUJOCO_GL"] = "disable"
    for root in reversed(spec.pythonpath):
        if root not in sys.path:
            sys.path.insert(0, root)
    from robocommons.core.framework import _ACTIVE, resolve_framework, set_framework
    fw = resolve_framework(spec.framework)
    if fw is None:
        raise RuntimeError(f"Recorded framework cannot load: {spec.framework}")
    previous = _ACTIVE.get()
    set_framework(fw)
    env = cls = None
    try:
        from robocommons.validation.checks_runtime import _workspace_from_schema
        from robocommons.validation.checks_static import interaction_witness_targets
        with tempfile.TemporaryDirectory(prefix="robocommons-task-") as scratch:
            path = Path(scratch) / "task.py"
            write_task_source(path, code)
            cls = load_task_class(path, spec.task_name)
            cls._ROBOCOMMONS_INTERACTION_TARGETS = tuple(interaction_witness_targets(schema))
            env = boot_task(cls, seed, _workspace_from_schema(schema), render=render)
            env._robocommons_execution_identity = spec.identity
            if state is not None:
                restore_task_state(env, packet_path, state)
            yield env
    finally:
        try:
            close = getattr(env, "close", None)
            if callable(close):
                close()
        finally:
            if cls is not None:
                sys.modules.pop(cls.__module__, None)
            set_framework(previous)


def restore_task_state(task, packet_path, state):
    """Restore a captured ``'initial'`` or ``'goal'`` MuJoCo state on its own candidate.

    Raises ValueError unless the packet's hashes match the task's execution
    identity and the capture file. This resets the captured model and
    integration fields, including the robot base pose at capture time. Apply
    the intervention under test after each restore. If the model topology
    changed, rebuild it natively and measure instead of replaying. Python task
    attributes and history are not captured, so a restore does not replay the
    full success check or a time sequence.
    """
    if state not in ('initial', 'goal'):
        raise ValueError("Captured state must be 'initial' or 'goal'")
    packet = read_candidate_packet(packet_path)
    spec = CandidateExecution.from_record(packet['execution'])
    if getattr(task, '_robocommons_execution_identity', None) != spec.identity:
        raise ValueError('Captured state belongs to a different candidate execution')
    evidence = packet.get('review_evidence') or {}
    if evidence.get('code_sha256') != spec.code_sha256:
        raise ValueError('Captured state lacks matching candidate provenance')
    historical = hashlib.sha256(json.dumps(packet['schema'], sort_keys=True).encode()).hexdigest()
    if evidence.get('schema_sha256') not in {spec.schema_sha256, historical}:
        raise ValueError('Captured state lacks matching schema provenance')
    path = Path(evidence.get('capture_states') or '').resolve()
    hashes = {value for name, value in (evidence.get('files_sha256') or {}).items()
              if Path(name).resolve() == path}
    if not path.is_file() or hashes != {hashlib.sha256(path.read_bytes()).hexdigest()}:
        raise ValueError('Captured states missing, changed or conflicting; revalidate the candidate')
    captures = json.loads(path.read_text())
    if state not in captures:
        raise ValueError(f'No captured {state} state; its validation stage may not have run')
    from robocommons.validation.snapshot_rendering import restore_render_state
    restore_render_state(task, captures[state])
    return {'state': state, 'execution_identity': spec.identity, 'capture_path': str(path),
            'physics_options_restored': 'physics_options' in captures[state]}
