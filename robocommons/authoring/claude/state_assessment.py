"""Load a recorded measured state for an assessor, with the judge's result withheld.

No simulation or judge runs here. Withholding the outcome removes one bias; the
investigator still owns which measurements are supplied and how good they are.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

from pydantic import BaseModel, ConfigDict, Field


class StateEvidence(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)
    json_file: str = Field(description="Measured JSON in reviewer scratch, not candidate code/schema or a narrative verdict")
    json_pointer: str = Field(description="RFC6901 pointer to {facts, sources, derived_claims}, e.g. /before/state. facts: measurements/native properties; sources: field-to-reader/units/frame mapping; derived_claims: tested predicates/proxies and interpretations, withheld from assessor. No judge result or expected answer in facts.")
    images: list[str] = Field(default_factory=list, max_length=4,
        description="PNG captures of this exact measured state; no unrelated initial/goal images")


class MeasuredState(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)
    facts: dict = Field(min_length=1)
    sources: dict[str, str] = Field(min_length=1)
    derived_claims: dict = Field(default_factory=dict)
    full_judge_result: bool | None = None


def load_state(evidence: StateEvidence, scratch: Path, supplied_images=()) -> tuple[dict, list[bytes], dict]:
    """Allow only owned measurements; never give the assessor arbitrary file access."""
    allowed_images = {Path(name).resolve() for name in supplied_images}
    def local_file(name, *, image=False):
        path = Path(name)
        path = (scratch / path if not path.is_absolute() else path).resolve()
        if ((not path.is_relative_to(scratch.resolve()) and not (image and path in allowed_images))
                or not path.is_file()):
            raise ValueError("State evidence must be an existing regular file inside reviewer scratch")
        if path.stat().st_size > 16 * 1024 * 1024:
            raise ValueError("State evidence exceeds 16 MiB; select a focused observation")
        return path

    source = local_file(evidence.json_file)
    source_bytes = source.read_bytes()
    value = json.loads(source_bytes)
    observed_judge = None
    pointer = evidence.json_pointer
    if pointer and not pointer.startswith("/"):
        raise ValueError("State pointer must be empty or an RFC6901 JSON pointer")
    for token in pointer.split("/")[1:]:
        if isinstance(value, dict) and type(value.get("full_judge_result")) is bool:
            observed_judge = value["full_judge_result"]
        token = token.replace("~1", "/").replace("~0", "~")
        value = value[int(token)] if isinstance(value, list) else value[token]
    if not isinstance(value, dict) or not value:
        raise ValueError("Selected measured state must be a nonempty JSON object")
    measured = MeasuredState.model_validate(value)
    if measured.full_judge_result is not None:
        observed_judge = measured.full_judge_result
    # Withhold derived claims and the judge result from the assessor.
    value = measured.model_dump(exclude={"derived_claims", "full_judge_result"})
    # Reject (not strip) outcome fields left in the facts. Free text can still
    # be biased; this limits information, it does not establish truth.
    forbidden = {"full_judge_result", "expected_judge_result", "verdict", "assessment",
                 "purpose", "preconditions_met", "expected_state", "repair_target"}
    def check(item):
        if isinstance(item, dict):
            if forbidden.intersection(item):
                raise ValueError("State contains judge/expectation fields; select measured facts only")
            for child in item.values():
                check(child)
        elif isinstance(item, list):
            for child in item:
                check(child)
    check(value)
    images, provenance = [], {"json_file": str(source), "json_pointer": pointer,
                             "file_sha256": hashlib.sha256(source_bytes).hexdigest(),
                             "observed_judge_result": observed_judge, "images": []}
    for name in evidence.images:
        path = local_file(name, image=True)
        data = path.read_bytes()
        if not data.startswith(b"\x89PNG\r\n\x1a\n"):
            raise ValueError("State image must be PNG")
        images.append(data)
        provenance["images"].append({"file": str(path), "sha256": hashlib.sha256(data).hexdigest()})
    return value, images, provenance
