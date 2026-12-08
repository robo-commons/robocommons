"""Parse a JSON object out of a model response."""
from __future__ import annotations

from contextlib import suppress
import json
import re
from typing import Optional

_JSON_FENCE = re.compile(r"```json\s*\n(.*?)\n```", re.DOTALL)


def extract_json_object(text: str) -> Optional[dict]:
    """The single JSON object in ``text``: a ```json fenced block if present,
    else the outermost ``{...}`` slice. ``None`` when nothing parseable."""
    if not text:
        return None
    m = _JSON_FENCE.search(text)
    if m:
        with suppress(json.JSONDecodeError):
            return json.loads(m.group(1))
    start = text.find("{")
    end = text.rfind("}")
    if 0 <= start < end:
        try:
            return json.loads(text[start:end + 1])
        except json.JSONDecodeError:
            return None
    return None


