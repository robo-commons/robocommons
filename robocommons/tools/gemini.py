"""Stateless, tool-free Gemini structured assessment via the Developer API.

No credential discovery, provider fallback, retries, or billing changes. The
caller owns the evidence, schema validation, wall deadline and receipt writing.
"""
from __future__ import annotations

from robocommons.core.env import genv

import asyncio
import base64
import json
import math
import os
from pathlib import Path
import re
import stat

import httpx  # Already installed through the harness's MCP dependency.


def api_key() -> str:
    key = os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY")
    filename = genv('GEMINI_API_KEY_FILE', environ=os.environ)
    if not key and filename:
        path = Path(filename).expanduser().resolve()
        info = path.stat()
        if not stat.S_ISREG(info.st_mode) or info.st_size > 1024:
            raise ValueError("Gemini key file must be a small regular file")
        if os.name == "posix" and (
            info.st_mode & 0o077 or (hasattr(os, "getuid") and info.st_uid != os.getuid())
        ):
            raise ValueError("Gemini key file must be owned by the current user with mode 0600")
        if path.name == ".env" or path.suffix == ".env":
            from dotenv import dotenv_values  # Already provided by MCP.
            values = dotenv_values(path, interpolate=False)
            key = values.get("GEMINI_API_KEY") or values.get("GOOGLE_API_KEY")
        else:
            key = path.read_text().strip()
    if not key or not key.strip():
        raise ValueError("Set GEMINI_API_KEY or ROBOCOMMONS_GEMINI_API_KEY_FILE; no request was sent")
    return key.strip()


async def assess(*, instructions: str, payload: dict, images: list[tuple[str, bytes]],
                 schema: dict, model: str, effort: str, timeout: float) -> tuple[dict, dict]:
    """Return JSON plus public usage/version metadata; never return thought parts."""
    if not re.fullmatch(r"gemini-[a-zA-Z0-9._-]+", model) or "streaming" in model:
        raise ValueError("Use a Gemini generateContent model ID, not a streaming endpoint")
    if effort not in {"low", "medium", "high"}:
        raise ValueError("Gemini assessor effort must be low, medium or high")
    if not math.isfinite(timeout) or timeout <= 0:
        raise ValueError("Gemini assessor timeout must be finite and positive")
    key = api_key()
    parts = [{"text": json.dumps(payload)}]
    for label, png in images:
        if not png.startswith(b"\x89PNG\r\n\x1a\n"):
            raise ValueError("Gemini assessment images must be PNG")
        parts += [{"text": "Matched capture for " + label},
                  {"inlineData": {"mimeType": "image/png",
                                  "data": base64.b64encode(png).decode()}}]
    body = json.dumps({
        "systemInstruction": {"parts": [{"text": instructions}]},
        "contents": [{"role": "user", "parts": parts}],
        "generationConfig": {"responseMimeType": "application/json",
                             "responseJsonSchema": schema,
                             "thinkingConfig": {"thinkingLevel": effort.upper()}},
    }).encode()
    # Inline generateContent has a 20 MB total request limit. Do not silently
    # resize/crop measurements or upload them to a separate persistent service.
    if len(body) > 20_000_000:
        raise ValueError("Gemini inline assessment exceeds 20 MB; select fewer matched captures")
    url = f"https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent"
    try:
        async with httpx.AsyncClient(timeout=timeout, follow_redirects=False) as client:
            response = await asyncio.wait_for(client.post(url, content=body, headers={
                "x-goog-api-key": key, "Content-Type": "application/json"}), timeout=timeout)
    except httpx.TimeoutException:
        raise asyncio.TimeoutError("Gemini assessment request timed out") from None
    except httpx.RequestError:
        raise RuntimeError("Gemini assessment transport failed; no provider fallback") from None
    if response.status_code != 200:
        # Do not echo response text, request headers, credentials, or user data.
        retry = "quota/rate limit" if response.status_code == 429 else "API error"
        raise RuntimeError(f"Gemini {retry} (HTTP {response.status_code}); no retry or provider fallback")
    data = response.json()
    candidates = data.get("candidates") or []
    if data.get("promptFeedback", {}).get("blockReason") or len(candidates) != 1:
        raise ValueError("Gemini returned no single unblocked assessment")
    candidate = candidates[0]
    if candidate.get("finishReason") != "STOP":
        raise ValueError("Gemini assessment did not finish normally; no partial acceptance")
    text = "".join(part.get("text", "") for part in candidate.get("content", {}).get("parts", [])
                   if not part.get("thought"))
    output = json.loads(text)
    if not isinstance(output, dict):
        raise ValueError("Gemini assessment must be a JSON object")
    metadata = {name: data.get(name) for name in ("modelVersion", "responseId", "usageMetadata")}
    metadata.update(finish_reason="STOP", transport="gemini-developer-api/generateContent",
                    request_bytes=len(body), image_encoding="image/png; original bytes",
                    server_image_processing="not exposed by this receipt")
    return output, metadata
