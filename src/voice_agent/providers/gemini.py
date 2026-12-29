"""Thin Google Gemini streaming adapter over httpx (server-sent events).

Not exercised against the live service in tests or CI. The URL template,
``alt=sse`` streaming, the ``x-goog-api-key`` header and the
``candidates[].content.parts[].text`` response path follow the public REST docs
as read when this was written; base URL, model and path are configurable.
"""

from __future__ import annotations

import json
import os
from collections.abc import AsyncIterator, Sequence
from typing import Any

from .base import Message, ProviderConfigError
from .sarvam import _httpx


def to_gemini_payload(messages: Sequence[Message]) -> dict[str, Any]:
    system = [m.content for m in messages if m.role == "system"]
    contents = [
        {"role": "model" if m.role == "assistant" else "user", "parts": [{"text": m.content}]}
        for m in messages
        if m.role != "system"
    ]
    body: dict[str, Any] = {"contents": contents}
    if system:
        body["systemInstruction"] = {"parts": [{"text": "\n".join(system)}]}
    return body


def parse_sse_text(line: str) -> list[str]:
    """Extract text deltas from one SSE ``data:`` line; ignore anything else."""
    if not line.startswith("data:"):
        return []
    raw = line[5:].strip()
    if not raw or raw == "[DONE]":
        return []
    payload = json.loads(raw)
    out: list[str] = []
    for cand in payload.get("candidates", []):
        for part in cand.get("content", {}).get("parts", []):
            if isinstance(part.get("text"), str):
                out.append(part["text"])
    return out


class GeminiLLM:
    def __init__(
        self,
        api_key: str | None = None,
        *,
        model: str | None = None,
        base_url: str | None = None,
        timeout_s: float = 30.0,
        client: Any | None = None,
    ) -> None:
        self.api_key = api_key or os.environ.get("GEMINI_API_KEY", "")
        if not self.api_key:
            raise ProviderConfigError("GEMINI_API_KEY is not set")
        self.model = model or os.environ.get("GEMINI_MODEL", "gemini-2.0-flash")
        self.base_url = (
            base_url or os.environ.get("GEMINI_BASE_URL", "https://generativelanguage.googleapis.com/v1beta")
        ).rstrip("/")
        self._client = client or _httpx().AsyncClient(timeout=timeout_s)

    async def stream(self, messages: Sequence[Message]) -> AsyncIterator[str]:
        url = f"{self.base_url}/models/{self.model}:streamGenerateContent"
        async with self._client.stream(
            "POST",
            url,
            params={"alt": "sse"},
            headers={"x-goog-api-key": self.api_key},
            json=to_gemini_payload(messages),
        ) as resp:
            resp.raise_for_status()
            async for line in resp.aiter_lines():
                for text in parse_sse_text(line):
                    yield text

    async def aclose(self) -> None:
        await self._client.aclose()
