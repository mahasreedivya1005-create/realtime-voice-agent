"""Thin Sarvam AI adapters (STT and TTS) over httpx.

Not exercised against the live service in tests or CI. Endpoint paths, header
name, model ids and response fields follow the public REST docs as read when
this was written; every one of them is overridable through the constructor or
environment variables, so check the current docs before relying on them.

Both endpoints are request/response here: STT is sent the whole utterance after
VAD end and TTS returns the whole clause before chunking, so their latency shows
up in the ``stt`` and ``tts_ttfb`` stages of the report.
"""

from __future__ import annotations

import base64
import os
from collections.abc import AsyncIterable, AsyncIterator
from typing import Any

from ..audio import SAMPLE_RATE, AudioFrame, chunk_pcm, pcm16_to_wav, wav_to_pcm16
from .base import ProviderConfigError, Transcript


def _httpx() -> Any:
    try:
        import httpx
    except ImportError as exc:
        raise ProviderConfigError("real providers need httpx: pip install 'realtime-voice-agent[providers]'") from exc
    return httpx


class _SarvamBase:
    def __init__(self, api_key: str | None, base_url: str | None, timeout_s: float, client: Any | None) -> None:
        self.api_key = api_key or os.environ.get("SARVAM_API_KEY", "")
        if not self.api_key:
            raise ProviderConfigError("SARVAM_API_KEY is not set")
        self.base_url = (base_url or os.environ.get("SARVAM_BASE_URL", "https://api.sarvam.ai")).rstrip("/")
        self._client = client or _httpx().AsyncClient(timeout=timeout_s)

    @property
    def headers(self) -> dict[str, str]:
        return {"api-subscription-key": self.api_key}

    async def aclose(self) -> None:
        await self._client.aclose()


class SarvamSTT(_SarvamBase):
    def __init__(
        self,
        api_key: str | None = None,
        *,
        base_url: str | None = None,
        model: str | None = None,
        language_code: str | None = None,
        path: str = "/speech-to-text",
        timeout_s: float = 10.0,
        client: Any | None = None,
    ) -> None:
        super().__init__(api_key, base_url, timeout_s, client)
        self.model = model or os.environ.get("SARVAM_STT_MODEL", "saarika:v2")
        self.language_code = language_code or os.environ.get("SARVAM_LANGUAGE", "te-IN")
        self.path = path

    async def transcribe(self, frames: AsyncIterable[AudioFrame]) -> AsyncIterator[Transcript]:
        pcm = bytearray()
        async for frame in frames:
            pcm += frame.pcm
        resp = await self._client.post(
            self.base_url + self.path,
            headers=self.headers,
            files={"file": ("utterance.wav", pcm16_to_wav(bytes(pcm)), "audio/wav")},
            data={"model": self.model, "language_code": self.language_code},
        )
        resp.raise_for_status()
        yield Transcript(str(resp.json().get("transcript", "")), is_final=True)


class SarvamTTS(_SarvamBase):
    def __init__(
        self,
        api_key: str | None = None,
        *,
        base_url: str | None = None,
        model: str | None = None,
        speaker: str | None = None,
        language_code: str | None = None,
        path: str = "/text-to-speech",
        chunk_ms: float = 200.0,
        timeout_s: float = 10.0,
        client: Any | None = None,
    ) -> None:
        super().__init__(api_key, base_url, timeout_s, client)
        self.model = model or os.environ.get("SARVAM_TTS_MODEL", "bulbul:v2")
        self.speaker = speaker or os.environ.get("SARVAM_TTS_SPEAKER", "anushka")
        self.language_code = language_code or os.environ.get("SARVAM_LANGUAGE", "te-IN")
        self.path = path
        self.chunk_ms = chunk_ms

    async def synthesize(self, text: str) -> AsyncIterator[bytes]:
        if not text.strip():
            return
        resp = await self._client.post(
            self.base_url + self.path,
            headers=self.headers,
            json={
                "inputs": [text],
                "target_language_code": self.language_code,
                "speaker": self.speaker,
                "model": self.model,
                "speech_sample_rate": SAMPLE_RATE,
            },
        )
        resp.raise_for_status()
        for audio_b64 in resp.json().get("audios", []):
            pcm, rate = wav_to_pcm16(base64.b64decode(audio_b64))
            for chunk in chunk_pcm(pcm, self.chunk_ms / 1000.0, rate):
                yield chunk
