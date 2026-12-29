"""STT / LLM / TTS providers: protocols, seeded simulators and thin real adapters."""

from __future__ import annotations

import os

from .base import LLMProvider, Message, ProviderConfigError, STTProvider, Transcript, TTSProvider
from .simulated import LatencyDist, SimConfig, SimulatedLLM, SimulatedSTT, SimulatedTTS, build_simulated


def build_providers(kind: str | None = None, *, seed: int = 0, sim: SimConfig | None = None):
    """Return (stt, llm, tts). ``kind`` is "sim" (default) or "real" (Sarvam + Gemini)."""
    kind = (kind or os.environ.get("VOICE_AGENT_PROVIDERS", "sim")).lower()
    if kind == "sim":
        return build_simulated(sim, seed=seed)
    if kind == "real":
        from .gemini import GeminiLLM
        from .sarvam import SarvamSTT, SarvamTTS

        return SarvamSTT(), GeminiLLM(), SarvamTTS()
    raise ValueError(f"unknown provider kind {kind!r}; expected 'sim' or 'real'")


__all__ = [
    "LLMProvider",
    "LatencyDist",
    "Message",
    "ProviderConfigError",
    "STTProvider",
    "SimConfig",
    "SimulatedLLM",
    "SimulatedSTT",
    "SimulatedTTS",
    "TTSProvider",
    "Transcript",
    "build_providers",
    "build_simulated",
]
