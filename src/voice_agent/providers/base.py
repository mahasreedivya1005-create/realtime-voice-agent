"""Provider protocols for streaming STT, LLM and TTS."""

from __future__ import annotations

from collections.abc import AsyncIterable, AsyncIterator, Sequence
from dataclasses import dataclass
from typing import Literal, Protocol, runtime_checkable

from ..audio import AudioFrame


@dataclass(frozen=True)
class Transcript:
    text: str
    is_final: bool


@dataclass(frozen=True)
class Message:
    role: Literal["system", "user", "assistant"]
    content: str


class ProviderConfigError(RuntimeError):
    """A real provider is missing configuration such as an API key."""


@runtime_checkable
class STTProvider(Protocol):
    def transcribe(self, frames: AsyncIterable[AudioFrame]) -> AsyncIterator[Transcript]:
        """Consume one utterance of frames; yield partials, then exactly one final."""
        ...


@runtime_checkable
class LLMProvider(Protocol):
    def stream(self, messages: Sequence[Message]) -> AsyncIterator[str]:
        """Yield the reply as text deltas."""
        ...


@runtime_checkable
class TTSProvider(Protocol):
    def synthesize(self, text: str) -> AsyncIterator[bytes]:
        """Yield 16 kHz mono PCM16 audio chunks for ``text``."""
        ...
