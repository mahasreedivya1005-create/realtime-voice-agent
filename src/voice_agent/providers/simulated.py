"""Simulated providers with seeded, configurable latency distributions.

Every delay is drawn from a log-normal parameterised by its median and p95,
which is the shape real network services usually show (a long right tail).
"""

from __future__ import annotations

import asyncio
import math
import random
import re
from collections.abc import AsyncIterable, AsyncIterator, Sequence
from dataclasses import dataclass, field

from ..audio import BYTES_PER_SECOND, SAMPLE_WIDTH, AudioFrame
from .base import Message, Transcript

_Z95 = 1.6448536269514722


@dataclass(frozen=True)
class LatencyDist:
    """Log-normal latency in milliseconds; ``p95_ms == median_ms`` is deterministic."""

    median_ms: float
    p95_ms: float

    def __post_init__(self) -> None:
        if self.median_ms < 0:
            raise ValueError("median_ms must be >= 0")
        if self.p95_ms < self.median_ms:
            raise ValueError("p95_ms must be >= median_ms")

    @classmethod
    def fixed(cls, ms: float) -> LatencyDist:
        return cls(ms, ms)

    def sample_s(self, rng: random.Random) -> float:
        if self.median_ms == 0:
            return 0.0
        sigma = math.log(self.p95_ms / self.median_ms) / _Z95
        return rng.lognormvariate(math.log(self.median_ms), sigma) / 1000.0


@dataclass(frozen=True)
class SimConfig:
    stt_final: LatencyDist = LatencyDist(110, 240)
    stt_partial_every_frames: int = 10
    stt_words_per_s: float = 2.6
    llm_ttft: LatencyDist = LatencyDist(210, 450)
    llm_token: LatencyDist = LatencyDist(18, 40)
    tts_ttfb: LatencyDist = LatencyDist(80, 170)
    tts_prep_ms_per_char: float = 0.5
    tts_audio_ms_per_char: float = 60.0
    tts_realtime_factor: float = 0.25
    tts_chunk_ms: float = 200.0
    replies: tuple[tuple[tuple[str, ...], str], ...] = field(default_factory=lambda: DEFAULT_REPLIES)

    @classmethod
    def realistic(cls) -> SimConfig:
        return cls()

    @classmethod
    def fast(cls) -> SimConfig:
        """Millisecond latencies, for tests and local smoke runs."""
        return cls(
            stt_final=LatencyDist.fixed(2),
            llm_ttft=LatencyDist.fixed(2),
            llm_token=LatencyDist.fixed(0.5),
            tts_ttfb=LatencyDist.fixed(1),
            tts_prep_ms_per_char=0.0,
            tts_realtime_factor=0.0,
        )


DEFAULT_REPLIES: tuple[tuple[tuple[str, ...], str], ...] = (
    (("order", "ekkada"), "Sare andi, mee order ippude dispatch ayyindi. It should reach you by tomorrow evening, inka emaina kavala?"),
    (("appointment",), "Mee appointment repu udayam 10 gantalaki confirm chesanu. I will also send a reminder SMS one hour before."),
    (("balance", "బ్యాలెన్స్", "ఎంత"), "మీ బ్యాలెన్స్ 2,450 రూపాయలు ఉంది. Last transaction was a UPI payment of 300 rupees yesterday."),
    (("plan", "data"), "Avunu, aa plan lo unlimited calls untayi, data per day 2 GB. Shall I activate it on your number now?"),
    (("slot", "friday"), "Sorry andi, Friday slot full ayyindi. Saturday at 4 PM is available, adi okay na?"),
    (("internet", "slow"), "నేను మీ complaint register చేశాను, ticket number 58213. Our team will call you within 24 hours."),
    (("address",), "Delivery address change cheyyali ante, please tell me the new pincode first."),
    (("refund",), "Mee refund process lo undi, it usually takes 5 to 7 working days to reach your bank account."),
    (("sim",), "Kotha SIM kosam mee Aadhaar verify cheyyali. Nearest store lo 15 minutes lo ayipotundi."),
    (("thank", "chalu"), "Thank you andi, mee roju bagundali!"),
)


_TOKEN_RE = re.compile(r"\S+\s*")


def tokenize_for_stream(text: str) -> list[str]:
    """Split text into word-ish pieces, halving long words to mimic subword tokens."""
    pieces: list[str] = []
    for word in _TOKEN_RE.findall(text):
        core = word.rstrip()
        if len(core) > 8:
            mid = len(core) // 2
            pieces.extend([word[:mid], word[mid:]])
        else:
            pieces.append(word)
    return pieces


class SimulatedSTT:
    """Streaming STT: partials while frames arrive, final after a latency draw."""

    def __init__(self, config: SimConfig | None = None, seed: int = 0) -> None:
        self.config = config or SimConfig()
        self.rng = random.Random(seed)

    async def transcribe(self, frames: AsyncIterable[AudioFrame]) -> AsyncIterator[Transcript]:
        cfg = self.config
        n = 0
        speech_s = 0.0
        label: str | None = None
        last_partial = ""
        async for frame in frames:
            n += 1
            speech_s += frame.duration_s
            label = frame.label or label
            if label and n % cfg.stt_partial_every_frames == 0:
                words = label.split()
                k = min(len(words) - 1, int(speech_s * cfg.stt_words_per_s))
                partial = " ".join(words[:k])
                if partial and partial != last_partial:
                    last_partial = partial
                    yield Transcript(partial, is_final=False)
        await asyncio.sleep(cfg.stt_final.sample_s(self.rng))
        text = label if label is not None else f"[{round(speech_s * 1000)} ms of speech]"
        yield Transcript(text, is_final=True)


class SimulatedLLM:
    """Streams a canned code-mixed reply with seeded TTFT and inter-token gaps.

    The reply is the first canned answer whose keywords appear in the last user
    message, or a seeded random one if none match.
    """

    def __init__(self, config: SimConfig | None = None, seed: int = 0) -> None:
        self.config = config or SimConfig()
        self.rng = random.Random(seed)
        self.calls = 0

    async def stream(self, messages: Sequence[Message]) -> AsyncIterator[str]:
        cfg = self.config
        self.calls += 1
        reply = self._pick_reply(messages)
        ttft = cfg.llm_ttft.sample_s(self.rng)
        gaps = [cfg.llm_token.sample_s(self.rng) for _ in tokenize_for_stream(reply)]
        await asyncio.sleep(ttft)
        for i, piece in enumerate(tokenize_for_stream(reply)):
            if i:
                await asyncio.sleep(gaps[i])
            yield piece

    def _pick_reply(self, messages: Sequence[Message]) -> str:
        last_user = next((m.content.lower() for m in reversed(messages) if m.role == "user"), "")
        for keywords, reply in self.config.replies:
            if any(k in last_user for k in keywords):
                return reply
        return self.rng.choice(self.config.replies)[1]


class SimulatedTTS:
    """Non-streaming-input TTS: TTFB grows with text length, audio is chunked."""

    def __init__(self, config: SimConfig | None = None, seed: int = 0) -> None:
        self.config = config or SimConfig()
        self.rng = random.Random(seed)

    async def synthesize(self, text: str) -> AsyncIterator[bytes]:
        cfg = self.config
        text = text.strip()
        if not text:
            return
        ttfb = cfg.tts_ttfb.sample_s(self.rng) + len(text) * cfg.tts_prep_ms_per_char / 1000.0
        await asyncio.sleep(ttfb)
        remaining = len(text) * cfg.tts_audio_ms_per_char / 1000.0
        chunk_s = cfg.tts_chunk_ms / 1000.0
        first = True
        while remaining > 1e-9:
            dur = min(chunk_s, remaining)
            if not first:
                await asyncio.sleep(dur * cfg.tts_realtime_factor)
            first = False
            n_bytes = int(round(dur * BYTES_PER_SECOND / SAMPLE_WIDTH)) * SAMPLE_WIDTH
            yield bytes(n_bytes)
            remaining -= dur


def build_simulated(config: SimConfig | None = None, seed: int = 0) -> tuple[SimulatedSTT, SimulatedLLM, SimulatedTTS]:
    config = config or SimConfig()
    return (
        SimulatedSTT(config, seed=seed * 3 + 1),
        SimulatedLLM(config, seed=seed * 3 + 2),
        SimulatedTTS(config, seed=seed * 3 + 3),
    )
