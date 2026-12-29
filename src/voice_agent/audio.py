"""PCM16 audio frames and small helpers shared by the VAD, providers and server."""

from __future__ import annotations

import io
import math
import random
import wave
from array import array
from dataclasses import dataclass

SAMPLE_RATE = 16_000
SAMPLE_WIDTH = 2
FRAME_MS = 20
FRAME_SAMPLES = SAMPLE_RATE * FRAME_MS // 1000
FRAME_BYTES = FRAME_SAMPLES * SAMPLE_WIDTH
BYTES_PER_SECOND = SAMPLE_RATE * SAMPLE_WIDTH


@dataclass(frozen=True, slots=True)
class AudioFrame:
    """One 20 ms frame of mono PCM16 audio.

    ``t`` is the capture time of the end of the frame, in the event loop's clock.
    ``label`` carries the reference transcript for simulated STT only; real
    providers ignore it.
    """

    pcm: bytes
    t: float
    label: str | None = None

    @property
    def duration_s(self) -> float:
        return len(self.pcm) / BYTES_PER_SECOND


def pcm_duration_s(pcm: bytes) -> float:
    return len(pcm) / BYTES_PER_SECOND


def frame_dbfs(pcm: bytes) -> float:
    """RMS level of a PCM16 buffer in dBFS (floor at -120)."""
    if len(pcm) < SAMPLE_WIDTH:
        return -120.0
    samples = array("h")
    samples.frombytes(pcm[: len(pcm) - len(pcm) % SAMPLE_WIDTH])
    energy = math.fsum(s * s for s in samples) / len(samples)
    if energy <= 0:
        return -120.0
    return max(-120.0, 20.0 * math.log10(math.sqrt(energy) / 32768.0))


def noise_frame(rng: random.Random, amplitude: int, samples: int = FRAME_SAMPLES) -> bytes:
    """Uniform noise frame; amplitude ~3000 reads as speech, ~30 as room tone."""
    return array("h", (rng.randint(-amplitude, amplitude) for _ in range(samples))).tobytes()


def silence(duration_s: float) -> bytes:
    n = int(round(duration_s * SAMPLE_RATE)) * SAMPLE_WIDTH
    return bytes(n)


def pcm16_to_wav(pcm: bytes, sample_rate: int = SAMPLE_RATE) -> bytes:
    buf = io.BytesIO()
    with wave.open(buf, "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(SAMPLE_WIDTH)
        w.setframerate(sample_rate)
        w.writeframes(pcm)
    return buf.getvalue()


def wav_to_pcm16(data: bytes) -> tuple[bytes, int]:
    """Return (pcm, sample_rate) from a mono or stereo 16-bit WAV."""
    with wave.open(io.BytesIO(data), "rb") as w:
        if w.getsampwidth() != SAMPLE_WIDTH:
            raise ValueError(f"expected 16-bit WAV, got {8 * w.getsampwidth()}-bit")
        pcm = w.readframes(w.getnframes())
        if w.getnchannels() == 2:
            stereo = array("h")
            stereo.frombytes(pcm)
            pcm = array("h", stereo[0::2]).tobytes()
        return pcm, w.getframerate()


def chunk_pcm(pcm: bytes, chunk_s: float, sample_rate: int = SAMPLE_RATE) -> list[bytes]:
    step = max(SAMPLE_WIDTH, int(chunk_s * sample_rate) * SAMPLE_WIDTH)
    return [pcm[i : i + step] for i in range(0, len(pcm), step)]
