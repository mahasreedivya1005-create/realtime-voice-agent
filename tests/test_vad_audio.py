import random

import pytest

from voice_agent.audio import (
    FRAME_BYTES,
    AudioFrame,
    chunk_pcm,
    frame_dbfs,
    noise_frame,
    pcm16_to_wav,
    silence,
    wav_to_pcm16,
)
from voice_agent.vad import EnergyVAD, VADConfig, VadEvent


def frames(pattern, rng):
    """pattern: string of 's' (speech) and '.' (room tone); frame k ends at (k+1)*20 ms."""
    speech = noise_frame(rng, 3000)
    room = noise_frame(rng, 30)
    return [AudioFrame(speech if c == "s" else room, 0.02 * (k + 1)) for k, c in enumerate(pattern)]


def test_dbfs_levels():
    rng = random.Random(0)
    assert frame_dbfs(silence(0.02)) == -120.0
    assert frame_dbfs(noise_frame(rng, 3000)) > -35 > frame_dbfs(noise_frame(rng, 30))


def test_vad_debounce_hangover_and_timestamps():
    vad = EnergyVAD(VADConfig(start_frames=3, hangover_frames=8, preroll_frames=5))
    pattern = ".." + "s" + "." + "s" * 10 + "." * 3 + "s" * 2 + "." * 9
    events = [(k, e) for k, f in enumerate(frames(pattern, random.Random(1))) if (e := vad.process(f))]
    assert events == [(6, VadEvent.SPEECH_START), (26, VadEvent.SPEECH_END)]
    assert vad.speech_start == pytest.approx(0.08)
    assert vad.last_voiced_end == pytest.approx(0.38)
    assert len(vad.preroll()) == 5


def test_vad_ignores_isolated_clicks():
    vad = EnergyVAD()
    assert all(vad.process(f) is None for f in frames(".s..s.s..s....", random.Random(2)))


def test_wav_roundtrip_and_chunking():
    pcm = noise_frame(random.Random(4), 1000, samples=16000)
    out, rate = wav_to_pcm16(pcm16_to_wav(pcm))
    assert out == pcm and rate == 16000
    chunks = chunk_pcm(pcm, 0.2)
    assert len(chunks) == 5 and b"".join(chunks) == pcm and len(chunks[0]) == 10 * FRAME_BYTES
