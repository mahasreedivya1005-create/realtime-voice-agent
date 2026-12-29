import asyncio
import base64
import json
import random
import statistics

import httpx
import pytest

from voice_agent.audio import AudioFrame, noise_frame, pcm16_to_wav
from voice_agent.providers import ProviderConfigError, build_providers
from voice_agent.providers.base import LLMProvider, Message, STTProvider, TTSProvider
from voice_agent.providers.gemini import GeminiLLM, parse_sse_text, to_gemini_payload
from voice_agent.providers.sarvam import SarvamSTT, SarvamTTS
from voice_agent.providers.simulated import LatencyDist


def test_latency_dist_median_and_tail():
    rng = random.Random(0)
    dist = LatencyDist(200, 500)
    xs = sorted(dist.sample_s(rng) * 1000 for _ in range(4000))
    assert statistics.median(xs) == pytest.approx(200, rel=0.06)
    assert xs[int(0.95 * len(xs))] == pytest.approx(500, rel=0.1)
    assert LatencyDist.fixed(42).sample_s(rng) == pytest.approx(0.042)
    with pytest.raises(ValueError):
        LatencyDist(300, 100)


def test_simulated_providers_satisfy_protocols():
    stt, llm, tts = build_providers("sim", seed=1)
    assert isinstance(stt, STTProvider) and isinstance(llm, LLMProvider) and isinstance(tts, TTSProvider)
    with pytest.raises(ValueError):
        build_providers("nope")


def test_real_providers_require_keys(monkeypatch):
    for var in ("SARVAM_API_KEY", "GEMINI_API_KEY"):
        monkeypatch.delenv(var, raising=False)
    with pytest.raises(ProviderConfigError, match="SARVAM_API_KEY"):
        SarvamSTT()
    with pytest.raises(ProviderConfigError, match="GEMINI_API_KEY"):
        GeminiLLM()


def test_gemini_payload_and_sse_parsing():
    body = to_gemini_payload([Message("system", "be brief"), Message("user", "hi"), Message("assistant", "hello")])
    assert body["systemInstruction"]["parts"][0]["text"] == "be brief"
    assert [c["role"] for c in body["contents"]] == ["user", "model"]
    line = 'data: {"candidates": [{"content": {"parts": [{"text": "Sare "}, {"text": "andi"}]}}]}'
    assert parse_sse_text(line) == ["Sare ", "andi"]
    assert parse_sse_text(": keep-alive") == [] and parse_sse_text("data: [DONE]") == []


def test_gemini_stream_against_mock_transport():
    seen = {}

    def handler(request: httpx.Request) -> httpx.Response:
        seen["url"] = str(request.url)
        seen["key"] = request.headers.get("x-goog-api-key")
        chunks = [{"candidates": [{"content": {"parts": [{"text": t}]}}]} for t in ("Mee ", "refund ", "ready.")]
        sse = "".join(f"data: {json.dumps(c)}\n\n" for c in chunks)
        return httpx.Response(200, text=sse, headers={"content-type": "text/event-stream"})

    async def main():
        client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
        llm = GeminiLLM("test-key", model="m1", base_url="https://example.test/v1", client=client)
        out = [t async for t in llm.stream([Message("user", "refund?")])]
        await llm.aclose()
        return out

    assert asyncio.run(main()) == ["Mee ", "refund ", "ready."]
    assert seen["url"] == "https://example.test/v1/models/m1:streamGenerateContent?alt=sse"
    assert seen["key"] == "test-key"


def test_sarvam_stt_and_tts_against_mock_transport():
    pcm = noise_frame(random.Random(0), 1000, samples=16000)

    def handler(request: httpx.Request) -> httpx.Response:
        assert request.headers["api-subscription-key"] == "k"
        if request.url.path == "/speech-to-text":
            assert b"RIFF" in request.content
            return httpx.Response(200, json={"transcript": "naa order ekkada"})
        payload = json.loads(request.content)
        assert payload["inputs"] == ["Sare andi."]
        return httpx.Response(200, json={"audios": [base64.b64encode(pcm16_to_wav(pcm)).decode()]})

    async def frames():
        for i in range(3):
            yield AudioFrame(noise_frame(random.Random(i), 3000), 0.02 * (i + 1))

    async def main():
        client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
        stt = SarvamSTT("k", base_url="https://example.test", client=client)
        tts = SarvamTTS("k", base_url="https://example.test", client=client)
        transcripts = [t async for t in stt.transcribe(frames())]
        audio = [c async for c in tts.synthesize("Sare andi.")]
        await client.aclose()
        return transcripts, audio

    transcripts, audio = asyncio.run(main())
    assert [(t.text, t.is_final) for t in transcripts] == [("naa order ekkada", True)]
    assert b"".join(audio) == pcm and len(audio) == 5
