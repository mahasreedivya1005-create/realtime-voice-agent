import asyncio
import time
from dataclasses import replace

import pytest

from voice_agent.audio import BYTES_PER_SECOND
from voice_agent.pipeline import AgentConfig, PacedSink, ResponseMode, VoiceAgent
from voice_agent.providers.simulated import LatencyDist, SimConfig, SimulatedLLM, SimulatedSTT, SimulatedTTS, tokenize_for_stream
from voice_agent.simulate import SimulatedUser, UserSimConfig
from voice_agent.vclock import run_virtual

FIXED = SimConfig(
    stt_final=LatencyDist.fixed(100),
    llm_ttft=LatencyDist.fixed(200),
    llm_token=LatencyDist.fixed(10),
    tts_ttfb=LatencyDist.fixed(50),
    tts_prep_ms_per_char=0.0,
)
ORDER_Q = "Hello andi, naa order ekkada undi?"
ORDER_REPLY = dict((k[0], r) for k, r in FIXED.replies)["order"]
NO_BARGE = UserSimConfig(barge_in_rate=0.0, think=LatencyDist.fixed(300))


def run_agent(stt, llm, tts, utterances, *, user=NO_BARGE, config=None, sink=None):
    events = []

    async def on_event(ev):
        events.append(ev)

    async def main():
        agent = VoiceAgent(stt, llm, tts, sink or PacedSink(), config=config, on_event=on_event)
        caller = SimulatedUser(agent, utterances, user, seed=1)
        await agent.run(caller.frames())
        return agent

    return run_virtual(main()), events


def sims(config=FIXED):
    return SimulatedSTT(config), SimulatedLLM(config), SimulatedTTS(config)


def test_virtual_clock_skips_waiting():
    async def main():
        await asyncio.sleep(120)
        return asyncio.get_running_loop().time()

    start = time.perf_counter()
    assert run_virtual(main()) == pytest.approx(120)
    assert time.perf_counter() - start < 1.0


def test_single_turn_event_order_and_exact_latencies():
    agent, events = run_agent(*sims(), [ORDER_Q])
    (turn,) = agent.turns
    assert turn.outcome == "completed"
    assert turn.stage_ms() == pytest.approx(
        {"endpointing": 160, "stt": 100, "llm_ttft": 200, "first_text": 10, "tts_ttfb": 50}
    )
    assert turn.voice_to_voice_ms() == pytest.approx(520)
    assert turn.user_text == ORDER_Q and turn.response_text == ORDER_REPLY

    types = [e.type for e in events]
    first = {t: types.index(t) for t in ("vad.speech_start", "stt.partial", "stt.final", "llm.token", "tts.first_audio", "tts.audio")}
    assert list(first) == sorted(first, key=first.get)
    assert types[-1] == "turn.metrics"
    assert [e.t for e in events] == sorted(e.t for e in events)


def test_streaming_first_clause_beats_waiting_for_full_reply():
    stream, _ = run_agent(*sims(), [ORDER_Q], config=AgentConfig(mode=ResponseMode.STREAM_CLAUSES))
    full, _ = run_agent(*sims(), [ORDER_Q], config=AgentConfig(mode=ResponseMode.FULL_REPLY))
    n_tokens = len(tokenize_for_stream(ORDER_REPLY))
    s, f = stream.turns[0].stage_ms(), full.turns[0].stage_ms()
    assert f["first_text"] == pytest.approx(10 * (n_tokens - 1))
    assert f["first_text"] - s["first_text"] == pytest.approx(10 * (n_tokens - 2))
    assert stream.turns[0].tts_requests > 1 and full.turns[0].tts_requests == 1


class TrackingLLM(SimulatedLLM):
    def __init__(self, config, fail_first=False):
        super().__init__(config)
        self.closed_early = 0
        self.fail_first = fail_first

    async def stream(self, messages):
        if self.fail_first and self.calls == 0:
            self.calls += 1
            raise RuntimeError("upstream 503")
        finished = False
        try:
            async for tok in super().stream(messages):
                yield tok
            finished = True
        finally:
            self.closed_early += not finished


class TrackingTTS(SimulatedTTS):
    def __init__(self, config):
        super().__init__(config)
        self.closed_early = 0
        self.yield_times = []

    async def synthesize(self, text):
        finished = False
        try:
            async for chunk in super().synthesize(text):
                yield chunk
                self.yield_times.append(asyncio.get_running_loop().time())
            finished = True
        finally:
            self.closed_early += not finished


@pytest.mark.parametrize(
    "token_ms,llm_cut,tts_cut",
    [
        (120, 1, 0),  # caller interrupts while the LLM is still generating
        (10, 0, 1),  # LLM is done; TTS is blocked on a full audio queue
    ],
)
def test_barge_in_cancels_inflight_llm_and_tts(token_ms, llm_cut, tts_cut):
    cfg = replace(FIXED, llm_token=LatencyDist.fixed(token_ms))
    llm, tts = TrackingLLM(cfg), TrackingTTS(cfg)
    user = UserSimConfig(barge_in_rate=1.0, barge_in_after_audio=LatencyDist.fixed(400))
    agent, events = run_agent(SimulatedSTT(cfg), llm, tts, [ORDER_Q, "Refund inka raledu, eppudu vastundi?"], user=user)

    assert [t.outcome for t in agent.turns] == ["interrupted", "completed"]
    assert agent.stats.barge_ins == 1
    assert (llm.closed_early, tts.closed_early) == (llm_cut, tts_cut)
    assert (agent.stats.dropped_audio_chunks > 0) == bool(tts_cut)
    barge = next(i for i, e in enumerate(events) if e.type == "barge_in")
    assert not any(e.type in ("tts.audio", "llm.token") and e.turn_id == 0 for e in events[barge:])
    interrupted = agent.turns[0]
    assert interrupted.completed_at - interrupted.tts_first_audio == pytest.approx(0.4 + 0.06, abs=0.021)
    assert interrupted.response_text and interrupted.response_text in ORDER_REPLY


def test_audio_queue_backpressure_paces_tts():
    burst = replace(FIXED, tts_realtime_factor=0.0)

    def spread(queue_size):
        tts = TrackingTTS(burst)
        agent, _ = run_agent(
            SimulatedSTT(burst), SimulatedLLM(burst), tts, [ORDER_Q],
            config=AgentConfig(mode=ResponseMode.FULL_REPLY, audio_queue_size=queue_size),
        )
        assert agent.turns[0].outcome == "completed"
        return tts.yield_times[-1] - tts.yield_times[0], len(tts.yield_times)

    unbounded_spread, n = spread(1000)
    bounded_spread, _ = spread(2)
    chunk_s = burst.tts_chunk_ms / 1000
    assert unbounded_spread == pytest.approx(0.0)
    assert bounded_spread >= (n - 4) * chunk_s - 1e-6


def test_provider_error_fails_turn_but_agent_recovers():
    llm = TrackingLLM(FIXED, fail_first=True)
    agent, events = run_agent(SimulatedSTT(FIXED), llm, SimulatedTTS(FIXED), [ORDER_Q, ORDER_Q])
    assert [t.outcome for t in agent.turns] == ["error", "completed"]
    assert agent.stats.errors == 1
    assert any(e.type == "error" and "503" in e.data["message"] for e in events)


def test_paced_sink_takes_chunk_duration():
    async def main():
        sink = PacedSink()
        loop = asyncio.get_running_loop()
        t0 = loop.time()
        await sink.play(bytes(BYTES_PER_SECOND // 2))
        return loop.time() - t0, sink.played_s

    elapsed, played = run_virtual(main())
    assert elapsed == pytest.approx(0.5) and played == pytest.approx(0.5)
