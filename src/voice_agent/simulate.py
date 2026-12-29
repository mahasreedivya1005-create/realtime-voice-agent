"""Closed-loop conversation simulator on a virtual clock.

A scripted caller speaks code-mixed utterances as 20 ms PCM frames, listens to
the agent, and either waits for the reply to finish (plus a think pause) or
barges in partway through it. Everything is seeded, so a given seed always
yields the same latency report.
"""

from __future__ import annotations

import asyncio
import random
from collections.abc import AsyncIterator
from dataclasses import dataclass, replace

from .audio import FRAME_MS, AudioFrame, noise_frame
from .latency import LatencyBudget, LatencyReport, TurnTimeline
from .pipeline import AgentConfig, AgentStats, PacedSink, ResponseMode, VoiceAgent
from .providers.simulated import LatencyDist, SimConfig, build_simulated
from .vclock import run_virtual

USER_UTTERANCES: tuple[str, ...] = (
    "Hello andi, naa order ekkada undi?",
    "Naaku repu morning appointment kavali, is ten o'clock free?",
    "నా account balance ఎంత ఉంది?",
    "Ee plan lo data entha vastundi per day?",
    "Friday slot dorukutunda, lekapothe Saturday okay.",
    "Naa internet chala slow ga undi since yesterday, please check cheyyandi.",
    "Delivery address marchali, can you help?",
    "Refund inka raledu, eppudu vastundi?",
    "నాకు కొత్త SIM card కావాలి.",
    "Thank you andi, adi chalu.",
)


@dataclass(frozen=True)
class UserSimConfig:
    words_per_s: float = 2.6
    think: LatencyDist = LatencyDist(400, 900)
    barge_in_rate: float = 0.1
    barge_in_after_audio: LatencyDist = LatencyDist(700, 1400)
    max_wait_s: float = 30.0
    speech_amplitude: int = 3000
    room_tone_amplitude: int = 30

    def __post_init__(self) -> None:
        if not 0.0 <= self.barge_in_rate <= 1.0:
            raise ValueError("barge_in_rate must be in [0, 1]")


class SimulatedUser:
    """Produces the mic stream for a scripted caller that reacts to the agent."""

    def __init__(self, agent: VoiceAgent, utterances: list[str], config: UserSimConfig | None = None, seed: int = 0):
        self.agent = agent
        self.utterances = utterances
        self.config = config or UserSimConfig()
        self.rng = random.Random(seed)
        frame_rng = random.Random(seed + 10_000)
        self._speech = [noise_frame(frame_rng, self.config.speech_amplitude) for _ in range(8)]
        self._room = [noise_frame(frame_rng, self.config.room_tone_amplitude) for _ in range(8)]
        self._n = 0
        self.barge_ins_planned = 0

    async def _tick(self, label: str | None) -> AudioFrame:
        await asyncio.sleep(FRAME_MS / 1000.0)
        self._n += 1
        bank = self._speech if label is not None else self._room
        return AudioFrame(bank[self._n % len(bank)], asyncio.get_running_loop().time(), label)

    async def frames(self) -> AsyncIterator[AudioFrame]:
        cfg = self.config
        loop = asyncio.get_running_loop()
        for _ in range(5):
            yield await self._tick(None)
        for i, text in enumerate(self.utterances):
            turn_index = len(self.agent.turns)
            n_frames = max(15, round(len(text.split()) / cfg.words_per_s / (FRAME_MS / 1000.0)))
            for _ in range(n_frames):
                yield await self._tick(text)

            last = i == len(self.utterances) - 1
            barge = not last and self.rng.random() < cfg.barge_in_rate
            barge_delay = cfg.barge_in_after_audio.sample_s(self.rng)
            think = cfg.think.sample_s(self.rng)
            if barge:
                self.barge_ins_planned += 1
            deadline = loop.time() + cfg.max_wait_s
            resume_at: float | None = None
            while loop.time() < deadline:
                turn = self.agent.turns[turn_index] if len(self.agent.turns) > turn_index else None
                if resume_at is None and turn is not None:
                    if barge and turn.tts_first_audio is not None:
                        resume_at = turn.tts_first_audio + barge_delay
                    elif turn.completed_at is not None:
                        resume_at = turn.completed_at + (0.0 if last else think)
                if resume_at is not None and loop.time() >= resume_at:
                    break
                yield await self._tick(None)


@dataclass
class SimulationResult:
    mode: ResponseMode
    seed: int
    turns: list[TurnTimeline]
    report: LatencyReport
    stats: AgentStats
    simulated_seconds: float


def pick_utterances(n: int, seed: int) -> list[str]:
    rng = random.Random(seed)
    return [rng.choice(USER_UTTERANCES) for _ in range(n)]


def run_simulation(
    turns: int = 50,
    *,
    mode: ResponseMode = ResponseMode.STREAM_CLAUSES,
    seed: int = 7,
    sim: SimConfig | None = None,
    user: UserSimConfig | None = None,
    budget: LatencyBudget | None = None,
    agent_config: AgentConfig | None = None,
) -> SimulationResult:
    if turns < 1:
        raise ValueError("turns must be >= 1")
    agent_config = replace(agent_config or AgentConfig(), mode=mode)

    async def main() -> tuple[VoiceAgent, float]:
        stt, llm, tts = build_simulated(sim, seed=seed)
        agent = VoiceAgent(stt, llm, tts, PacedSink(), config=agent_config)
        caller = SimulatedUser(agent, pick_utterances(turns, seed), user, seed=seed)
        await agent.run(caller.frames())
        return agent, asyncio.get_running_loop().time()

    agent, elapsed = run_virtual(main())
    return SimulationResult(
        mode=mode,
        seed=seed,
        turns=agent.turns,
        report=LatencyReport.from_turns(agent.turns, budget),
        stats=agent.stats,
        simulated_seconds=elapsed,
    )


def render_comparison(full: SimulationResult, stream: SimulationResult) -> str:
    """Side-by-side table: wait for the full LLM reply vs stream the first clause."""

    def row(name: str, a: float, b: float, unit: str = "ms") -> str:
        return f"{name:<34} {a:>10.0f} {b:>10.0f} {b - a:>+10.0f} {unit}"

    fr, sr = full.report, stream.report
    assert fr.total is not None and sr.total is not None
    lines = [
        f"{'metric':<34} {'full reply':>10} {'1st clause':>10} {'delta':>10}",
        row("voice-to-voice p50", fr.total.p50, sr.total.p50),
        row("voice-to-voice p95", fr.total.p95, sr.total.p95),
        row("1st token -> text to TTS p50", fr.stages["first_text"].p50, sr.stages["first_text"].p50),
        row("text to TTS -> 1st audio p50", fr.stages["tts_ttfb"].p50, sr.stages["tts_ttfb"].p50),
        f"{'turns within budget':<34} {100 * fr.within_budget_rate:>9.1f}% {100 * sr.within_budget_rate:>9.1f}% "
        f"{100 * (sr.within_budget_rate - fr.within_budget_rate):>+9.1f} pp",
    ]
    return "\n".join(lines)
