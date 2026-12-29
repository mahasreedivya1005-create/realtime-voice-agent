"""The streaming voice-agent pipeline.

    mic frames -> VAD -> STT (per utterance) -> LLM token stream
               -> clause segmenter -> [clause queue] -> TTS -> [audio queue] -> sink

Stages are tasks joined by bounded asyncio queues, so a slow consumer pushes
back on its producer instead of letting audio pile up in memory. New user
speech while the agent is still working on (or speaking) a reply is a barge-in:
the in-flight STT, LLM and TTS tasks are cancelled, queued audio is dropped and
playback stops mid-chunk.
"""

from __future__ import annotations

import asyncio
import contextlib
import logging
from collections.abc import AsyncIterable, AsyncIterator, Awaitable, Callable, Coroutine
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Protocol

from .audio import AudioFrame, pcm_duration_s
from .latency import TurnTimeline
from .providers.base import LLMProvider, Message, STTProvider, TTSProvider
from .textmix import ClauseSegmenter, SegmenterConfig
from .vad import EnergyVAD, VadEvent

log = logging.getLogger(__name__)

DEFAULT_SYSTEM_PROMPT = (
    "You are a phone assistant for Telugu-English speakers. Reply in the same mix of Telugu and "
    "English the caller uses. Keep replies to one or two short sentences and put the key fact first."
)


class ResponseMode(str, Enum):
    STREAM_CLAUSES = "stream"
    FULL_REPLY = "full"


@dataclass(frozen=True)
class AgentConfig:
    mode: ResponseMode = ResponseMode.STREAM_CLAUSES
    system_prompt: str = DEFAULT_SYSTEM_PROMPT
    segmenter: SegmenterConfig = field(default_factory=SegmenterConfig)
    clause_queue_size: int = 4
    audio_queue_size: int = 8
    stt_queue_size: int = 256
    history_turns: int = 6


@dataclass(frozen=True)
class AgentEvent:
    type: str
    turn_id: int | None
    t: float
    data: dict[str, Any] = field(default_factory=dict)


@dataclass
class AgentStats:
    barge_ins: int = 0
    dropped_audio_chunks: int = 0
    dropped_input_frames: int = 0
    audio_chunks_played: int = 0
    errors: int = 0


class AudioSink(Protocol):
    async def play(self, chunk: bytes) -> None: ...


class PacedSink:
    """Plays audio in real time (in the loop's clock): ``play`` takes as long as the chunk."""

    def __init__(self) -> None:
        self.played_s = 0.0

    async def play(self, chunk: bytes) -> None:
        dur = pcm_duration_s(chunk)
        await asyncio.sleep(dur)
        self.played_s += dur


EventHandler = Callable[[AgentEvent], Awaitable[None]]


@dataclass(frozen=True)
class _AudioItem:
    turn_id: int
    chunk: bytes | None


async def _run_together(*coros: Coroutine[Any, Any, Any]) -> None:
    """Run coroutines concurrently; if one fails or we are cancelled, cancel the rest."""
    tasks = [asyncio.ensure_future(c) for c in coros]
    try:
        await asyncio.gather(*tasks)
    except BaseException:
        for t in tasks:
            t.cancel()
        await asyncio.gather(*tasks, return_exceptions=True)
        raise


async def _until_none(q: asyncio.Queue) -> AsyncIterator[Any]:
    while (item := await q.get()) is not None:
        yield item


class VoiceAgent:
    def __init__(
        self,
        stt: STTProvider,
        llm: LLMProvider,
        tts: TTSProvider,
        sink: AudioSink,
        *,
        vad: EnergyVAD | None = None,
        config: AgentConfig | None = None,
        on_event: EventHandler | None = None,
    ) -> None:
        self.stt, self.llm, self.tts, self.sink = stt, llm, tts, sink
        self.vad = vad or EnergyVAD()
        self.config = config or AgentConfig()
        self._on_event = on_event
        self.turns: list[TurnTimeline] = []
        self.history: list[Message] = []
        self.stats = AgentStats()
        self._current: TurnTimeline | None = None
        self._stt_in: asyncio.Queue | None = None
        self._stt_task: asyncio.Task | None = None
        self._response_task: asyncio.Task | None = None
        self._playback_task: asyncio.Task | None = None
        self._audio_q: asyncio.Queue[_AudioItem] | None = None
        self._turn_done = asyncio.Event()

    @staticmethod
    def _now() -> float:
        return asyncio.get_running_loop().time()

    async def _emit(self, type_: str, turn: TurnTimeline | None = None, **data: Any) -> None:
        if self._on_event is not None:
            await self._on_event(AgentEvent(type_, turn.turn_id if turn else None, self._now(), data))

    async def run(self, frames: AsyncIterable[AudioFrame]) -> list[TurnTimeline]:
        """Consume the mic stream until it ends, then let the last reply finish."""
        self._audio_q = asyncio.Queue(maxsize=self.config.audio_queue_size)
        self._playback_task = asyncio.create_task(self._playback())
        try:
            async for frame in frames:
                await self._on_frame(frame)
            if self._stt_in is not None:
                self._end_utterance(self._now(), self._now())
            await self._wait_current_done()
        finally:
            await self._cancel(self._stt_task, self._response_task, self._playback_task)
        return self.turns

    async def _on_frame(self, frame: AudioFrame) -> None:
        event = self.vad.process(frame)
        if event is VadEvent.SPEECH_START:
            await self._start_utterance(frame)
        elif self._stt_in is not None:
            self._push_stt(frame)
        if event is VadEvent.SPEECH_END and self._stt_in is not None:
            self._end_utterance(self.vad.last_voiced_end or frame.t, frame.t)

    async def _start_utterance(self, frame: AudioFrame) -> None:
        if self._current is not None and self._current.completed_at is None:
            await self._barge_in(self._current)
        turn = TurnTimeline(turn_id=len(self.turns), speech_start=self.vad.speech_start)
        self.turns.append(turn)
        self._current = turn
        self._stt_in = asyncio.Queue(maxsize=self.config.stt_queue_size)
        for f in self.vad.preroll():
            self._push_stt(f)
        self._stt_task = asyncio.create_task(self._transcribe(turn, self._stt_in))
        await self._emit("vad.speech_start", turn)

    def _push_stt(self, frame: AudioFrame) -> None:
        assert self._stt_in is not None
        if self._stt_in.full():
            self._stt_in.get_nowait()
            self.stats.dropped_input_frames += 1
        self._stt_in.put_nowait(frame)

    def _end_utterance(self, speech_end: float, vad_end: float) -> None:
        assert self._stt_in is not None and self._current is not None
        self._current.speech_end = speech_end
        self._current.vad_end = vad_end
        if self._stt_in.full():
            self._stt_in.get_nowait()
            self.stats.dropped_input_frames += 1
        self._stt_in.put_nowait(None)
        self._stt_in = None

    async def _transcribe(self, turn: TurnTimeline, q: asyncio.Queue) -> None:
        final = ""
        try:
            async with contextlib.aclosing(self.stt.transcribe(_until_none(q))) as events:
                async for ev in events:
                    if ev.is_final:
                        turn.stt_final = self._now()
                        final = ev.text
                        await self._emit("stt.final", turn, text=ev.text)
                        break
                    await self._emit("stt.partial", turn, text=ev.text)
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            await self._fail(turn, "stt", exc)
            return
        turn.user_text = final
        if not final.strip():
            await self._complete(turn, "empty")
            return
        self._response_task = asyncio.create_task(self._respond(turn, final))

    def _messages(self, user_text: str) -> list[Message]:
        keep = self.history[-2 * self.config.history_turns :]
        return [Message("system", self.config.system_prompt), *keep, Message("user", user_text)]

    async def _respond(self, turn: TurnTimeline, user_text: str) -> None:
        clause_q: asyncio.Queue[str | None] = asyncio.Queue(maxsize=self.config.clause_queue_size)
        spoken: list[str] = []
        messages = self._messages(user_text)
        try:
            await _run_together(self._generate(turn, messages, clause_q), self._synthesize(turn, clause_q, spoken))
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            await self._fail(turn, "response", exc)
        finally:
            turn.response_text = " ".join(spoken)
            self.history += [Message("user", user_text), Message("assistant", turn.response_text)]

    async def _generate(self, turn: TurnTimeline, messages: list[Message], out: asyncio.Queue) -> None:
        streaming = self.config.mode is ResponseMode.STREAM_CLAUSES
        segmenter = ClauseSegmenter(self.config.segmenter) if streaming else None
        parts: list[str] = []
        async with contextlib.aclosing(self.llm.stream(messages)) as tokens:
            async for token in tokens:
                if turn.llm_first_token is None:
                    turn.llm_first_token = self._now()
                parts.append(token)
                await self._emit("llm.token", turn, text=token)
                if segmenter is not None:
                    for clause in segmenter.feed(token):
                        await self._enqueue_text(turn, out, clause)
        turn.llm_done = self._now()
        for clause in segmenter.flush() if segmenter is not None else ["".join(parts).strip()]:
            await self._enqueue_text(turn, out, clause)
        await out.put(None)

    async def _enqueue_text(self, turn: TurnTimeline, out: asyncio.Queue, text: str) -> None:
        if not text:
            return
        if turn.first_text_ready is None:
            turn.first_text_ready = self._now()
        await out.put(text)

    async def _synthesize(self, turn: TurnTimeline, texts: asyncio.Queue, spoken: list[str]) -> None:
        assert self._audio_q is not None
        while (text := await texts.get()) is not None:
            turn.tts_requests += 1
            async with contextlib.aclosing(self.tts.synthesize(text)) as audio:
                started = False
                async for chunk in audio:
                    if not started:
                        started = True
                        spoken.append(text)
                    if turn.tts_first_audio is None:
                        turn.tts_first_audio = self._now()
                        await self._emit("tts.first_audio", turn)
                    await self._audio_q.put(_AudioItem(turn.turn_id, chunk))
        turn.response_text = " ".join(spoken)
        await self._audio_q.put(_AudioItem(turn.turn_id, None))

    async def _playback(self) -> None:
        assert self._audio_q is not None
        while True:
            item = await self._audio_q.get()
            turn = self.turns[item.turn_id]
            if item.chunk is None:
                await self._complete(turn, "completed")
                continue
            await self._emit("tts.audio", turn, chunk=item.chunk)
            await self.sink.play(item.chunk)
            self.stats.audio_chunks_played += 1

    async def _barge_in(self, turn: TurnTimeline) -> None:
        assert self._audio_q is not None
        await self._cancel(self._stt_task, self._response_task, self._playback_task)
        dropped = 0
        while not self._audio_q.empty():
            if self._audio_q.get_nowait().chunk is not None:
                dropped += 1
        self.stats.barge_ins += 1
        self.stats.dropped_audio_chunks += dropped
        self._playback_task = asyncio.create_task(self._playback())
        await self._emit("barge_in", turn, dropped_chunks=dropped)
        await self._complete(turn, "interrupted")

    async def _fail(self, turn: TurnTimeline, stage: str, exc: Exception) -> None:
        log.warning("turn %d failed in %s: %r", turn.turn_id, stage, exc)
        self.stats.errors += 1
        await self._emit("error", turn, stage=stage, message=repr(exc))
        await self._complete(turn, "error")

    async def _complete(self, turn: TurnTimeline, outcome: str) -> None:
        if turn.completed_at is not None:
            return
        turn.completed_at = self._now()
        turn.outcome = outcome
        self._turn_done.set()
        await self._emit("turn.metrics", turn, **_metrics_payload(turn))

    async def _wait_current_done(self) -> None:
        while self._current is not None and self._current.completed_at is None:
            self._turn_done.clear()
            await self._turn_done.wait()

    @staticmethod
    async def _cancel(*tasks: asyncio.Task | None) -> None:
        live = [t for t in tasks if t is not None and not t.done()]
        for t in live:
            t.cancel()
        await asyncio.gather(*live, return_exceptions=True)


def _metrics_payload(turn: TurnTimeline) -> dict[str, Any]:
    return {
        "outcome": turn.outcome,
        "stage_ms": turn.stage_ms(),
        "voice_to_voice_ms": turn.voice_to_voice_ms(),
        "user_text": turn.user_text,
        "response_text": turn.response_text,
    }
