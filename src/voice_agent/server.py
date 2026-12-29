"""FastAPI WebSocket endpoint around :class:`VoiceAgent`.

Protocol on ``/ws``:

* client -> server binary: mono PCM16 at 16 kHz, any chunk size (re-framed to 20 ms)
* client -> server text JSON:
  ``{"type": "hint", "text": "..."}`` sets the reference transcript the simulated STT
  returns for the next utterance (ignored by real STT);
  ``{"type": "end"}`` ends the input stream; the server finishes the reply,
  sends ``session.report`` and closes.
* server -> client text JSON events: ``vad.speech_start``, ``stt.partial``, ``stt.final``,
  ``llm.token``, ``tts.first_audio``, ``barge_in`` (flush your playback buffer),
  ``turn.metrics``, ``error``, ``session.report``
* server -> client binary: PCM16 reply audio chunks, in order.
"""

from __future__ import annotations

import asyncio
import json
from collections.abc import AsyncIterator, Callable
from typing import Any

from fastapi import FastAPI, WebSocket, WebSocketDisconnect

from .audio import FRAME_BYTES, AudioFrame
from .latency import LatencyBudget, LatencyReport
from .pipeline import AgentConfig, AgentEvent, VoiceAgent
from .providers import build_providers
from .vad import EnergyVAD, VADConfig

ProviderFactory = Callable[[], tuple[Any, Any, Any]]


class _Connection:
    """Serialises all sends on one socket and turns inbound bytes into frames."""

    def __init__(self, ws: WebSocket) -> None:
        self.ws = ws
        self._lock = asyncio.Lock()
        self.closed = False

    async def send_event(self, event: AgentEvent) -> None:
        if event.type == "tts.audio":
            return
        await self.send_json(
            {"type": event.type, "turn": event.turn_id, "t_ms": round(1000 * event.t, 1), **event.data}
        )

    async def send_json(self, payload: dict[str, Any]) -> None:
        async with self._lock:
            if not self.closed:
                await self.ws.send_text(json.dumps(payload, ensure_ascii=False))

    async def play(self, chunk: bytes) -> None:
        async with self._lock:
            if not self.closed:
                await self.ws.send_bytes(chunk)

    async def frames(self) -> AsyncIterator[AudioFrame]:
        loop = asyncio.get_running_loop()
        buf = bytearray()
        label: str | None = None
        while True:
            msg = await self.ws.receive()
            if msg["type"] == "websocket.disconnect":
                self.closed = True
                return
            if msg.get("bytes"):
                buf += msg["bytes"]
                while len(buf) >= FRAME_BYTES:
                    yield AudioFrame(bytes(buf[:FRAME_BYTES]), loop.time(), label)
                    del buf[:FRAME_BYTES]
            elif msg.get("text"):
                try:
                    control = json.loads(msg["text"])
                except json.JSONDecodeError:
                    await self.send_json({"type": "error", "stage": "protocol", "message": "invalid JSON"})
                    continue
                kind = control.get("type")
                if kind == "hint":
                    label = str(control.get("text", "")) or None
                elif kind == "end":
                    return
                else:
                    await self.send_json({"type": "error", "stage": "protocol", "message": f"unknown type {kind!r}"})


def create_app(
    provider_factory: ProviderFactory | None = None,
    *,
    agent_config: AgentConfig | None = None,
    vad_config: VADConfig | None = None,
    budget: LatencyBudget | None = None,
) -> FastAPI:
    factory = provider_factory or (lambda: build_providers())
    budget = budget or LatencyBudget()
    app = FastAPI(title="realtime-voice-agent", version="0.1.0")

    @app.get("/health")
    async def health() -> dict[str, str]:
        return {"status": "ok"}

    @app.websocket("/ws")
    async def voice(ws: WebSocket) -> None:
        await ws.accept()
        conn = _Connection(ws)
        stt, llm, tts = factory()
        agent = VoiceAgent(
            stt, llm, tts, conn, vad=EnergyVAD(vad_config), config=agent_config, on_event=conn.send_event
        )
        try:
            turns = await agent.run(conn.frames())
            report = LatencyReport.from_turns(turns, budget)
            await conn.send_json({"type": "session.report", **report.to_dict()})
        except WebSocketDisconnect:
            conn.closed = True
            return
        if not conn.closed:
            await ws.close()

    return app


app = create_app()
