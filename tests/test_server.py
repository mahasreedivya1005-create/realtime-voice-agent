import json
import random

from fastapi.testclient import TestClient

from voice_agent.audio import noise_frame
from voice_agent.providers import build_simulated
from voice_agent.providers.simulated import SimConfig
from voice_agent.server import create_app


def make_client():
    app = create_app(lambda: build_simulated(SimConfig.fast(), seed=1))
    return TestClient(app)


def receive_until(ws, event_type, limit=2000):
    texts, audio = [], []
    for _ in range(limit):
        msg = ws.receive()
        if msg.get("bytes") is not None:
            audio.append(msg["bytes"])
            continue
        event = json.loads(msg["text"])
        texts.append(event)
        if event["type"] == event_type:
            return texts, audio
    raise AssertionError(f"no {event_type} event within {limit} messages")


def test_health():
    with make_client() as client:
        assert client.get("/health").json() == {"status": "ok"}


def test_websocket_round_trip():
    rng = random.Random(0)
    speech = b"".join(noise_frame(rng, 3000) for _ in range(30))
    room = b"".join(noise_frame(rng, 30) for _ in range(12))
    with make_client() as client, client.websocket_connect("/ws") as ws:
        ws.send_json({"type": "hint", "text": "Naa refund inka raledu"})
        ws.send_bytes(speech[:999])
        ws.send_bytes(speech[999:] + room)
        events, audio = receive_until(ws, "turn.metrics")

        types = [e["type"] for e in events]
        assert types[0] == "vad.speech_start"
        order = [types.index(t) for t in ("vad.speech_start", "stt.final", "llm.token", "tts.first_audio", "turn.metrics")]
        assert order == sorted(order)
        assert next(e for e in events if e["type"] == "stt.final")["text"] == "Naa refund inka raledu"
        metrics = events[-1]
        assert metrics["outcome"] == "completed" and "refund" in metrics["response_text"]
        assert set(metrics["stage_ms"]) == {"endpointing", "stt", "llm_ttft", "first_text", "tts_ttfb"}
        assert audio and sum(map(len, audio)) % 2 == 0

        ws.send_json({"type": "end"})
        report, _ = receive_until(ws, "session.report")
        assert report[-1]["n_turns"] == 1 and report[-1]["n_measured"] == 1


def test_websocket_rejects_unknown_control_message():
    with make_client() as client, client.websocket_connect("/ws") as ws:
        ws.send_json({"type": "dance"})
        events, _ = receive_until(ws, "error")
        assert "unknown type" in events[-1]["message"]
        ws.send_json({"type": "end"})
        report, _ = receive_until(ws, "session.report")
        assert report[-1]["n_turns"] == 0
