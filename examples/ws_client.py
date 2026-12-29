"""Stream a synthetic utterance to a running ``voice-agent serve`` and print what comes back.

    voice-agent serve &                      # simulated providers by default
    python examples/ws_client.py --url ws://127.0.0.1:8000/ws

Needs the ``websockets`` package (installed with ``uvicorn[standard]``).
"""

from __future__ import annotations

import argparse
import asyncio
import json
import random
import time

import websockets

from voice_agent.audio import FRAME_MS, noise_frame


async def run(url: str, text: str, speech_s: float) -> None:
    rng = random.Random(0)
    async with websockets.connect(url, max_size=None) as ws:
        await ws.send(json.dumps({"type": "hint", "text": text}))
        n_speech = int(speech_s * 1000 / FRAME_MS)
        frames = [noise_frame(rng, 3000) for _ in range(n_speech)] + [noise_frame(rng, 30) for _ in range(25)]

        async def send() -> float:
            last_voice = 0.0
            for i, frame in enumerate(frames):
                await ws.send(frame)
                if i == n_speech - 1:
                    last_voice = time.perf_counter()
                await asyncio.sleep(FRAME_MS / 1000)
            return last_voice

        sender = asyncio.create_task(send())
        first_audio: float | None = None
        audio_bytes = 0
        async for msg in ws:
            if isinstance(msg, bytes):
                first_audio = first_audio or time.perf_counter()
                audio_bytes += len(msg)
                continue
            event = json.loads(msg)
            if event["type"] in ("stt.final", "barge_in", "error"):
                print(event["type"], event.get("text", event.get("message", "")))
            if event["type"] == "turn.metrics":
                print("server stage_ms:", {k: round(v) for k, v in (event["stage_ms"] or {}).items()})
                print("reply:", event["response_text"])
                break
        last_voice = await sender
        if first_audio is not None:
            print(f"client-side end of speech -> first audio byte: {1000 * (first_audio - last_voice):.0f} ms")
        print(f"received {audio_bytes / 32000:.2f} s of audio")
        await ws.send(json.dumps({"type": "end"}))
        async for msg in ws:
            if isinstance(msg, str) and json.loads(msg)["type"] == "session.report":
                break


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--url", default="ws://127.0.0.1:8000/ws")
    p.add_argument("--text", default="Naa refund inka raledu, eppudu vastundi?")
    p.add_argument("--speech-s", type=float, default=1.6)
    args = p.parse_args()
    asyncio.run(run(args.url, args.text, args.speech_s))


if __name__ == "__main__":
    main()
