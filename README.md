# realtime-voice-agent

A streaming voice-agent pipeline (VAD → STT → LLM → TTS) on plain `asyncio`. It times every stage of every turn against a **sub-800 ms voice-to-voice budget** and is built for code-mixed Telugu-English speech. Stages are tasks joined by bounded queues. STT partials, LLM tokens and TTS audio all stream. New caller speech cancels the reply in flight (barge-in). A budget checker names the stage that caused each miss. The goal is to make the latency engineering of a phone-style voice bot measurable and repeatable. A seeded simulator on a virtual clock replays a 50-turn conversation in about a second, so a design change (for example, sending TTS the first clause before the LLM finishes) shows up as a p50/p95 difference rather than an impression.

> **Simulated by default.** The demo, the CLI and every test use simulated STT/LLM/TTS providers with seeded latency distributions. The Sarvam AI (STT/TTS) and Google Gemini (LLM) adapters are thin httpx clients. They need API keys, they were **not** run against the live services, and CI only checks them against mocked HTTP responses. All latency numbers below come from the simulator. They are not measurements of any real provider.

## Features

- **Frame-based async pipeline**: 20 ms PCM16 frames → energy VAD (start debounce, end hangover, pre-roll) → per-utterance STT task → LLM token stream → clause segmenter → TTS → paced audio sink. Stages are linked by bounded `asyncio.Queue`s, so a slow consumer applies back-pressure.
- **Streaming everywhere**: STT partials while the caller talks, LLM deltas, chunked TTS audio.
- **Barge-in**: if the caller speaks while a reply is pending or playing, the STT, LLM and TTS tasks are cancelled (async generators closed with `aclosing`), queued audio is dropped and playback stops mid-chunk.
- **Latency instrumentation**: per-turn timestamps for speech end, VAD end, STT final, first LLM token, first text to TTS and first TTS audio byte. Reports p50/p95/max per stage, cumulative times from end of speech, and the share of turns within budget.
- **Budget checker**: an 800 ms total split into stage allocations. Each turn that misses is blamed on the stage with the largest overrun.
- **Two response modes**: `full` waits for the whole LLM reply before TTS. `stream` sends the first clause as soon as it is complete. `voice-agent compare` runs both on the same seed.
- **Code-mixed text utilities**: per-token script detection (Telugu block U+0C00–U+0C7F vs Latin), a romanized-Telugu heuristic (word list plus conservative suffix rules), the Code-Mixing Index (Das & Gambäck 2014), and a streaming clause segmenter that releases the first clause early and does not split `Rs. 499.50` or `Dr. Rao`.
- **FastAPI WebSocket endpoint**: send audio frames in, get JSON events and binary reply audio back.
- **Virtual-time event loop**: a `SelectorEventLoop` whose clock jumps to the next timer when every task is waiting. Simulations and timing tests are exact and take milliseconds.

## Architecture

```mermaid
flowchart LR
    MIC[mic / WebSocket<br/>20 ms PCM16 frames] --> VAD[EnergyVAD<br/>debounce + hangover]
    VAD -- speech frames --> STTQ[(utterance queue)]
    STTQ --> STT[STT provider<br/>partials, final]
    STT -- final text --> LLM[LLM provider<br/>token stream]
    LLM --> SEG[ClauseSegmenter<br/>first clause early]
    SEG --> CQ[(clause queue<br/>bounded)]
    CQ --> TTS[TTS provider<br/>chunked audio]
    TTS --> AQ[(audio queue<br/>bounded = back-pressure)]
    AQ --> SINK[sink: paced speaker<br/>or WebSocket]
    VAD -. new speech while replying .-> BI{{barge-in:<br/>cancel STT/LLM/TTS,<br/>drop queued audio}}
    BI -.-> LLM & TTS & AQ
```

Stage spans measured per turn (they add up to the voice-to-voice total):

```
speech end ─endpointing─▶ VAD end ─stt─▶ STT final ─llm_ttft─▶ 1st token ─first_text─▶ text to TTS ─tts_ttfb─▶ 1st audio byte
   budget:      180 ms           150 ms             250 ms                100 ms                  120 ms        = 800 ms
```

```
src/voice_agent/
  audio.py        PCM16 frames, dBFS, WAV helpers
  vad.py          energy VAD state machine
  textmix.py      script detection, romanized Telugu, CMI, clause segmenter
  latency.py      TurnTimeline, percentiles, LatencyBudget, LatencyReport
  pipeline.py     VoiceAgent: queues, streaming, barge-in, back-pressure
  vclock.py       virtual-time asyncio loop
  simulate.py     seeded caller simulator + run_simulation / comparison
  server.py       FastAPI /ws endpoint
  cli.py          `voice-agent` command
  providers/      Protocols, simulated providers, Sarvam + Gemini adapters
```

## Install

```bash
git clone https://github.com/mahasreedivya1005-create/realtime-voice-agent.git && cd realtime-voice-agent
python -m venv .venv && source .venv/bin/activate
pip install -e ".[providers,serve]" pytest   # providers = httpx, serve = uvicorn[standard]
```

Python 3.10+. The core needs only `fastapi` and `typer`.

## Quickstart

```bash
voice-agent simulate --turns 50                 # stream-first-clause mode, seed 7
voice-agent simulate --turns 50 --mode full     # wait for the full LLM reply
voice-agent compare --turns 50                  # both modes, same seed and caller
voice-agent simulate --turns 50 --json run.json # per-turn timelines as JSON
voice-agent text "Naa order ekkada undi? Please check cheyyandi."

voice-agent serve                               # ws://127.0.0.1:8000/ws, simulated providers
python examples/ws_client.py                    # streams a synthetic utterance in real time
pytest -q
```

Real providers (not exercised here): copy `.env.example`, set `SARVAM_API_KEY` and `GEMINI_API_KEY`, and run `VOICE_AGENT_PROVIDERS=real voice-agent serve`.

### WebSocket protocol (`/ws`)

| direction | frame | meaning |
|---|---|---|
| client → server | binary | mono PCM16, 16 kHz, any chunk size (re-framed to 20 ms) |
| client → server | `{"type":"hint","text":...}` | reference transcript for the *simulated* STT (ignored by real STT) |
| client → server | `{"type":"end"}` | end of input; server finishes the reply, sends `session.report`, closes |
| server → client | JSON | `vad.speech_start`, `stt.partial`, `stt.final`, `llm.token`, `tts.first_audio`, `barge_in` (flush playback), `turn.metrics`, `error`, `session.report` |
| server → client | binary | reply audio chunks (PCM16, 16 kHz) |

## Example output

All output below is copied from real runs of this repo on the simulated providers (Python 3.12, macOS).

`voice-agent simulate --turns 50` (1.2 s wall time for 413 s of simulated conversation):

```
mode=stream seed=7 simulated=413.0s of conversation
turns: 50  measured: 50  interrupted (barge-in): 6

stage        span                          budget     p50     p95     max  >budget
endpointing  speech end -> VAD end            180     160     160     160        0
stt          VAD end -> STT final             150     116     249     513       14
llm_ttft     STT final -> LLM 1st token       250     209     399     583       16
first_text   1st token -> text to TTS         100     101     187     212       26
tts_ttfb     text to TTS -> 1st audio         120     107     183     266       17
TOTAL        speech end -> 1st audio          800     716    1024    1111       13

within 800 ms budget: 74.0% of measured turns
budget misses blamed on: llm_ttft=5, stt=4, tts_ttfb=2, first_text=2
barge-ins: 6 (queued audio chunks dropped: 42), errors: 0
```

`voice-agent simulate --turns 50 --mode full`:

```
first_text   1st token -> text to TTS         100     300     441     491       49
tts_ttfb     text to TTS -> 1st audio         120     126     255     459       29
TOTAL        speech end -> 1st audio          800     930    1295    1697       38

within 800 ms budget: 24.0% of measured turns
budget misses blamed on: first_text=33, llm_ttft=2, stt=2, tts_ttfb=1
```

`voice-agent compare --turns 50`:

```
50 turns, seed=7, budget=800 ms

metric                             full reply 1st clause      delta
voice-to-voice p50                        930        716       -214 ms
voice-to-voice p95                       1295       1024       -271 ms
1st token -> text to TTS p50              300        101       -199 ms
text to TTS -> 1st audio p50              126        107        -19 ms
turns within budget                     24.0%      74.0%     +50.0 pp
```

`voice-agent text "Naa order ekkada undi? Please check cheyyandi, నాకు రేపు delivery కావాలి."`:

```
Naa                  latin   te
order                latin   en
ekkada               latin   te
undi?                latin   te
Please               latin   en
check                latin   en
cheyyandi,           latin   te
నాకు                 telugu  te
రేపు                 telugu  te
delivery             latin   en
కావాలి.              telugu  te

CMI: 36.4
clause 1: Naa order ekkada undi?
clause 2: Please check cheyyandi, నాకు రేపు delivery కావాలి.
```

One live turn through `uvicorn` and `examples/ws_client.py` (real sockets, real-time sleeps, simulated providers; a single turn, so it varies from run to run):

```
stt.final Naa refund inka raledu, eppudu vastundi?
server stage_ms: {'endpointing': 177, 'stt': 149, 'llm_ttft': 579, 'first_text': 106, 'tts_ttfb': 66}
reply: Mee refund process lo undi, it usually takes 5 to 7 working days to reach your bank account.
client-side end of speech -> first audio byte: 1077 ms
received 5.46 s of audio
```

`pytest -q`: `49 passed in 3.56s`.

## Design decisions

- **Measure from end of speech, not from VAD end.** The VAD hangover (8 × 20 ms = 160 ms here) is a real cost the caller waits through. It sits inside the budget as `endpointing`, which shows the trade-off: a shorter hangover saves latency but cuts off callers who pause mid-sentence.
- **Stage allocations, not just a total.** A total alone says a turn was slow. Allocations say why. Allocations may not add up to more than the total, so every missed turn has at least one stage over its allocation to blame.
- **First clause early, later clauses at sentence ends.** The first clause is released at a comma once it has 10+ characters, or after 8 words with no punctuation, to cut time to first audio. Later clauses wait for `. ? ! ।` because longer TTS inputs sound more natural. A break only counts once the next character is whitespace, which keeps decimals and abbreviations intact in a token stream.
- **Bounded queues for back-pressure.** TTS runs faster than real time. Without a bound it would synthesize a whole reply into memory, and a barge-in would throw all of it away. With an 8-chunk (1.6 s) audio queue the producer stays just ahead of playback. A test checks that a 2-slot queue spreads TTS output over playback time while an unbounded queue does not.
- **Barge-in by cancellation.** Every provider stream is wrapped in `contextlib.aclosing`, so cancelling a task closes the provider's generator, and with it any HTTP stream, right away. Tests check both cases: the caller interrupting while the LLM is still generating, and while TTS is blocked on a full audio queue.
- **Virtual clock instead of a time-scale factor.** Scaling real sleeps down adds scheduler jitter to every number. Jumping the loop clock to the next timer makes latencies exact for a given seed, so tests can assert `520 ms` rather than a range.
- **Log-normal latencies set by median and p95.** This matches the long right tail of network services and is easy to tune from a provider's published or observed percentiles.
- **Romanized Telugu by word list plus suffixes.** It is cheap and transparent, and a small guard list covers obvious English collisions (`Hindi`, `under`). A trained token-level language-ID model would be better, but it would add a dependency and a model to ship.

## Limitations

- Latency numbers are simulator outputs whose distributions were chosen by hand. They show the pipeline's behaviour and the relative effect of design choices. They are not benchmarks of Sarvam, Gemini or any other service.
- The Sarvam and Gemini adapters follow the public REST docs as read when this was written (endpoint paths, headers, payload fields and model ids are all configurable). They were tested only against mocked responses. Both Sarvam calls are request/response, so STT waits for VAD end and TTS waits for the whole clause.
- The VAD is energy-based. It is fine for clean simulated audio and will false-trigger on noise or the agent's own echo. A production system would use a neural VAD and echo cancellation.
- Any new speech start while a turn is unfinished counts as a barge-in, including a caller who pauses longer than the hangover and then continues. Merging such continuations into one turn is not implemented.
- The WebSocket server keeps one agent per connection with no auth, rate limiting or session persistence.

## License

MIT, see [LICENSE](LICENSE).
