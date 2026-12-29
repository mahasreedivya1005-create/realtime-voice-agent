"""``voice-agent`` command line: simulate, compare, analyse text, serve."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Optional

import typer

from .latency import LatencyBudget
from .pipeline import ResponseMode
from .simulate import UserSimConfig, render_comparison, run_simulation
from .textmix import code_mix_index, split_clauses, tag_tokens

app = typer.Typer(add_completion=False, no_args_is_help=True, help="Streaming voice-agent pipeline tools.")


def _budget(total_ms: float) -> LatencyBudget:
    default = LatencyBudget()
    scale = total_ms / default.total_ms
    return LatencyBudget(total_ms=total_ms, stage_ms={k: v * scale for k, v in default.stage_ms.items()})


@app.command()
def simulate(
    turns: int = typer.Option(50, min=1, help="Number of caller turns."),
    mode: ResponseMode = typer.Option(ResponseMode.STREAM_CLAUSES, help="stream = first clause to TTS early; full = wait for whole reply."),
    seed: int = typer.Option(7, help="Seed for every latency draw and caller decision."),
    barge_in_rate: float = typer.Option(0.1, min=0.0, max=1.0, help="Share of turns where the caller interrupts."),
    budget_ms: float = typer.Option(800.0, help="Voice-to-voice budget; stage allocations scale with it."),
    json_out: Optional[Path] = typer.Option(None, "--json", help="Also write per-turn timelines and the report here."),
) -> None:
    """Run a seeded conversation on a virtual clock and print the latency report."""
    result = run_simulation(
        turns, mode=mode, seed=seed, user=UserSimConfig(barge_in_rate=barge_in_rate), budget=_budget(budget_ms)
    )
    typer.echo(f"mode={mode.value} seed={seed} simulated={result.simulated_seconds:.1f}s of conversation")
    typer.echo(result.report.render())
    s = result.stats
    typer.echo(f"barge-ins: {s.barge_ins} (queued audio chunks dropped: {s.dropped_audio_chunks}), errors: {s.errors}")
    if json_out is not None:
        payload = {"report": result.report.to_dict(), "turns": [t.to_dict() for t in result.turns]}
        json_out.write_text(json.dumps(payload, indent=2, ensure_ascii=False))
        typer.echo(f"wrote {json_out}")


@app.command()
def compare(
    turns: int = typer.Option(50, min=1),
    seed: int = typer.Option(7),
    barge_in_rate: float = typer.Option(0.1, min=0.0, max=1.0),
) -> None:
    """Wait-for-full-reply vs stream-first-clause, same seed and caller."""
    user = UserSimConfig(barge_in_rate=barge_in_rate)
    full = run_simulation(turns, mode=ResponseMode.FULL_REPLY, seed=seed, user=user)
    stream = run_simulation(turns, mode=ResponseMode.STREAM_CLAUSES, seed=seed, user=user)
    typer.echo(f"{turns} turns, seed={seed}, budget=800 ms\n")
    typer.echo(render_comparison(full, stream))


@app.command()
def text(sentence: str = typer.Argument(..., help="Code-mixed text to analyse.")) -> None:
    """Show per-token script/language tags, the Code-Mixing Index and TTS clauses."""
    for tag in tag_tokens(sentence):
        typer.echo(f"{tag.token:<20} {tag.script.value:<7} {tag.lang}")
    typer.echo(f"\nCMI: {code_mix_index(sentence):.1f}")
    for i, clause in enumerate(split_clauses(sentence), 1):
        typer.echo(f"clause {i}: {clause}")


@app.command()
def serve(host: str = "127.0.0.1", port: int = 8000) -> None:
    """Run the WebSocket server (simulated providers unless VOICE_AGENT_PROVIDERS=real)."""
    try:
        import uvicorn
    except ImportError as exc:
        raise typer.BadParameter("uvicorn is not installed: pip install 'realtime-voice-agent[serve]'") from exc
    uvicorn.run("voice_agent.server:app", host=host, port=port)


if __name__ == "__main__":
    app()
