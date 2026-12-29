import time

from typer.testing import CliRunner

from voice_agent.cli import app
from voice_agent.pipeline import ResponseMode
from voice_agent.simulate import UserSimConfig, render_comparison, run_simulation


def test_simulation_is_deterministic_per_seed():
    start = time.perf_counter()
    a = run_simulation(15, seed=3)
    b = run_simulation(15, seed=3)
    c = run_simulation(15, seed=4)
    assert time.perf_counter() - start < 10
    assert a.report.to_dict() == b.report.to_dict()
    assert a.report.to_dict() != c.report.to_dict()
    assert a.report.n_turns == 15 and a.simulated_seconds > 60


def test_barge_in_rate_drives_interruptions():
    calm = run_simulation(20, seed=5, user=UserSimConfig(barge_in_rate=0.0))
    rude = run_simulation(20, seed=5, user=UserSimConfig(barge_in_rate=0.5))
    assert calm.stats.barge_ins == 0 and calm.report.n_interrupted == 0
    assert rude.stats.barge_ins >= 5 and rude.report.n_interrupted == rude.stats.barge_ins


def test_stream_first_clause_cuts_voice_to_voice_latency():
    full = run_simulation(25, mode=ResponseMode.FULL_REPLY, seed=11)
    stream = run_simulation(25, mode=ResponseMode.STREAM_CLAUSES, seed=11)
    assert stream.report.total.p50 < full.report.total.p50
    assert stream.report.within_budget_rate > full.report.within_budget_rate
    assert "voice-to-voice p50" in render_comparison(full, stream)


def test_cli_simulate_and_text(tmp_path):
    runner = CliRunner()
    out = tmp_path / "run.json"
    res = runner.invoke(app, ["simulate", "--turns", "5", "--seed", "2", "--json", str(out)])
    assert res.exit_code == 0, res.output
    assert "TOTAL" in res.output and out.exists()
    res = runner.invoke(app, ["text", "Naa order ekkada undi? Please check cheyyandi."])
    assert res.exit_code == 0 and "CMI:" in res.output and "clause 2" in res.output
