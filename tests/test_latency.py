import random

import pytest

from voice_agent.latency import STAGES, LatencyBudget, LatencyReport, TurnTimeline, percentile


def make_turn(turn_id=0, *, stages_ms=(160, 120, 200, 90, 100), outcome="completed", start=10.0):
    t = start
    marks = [t]
    for ms in stages_ms:
        t += ms / 1000.0
        marks.append(t)
    return TurnTimeline(
        turn_id=turn_id,
        speech_end=marks[0],
        vad_end=marks[1],
        stt_final=marks[2],
        llm_first_token=marks[3],
        first_text_ready=marks[4],
        tts_first_audio=marks[5],
        completed_at=marks[5] + 2.0,
        outcome=outcome,
    )


def test_percentile_matches_numpy_linear():
    np = pytest.importorskip("numpy")
    rng = random.Random(3)
    xs = [rng.lognormvariate(5, 0.6) for _ in range(101)]
    for q in (0, 5, 50, 90, 95, 99, 100):
        assert percentile(xs, q) == pytest.approx(float(np.percentile(xs, q)))
    with pytest.raises(ValueError):
        percentile([], 50)


def test_stage_and_cumulative_accounting():
    turn = make_turn()
    stages = turn.stage_ms()
    assert list(stages) == list(STAGES)
    assert stages == pytest.approx({"endpointing": 160, "stt": 120, "llm_ttft": 200, "first_text": 90, "tts_ttfb": 100})
    cum = turn.cumulative_ms()
    assert cum["to_stt_final"] == pytest.approx(280)
    assert cum["to_llm_first_token"] == pytest.approx(480)
    assert cum["to_first_audio"] == pytest.approx(sum(stages.values())) == pytest.approx(670)


def test_turn_without_audio_has_no_latency():
    turn = make_turn()
    turn.tts_first_audio = None
    assert turn.stage_ms() is None and turn.voice_to_voice_ms() is None


def test_budget_checker_blames_the_worst_overrun():
    budget = LatencyBudget()
    ok = budget.check(make_turn().stage_ms())
    assert ok.within_budget and ok.blamed_stage is None and ok.over_by_ms == 0

    slow = budget.check(make_turn(stages_ms=(160, 120, 420, 90, 180)).stage_ms())
    assert not slow.within_budget
    assert slow.over_by_ms == pytest.approx(170)
    assert [s for s, _ in slow.offenders] == ["llm_ttft", "tts_ttfb"]
    assert slow.blamed_stage == "llm_ttft"


def test_stage_overrun_absorbed_by_slack_is_still_within_budget():
    budget = LatencyBudget(total_ms=800, stage_ms={"endpointing": 160, "stt": 120, "llm_ttft": 200, "first_text": 80, "tts_ttfb": 100})
    v = budget.check(make_turn(stages_ms=(160, 120, 260, 80, 100)).stage_ms())
    assert v.within_budget and v.blamed_stage is None
    assert v.offenders == (("llm_ttft", pytest.approx(60)),)


def test_budget_validation():
    with pytest.raises(ValueError, match="exceed"):
        LatencyBudget(total_ms=500)
    with pytest.raises(ValueError, match="unknown"):
        LatencyBudget(stage_ms={**dict.fromkeys(STAGES, 10.0), "network": 5.0})
    with pytest.raises(ValueError, match="missing"):
        LatencyBudget(stage_ms={"stt": 100.0})


def test_report_counts_and_rates():
    turns = [make_turn(i) for i in range(3)]
    turns.append(make_turn(3, stages_ms=(160, 120, 500, 90, 100)))
    interrupted_early = make_turn(4, outcome="interrupted")
    interrupted_early.llm_first_token = interrupted_early.first_text_ready = interrupted_early.tts_first_audio = None
    turns.append(interrupted_early)

    report = LatencyReport.from_turns(turns)
    assert report.n_turns == 5 and report.n_measured == 4 and report.n_interrupted == 1
    assert report.within_budget_rate == pytest.approx(0.75)
    assert report.blame_counts == {"llm_ttft": 1}
    assert report.stages["llm_ttft"].over_budget == 1
    assert report.total.p50 == pytest.approx(670)
    text = report.render()
    assert "within 800 ms budget: 75.0%" in text and "llm_ttft=1" in text
