"""Per-turn timestamps, percentile reports and a voice-to-voice budget checker."""

from __future__ import annotations

import math
from collections import Counter
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import asdict, dataclass, field
from types import MappingProxyType

STAGES: tuple[str, ...] = ("endpointing", "stt", "llm_ttft", "first_text", "tts_ttfb")

STAGE_LABELS = {
    "endpointing": "speech end -> VAD end",
    "stt": "VAD end -> STT final",
    "llm_ttft": "STT final -> LLM 1st token",
    "first_text": "1st token -> text to TTS",
    "tts_ttfb": "text to TTS -> 1st audio",
}

_EPS_MS = 1e-6  # float noise from subtracting loop timestamps

_MARKS = ("speech_end", "vad_end", "stt_final", "llm_first_token", "first_text_ready", "tts_first_audio")


@dataclass
class TurnTimeline:
    """Loop-clock timestamps (seconds) for one user turn and the agent's reply."""

    turn_id: int
    speech_start: float | None = None
    speech_end: float | None = None
    vad_end: float | None = None
    stt_final: float | None = None
    llm_first_token: float | None = None
    first_text_ready: float | None = None
    tts_first_audio: float | None = None
    llm_done: float | None = None
    completed_at: float | None = None
    outcome: str = "pending"
    user_text: str = ""
    response_text: str = ""
    tts_requests: int = 0

    @property
    def interrupted(self) -> bool:
        return self.outcome == "interrupted"

    def stage_ms(self) -> dict[str, float] | None:
        """Stage durations in ms, or None if the turn never produced audio."""
        marks = [getattr(self, m) for m in _MARKS]
        if any(m is None for m in marks):
            return None
        return {stage: 1000.0 * (b - a) for stage, a, b in zip(STAGES, marks, marks[1:])}

    def cumulative_ms(self) -> dict[str, float] | None:
        """Milliseconds from end of user speech to each downstream milestone."""
        if self.stage_ms() is None:
            return None
        assert self.speech_end is not None
        return {
            "to_stt_final": 1000.0 * (self.stt_final - self.speech_end),  # type: ignore[operator]
            "to_llm_first_token": 1000.0 * (self.llm_first_token - self.speech_end),  # type: ignore[operator]
            "to_first_audio": 1000.0 * (self.tts_first_audio - self.speech_end),  # type: ignore[operator]
        }

    def voice_to_voice_ms(self) -> float | None:
        cum = self.cumulative_ms()
        return None if cum is None else cum["to_first_audio"]

    def to_dict(self) -> dict:
        d = asdict(self)
        d["stage_ms"] = self.stage_ms()
        d["voice_to_voice_ms"] = self.voice_to_voice_ms()
        return d


def percentile(values: Sequence[float], q: float) -> float:
    """Linear-interpolated percentile (same as numpy's default method)."""
    if not values:
        raise ValueError("percentile of empty sequence")
    if not 0.0 <= q <= 100.0:
        raise ValueError("q must be in [0, 100]")
    xs = sorted(values)
    pos = (len(xs) - 1) * q / 100.0
    lo, hi = math.floor(pos), math.ceil(pos)
    return xs[lo] + (xs[hi] - xs[lo]) * (pos - lo)


DEFAULT_STAGE_BUDGET_MS: Mapping[str, float] = MappingProxyType(
    {"endpointing": 180.0, "stt": 150.0, "llm_ttft": 250.0, "first_text": 100.0, "tts_ttfb": 120.0}
)


@dataclass(frozen=True)
class BudgetVerdict:
    total_ms: float
    within_budget: bool
    over_by_ms: float
    offenders: tuple[tuple[str, float], ...]

    @property
    def blamed_stage(self) -> str | None:
        """Stage with the largest overrun when the turn missed the budget.

        Allocations never sum to more than the total, so a missed budget always
        has at least one stage over its allocation.
        """
        if self.within_budget or not self.offenders:
            return None
        return self.offenders[0][0]


@dataclass(frozen=True)
class LatencyBudget:
    """Voice-to-voice budget split into per-stage allocations."""

    total_ms: float = 800.0
    stage_ms: Mapping[str, float] = field(default_factory=lambda: dict(DEFAULT_STAGE_BUDGET_MS))

    def __post_init__(self) -> None:
        unknown = set(self.stage_ms) - set(STAGES)
        if unknown:
            raise ValueError(f"unknown stages in budget: {sorted(unknown)}")
        missing = set(STAGES) - set(self.stage_ms)
        if missing:
            raise ValueError(f"budget is missing stages: {sorted(missing)}")
        allocated = sum(self.stage_ms.values())
        if allocated > self.total_ms + 1e-9:
            raise ValueError(f"stage allocations ({allocated:.0f} ms) exceed total ({self.total_ms:.0f} ms)")

    def check(self, stages: Mapping[str, float]) -> BudgetVerdict:
        total = sum(stages[s] for s in STAGES)
        over = [(s, stages[s] - self.stage_ms[s]) for s in STAGES if stages[s] > self.stage_ms[s] + _EPS_MS]
        over.sort(key=lambda item: item[1], reverse=True)
        return BudgetVerdict(
            total_ms=total,
            within_budget=total <= self.total_ms + _EPS_MS,
            over_by_ms=max(0.0, total - self.total_ms),
            offenders=tuple(over),
        )


@dataclass(frozen=True)
class StageStats:
    p50: float
    p95: float
    max: float
    mean: float
    budget_ms: float | None = None
    over_budget: int = 0

    @classmethod
    def of(cls, values: Sequence[float], budget_ms: float | None = None) -> StageStats:
        over = sum(v > budget_ms + _EPS_MS for v in values) if budget_ms is not None else 0
        return cls(
            p50=percentile(values, 50),
            p95=percentile(values, 95),
            max=max(values),
            mean=sum(values) / len(values),
            budget_ms=budget_ms,
            over_budget=over,
        )


@dataclass(frozen=True)
class LatencyReport:
    n_turns: int
    n_measured: int
    n_interrupted: int
    stages: Mapping[str, StageStats]
    cumulative: Mapping[str, StageStats]
    total: StageStats | None
    within_budget_rate: float
    blame_counts: Mapping[str, int]
    budget_total_ms: float

    @classmethod
    def from_turns(cls, turns: Iterable[TurnTimeline], budget: LatencyBudget | None = None) -> LatencyReport:
        budget = budget or LatencyBudget()
        turns = list(turns)
        measured = [t for t in turns if t.stage_ms() is not None]
        per_stage = {s: [t.stage_ms()[s] for t in measured] for s in STAGES}  # type: ignore[index]
        cum_keys = ("to_stt_final", "to_llm_first_token", "to_first_audio")
        per_cum = {k: [t.cumulative_ms()[k] for t in measured] for k in cum_keys}  # type: ignore[index]
        verdicts = [budget.check(t.stage_ms()) for t in measured]  # type: ignore[arg-type]
        blame = Counter(v.blamed_stage for v in verdicts if not v.within_budget)
        return cls(
            n_turns=len(turns),
            n_measured=len(measured),
            n_interrupted=sum(t.interrupted for t in turns),
            stages={s: StageStats.of(v, budget.stage_ms[s]) for s, v in per_stage.items() if v},
            cumulative={k: StageStats.of(v) for k, v in per_cum.items() if v},
            total=StageStats.of([v.total_ms for v in verdicts], budget.total_ms) if verdicts else None,
            within_budget_rate=(sum(v.within_budget for v in verdicts) / len(verdicts)) if verdicts else 0.0,
            blame_counts=dict(blame.most_common()),
            budget_total_ms=budget.total_ms,
        )

    def to_dict(self) -> dict:
        return {
            "n_turns": self.n_turns,
            "n_measured": self.n_measured,
            "n_interrupted": self.n_interrupted,
            "stages": {k: asdict(v) for k, v in self.stages.items()},
            "cumulative": {k: asdict(v) for k, v in self.cumulative.items()},
            "total": asdict(self.total) if self.total else None,
            "within_budget_rate": self.within_budget_rate,
            "blame_counts": dict(self.blame_counts),
            "budget_total_ms": self.budget_total_ms,
        }

    def render(self) -> str:
        lines = [
            f"turns: {self.n_turns}  measured: {self.n_measured}  interrupted (barge-in): {self.n_interrupted}",
            "",
            f"{'stage':<12} {'span':<28} {'budget':>7} {'p50':>7} {'p95':>7} {'max':>7} {'>budget':>8}",
        ]
        for s in STAGES:
            st = self.stages.get(s)
            if st is None:
                continue
            lines.append(
                f"{s:<12} {STAGE_LABELS[s]:<28} {st.budget_ms:>7.0f} {st.p50:>7.0f} {st.p95:>7.0f} "
                f"{st.max:>7.0f} {st.over_budget:>8d}"
            )
        if self.total is not None:
            t = self.total
            lines.append(
                f"{'TOTAL':<12} {'speech end -> 1st audio':<28} {self.budget_total_ms:>7.0f} {t.p50:>7.0f} "
                f"{t.p95:>7.0f} {t.max:>7.0f} {t.over_budget:>8d}"
            )
            lines.append("")
            lines.append(
                f"within {self.budget_total_ms:.0f} ms budget: {100 * self.within_budget_rate:.1f}% of measured turns"
            )
            if self.blame_counts:
                blamed = ", ".join(f"{k}={v}" for k, v in self.blame_counts.items())
                lines.append(f"budget misses blamed on: {blamed}")
        else:
            lines.append("no turn produced audio; nothing to report")
        return "\n".join(lines)
