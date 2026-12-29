"""Streaming VAD -> STT -> LLM -> TTS voice agent with per-stage latency budgets."""

from .latency import LatencyBudget, LatencyReport, TurnTimeline
from .pipeline import AgentConfig, AgentEvent, PacedSink, ResponseMode, VoiceAgent

__version__ = "0.1.0"

__all__ = [
    "AgentConfig",
    "AgentEvent",
    "LatencyBudget",
    "LatencyReport",
    "PacedSink",
    "ResponseMode",
    "TurnTimeline",
    "VoiceAgent",
]
