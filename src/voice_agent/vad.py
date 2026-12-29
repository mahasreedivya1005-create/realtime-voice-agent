"""Energy-based voice activity detection with start debounce and end hangover."""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from enum import Enum

from .audio import AudioFrame, frame_dbfs


class VadEvent(str, Enum):
    SPEECH_START = "speech_start"
    SPEECH_END = "speech_end"


@dataclass(frozen=True)
class VADConfig:
    threshold_dbfs: float = -35.0
    start_frames: int = 3
    hangover_frames: int = 8
    preroll_frames: int = 6

    def __post_init__(self) -> None:
        if self.start_frames < 1 or self.hangover_frames < 1:
            raise ValueError("start_frames and hangover_frames must be >= 1")
        if self.preroll_frames < self.start_frames:
            raise ValueError("preroll_frames must cover start_frames")


class EnergyVAD:
    """Frame-level speech/silence state machine.

    Speech starts after ``start_frames`` consecutive voiced frames and ends after
    ``hangover_frames`` consecutive unvoiced frames. The hangover is the
    endpointing cost every turn pays before STT can finalise.
    """

    def __init__(self, config: VADConfig | None = None) -> None:
        self.config = config or VADConfig()
        self.in_speech = False
        self._voiced_run = 0
        self._unvoiced_run = 0
        self._preroll: deque[AudioFrame] = deque(maxlen=self.config.preroll_frames)
        self.speech_start: float | None = None
        self.last_voiced_end: float | None = None

    def process(self, frame: AudioFrame) -> VadEvent | None:
        voiced = frame_dbfs(frame.pcm) >= self.config.threshold_dbfs
        self._preroll.append(frame)
        if voiced:
            self.last_voiced_end = frame.t
            self._voiced_run += 1
            self._unvoiced_run = 0
        else:
            self._unvoiced_run += 1
            self._voiced_run = 0

        if not self.in_speech and self._voiced_run >= self.config.start_frames:
            self.in_speech = True
            first = list(self._preroll)[-self.config.start_frames]
            self.speech_start = first.t - first.duration_s
            return VadEvent.SPEECH_START
        if self.in_speech and self._unvoiced_run >= self.config.hangover_frames:
            self.in_speech = False
            return VadEvent.SPEECH_END
        return None

    def preroll(self) -> list[AudioFrame]:
        """Frames buffered before the start decision, so STT hears the onset."""
        return list(self._preroll)
