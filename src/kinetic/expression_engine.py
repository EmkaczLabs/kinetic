"""Temporal local expression classification with explicit modality selection."""

from __future__ import annotations

from collections import defaultdict, deque
from dataclasses import dataclass
from enum import StrEnum

from .auxiliary import FaceSignals


class LaughterMode(StrEnum):
    CAMERA_ONLY = "camera_only"
    AUDIO_ONLY = "audio_only"
    CAMERA_AND_AUDIO = "camera_and_audio"


@dataclass(frozen=True)
class ExpressionEvent:
    name: str
    active: bool
    confidence: float
    timestamp: float
    source: str
    activation_latency_ms: float = 0.0


@dataclass(frozen=True)
class ExpressionThreshold:
    activate: float = 0.7
    release: float = 0.45
    minimum_duration: float = 0.12
    cooldown: float = 0.6

    def __post_init__(self) -> None:
        if not 0 <= self.release < self.activate <= 1:
            raise ValueError("expression thresholds require 0 <= release < activate <= 1")
        if self.minimum_duration < 0 or self.cooldown < 0:
            raise ValueError("expression timing values cannot be negative")


class ExpressionEngine:
    """Debounce expression scores and fuse audio without stalling visual events.

    In combined laughter mode, a camera-qualified event is emitted immediately;
    audio classification updates confidence concurrently and remains available to
    rules that explicitly require both modalities. The camera event is never held
    waiting for an audio callback.
    """

    def __init__(self, thresholds: dict[str, ExpressionThreshold] | None = None):
        self.thresholds = defaultdict(ExpressionThreshold)
        if thresholds:
            self.thresholds.update(thresholds)
        self._scores: dict[str, float] = {}
        self._candidate_since: dict[str, float] = {}
        self._active: dict[str, bool] = defaultdict(bool)
        self._last_event: dict[str, float] = defaultdict(lambda: -1e9)
        self._camera_history: deque[tuple[float, float]] = deque()
        self._audio_history: deque[tuple[float, float]] = deque()
        self.laughter_mode = LaughterMode.CAMERA_ONLY

    @property
    def scores(self) -> dict[str, float]:
        return dict(self._scores)

    def set_laughter_mode(self, mode: LaughterMode | str) -> None:
        self.laughter_mode = LaughterMode(mode)
        self._active["laughter"] = False
        self._candidate_since.pop("laughter", None)

    def update_camera(self, signals: FaceSignals, timestamp: float) -> list[ExpressionEvent]:
        scores = dict(signals.blendshapes)
        scores.update({
            "smile": signals.smile_blendshape,
            "laughter": signals.experimental_laughter_score,
            "mouth_open": signals.mouth_openness,
            "surprise": signals.surprise,
            "raised_eyebrows": signals.eyebrow_raise,
            "left_wink": float(signals.left_wink),
            "right_wink": float(signals.right_wink),
            "eyes_closed": signals.eyes_closed,
            "frown": signals.frown,
            "cheek_puff": signals.cheek_puff,
            "head_shake": float(signals.head_shake),
            "head_nod": float(signals.head_nod),
        })
        self._camera_history.append((timestamp, scores.get("laughter", 0.0)))
        self._trim(timestamp)
        if self.laughter_mode == LaughterMode.AUDIO_ONLY:
            scores.pop("laughter", None)
        elif self.laughter_mode == LaughterMode.CAMERA_AND_AUDIO:
            scores["laughter"] = max(scores.get("laughter", 0.0), self._camera_temporal_score())
        return self._update(scores, timestamp, "camera")

    def update_audio(self, laughter_score: float, timestamp: float) -> list[ExpressionEvent]:
        score = min(1.0, max(0.0, float(laughter_score)))
        self._audio_history.append((timestamp, score))
        self._trim(timestamp)
        if self.laughter_mode == LaughterMode.CAMERA_ONLY:
            return []
        if self.laughter_mode == LaughterMode.AUDIO_ONLY:
            return self._update({"laughter": score}, timestamp, "audio")
        camera = self._camera_temporal_score()
        fused = min(1.0, max(score, camera, min(score, camera) * 1.25))
        self._scores["laughter_audio"] = score
        self._scores["laughter_camera"] = camera
        self._scores["laughter_combined"] = fused
        return self._update({"laughter_audio": score, "laughter_combined": fused}, timestamp, "camera+audio")

    def _camera_temporal_score(self) -> float:
        if len(self._camera_history) < 2:
            return self._camera_history[-1][1] if self._camera_history else 0.0
        values = [value for _, value in self._camera_history]
        return min(1.0, max(values[-3:], default=0.0) * 0.7 + min(0.3, max(values) - min(values)))

    def _trim(self, timestamp: float) -> None:
        while self._camera_history and timestamp - self._camera_history[0][0] > 1.2:
            self._camera_history.popleft()
        while self._audio_history and timestamp - self._audio_history[0][0] > 1.2:
            self._audio_history.popleft()

    def _update(self, scores: dict[str, float], timestamp: float, source: str) -> list[ExpressionEvent]:
        events: list[ExpressionEvent] = []
        for name, raw_score in scores.items():
            score = min(1.0, max(0.0, float(raw_score)))
            self._scores[name] = score
            threshold = self.thresholds[name]
            if self._active[name]:
                if score < threshold.release:
                    self._active[name] = False
                    events.append(ExpressionEvent(name, False, score, timestamp, source))
                continue
            if score < threshold.activate:
                self._candidate_since.pop(name, None)
                continue
            since = self._candidate_since.setdefault(name, timestamp)
            if timestamp - since < threshold.minimum_duration:
                continue
            if timestamp - self._last_event[name] < threshold.cooldown:
                continue
            self._active[name] = True
            self._last_event[name] = timestamp
            events.append(ExpressionEvent(
                name, True, score, timestamp, source,
                activation_latency_ms=max(0.0, timestamp - since) * 1000,
            ))
        return events
