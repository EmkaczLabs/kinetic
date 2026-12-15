"""Per-hand gesture confidence, hysteresis, conflict resolution and lifecycle events."""

from __future__ import annotations

import math
from collections import defaultdict, deque
from dataclasses import dataclass
from typing import Literal

import numpy as np

from .gestures import Config, Pose

EventKind = Literal["start", "update", "end", "trigger"]


@dataclass(frozen=True)
class GestureRule:
    name: str
    priority: int = 0
    activate_at: float = 0.75
    release_below: float = 0.45
    min_hold: float = 0.0
    cooldown: float = 0.0

    def __post_init__(self) -> None:
        if not 0 <= self.release_below <= self.activate_at <= 1:
            raise ValueError("gesture thresholds must satisfy 0 <= release <= activate <= 1")
        if self.min_hold < 0 or self.cooldown < 0:
            raise ValueError("gesture hold and cooldown must be non-negative")


@dataclass(frozen=True)
class GestureEvent:
    hand_id: str
    gesture: str
    kind: EventKind
    confidence: float
    timestamp: float
    activation_latency: float = 0.0


DEFAULT_RULES = (
    GestureRule("fist", priority=100, min_hold=0.05),
    GestureRule("pinch_index", priority=90),
    GestureRule("pinch_middle", priority=85),
    GestureRule("thumbs_up", priority=80),
    GestureRule("thumbs_down", priority=80),
    GestureRule("peace_sign", priority=70),
    GestureRule("middle_finger", priority=70),
    GestureRule("pointing", priority=60),
    GestureRule("swipe_left", priority=50, cooldown=0.5),
    GestureRule("swipe_right", priority=50, cooldown=0.5),
    GestureRule("swipe_up", priority=50, cooldown=0.5),
    GestureRule("swipe_down", priority=50, cooldown=0.5),
    GestureRule("open_palm", priority=10),
)


class GestureEngine:
    """Apply configurable per-hand thresholds and emit start/update/end/trigger."""

    def __init__(self, rules: tuple[GestureRule, ...] = DEFAULT_RULES):
        if len({rule.name for rule in rules}) != len(rules):
            raise ValueError("gesture rule names must be unique")
        self.rules = {rule.name: rule for rule in rules}
        self._active: dict[str, str] = {}
        self._pending_since: dict[tuple[str, str], float] = {}
        self._last_trigger: dict[tuple[str, str], float] = {}

    def update(self, hand_id: str, confidence: dict[str, float], t: float) -> list[GestureEvent]:
        candidates: list[tuple[GestureRule, float]] = []
        for name, rule in self.rules.items():
            value = min(1.0, max(0.0, confidence.get(name, 0.0)))
            key = (hand_id, name)
            active = self._active.get(hand_id) == name
            if active:
                if value < rule.release_below:
                    self._pending_since.pop(key, None)
                else:
                    candidates.append((rule, value))
                continue
            if value >= rule.activate_at:
                since = self._pending_since.setdefault(key, t)
                if t - since >= rule.min_hold:
                    candidates.append((rule, value))
            elif value < rule.release_below:
                self._pending_since.pop(key, None)

        winner = max(candidates, key=lambda item: (item[0].priority, item[1])) if candidates else None
        desired = winner[0].name if winner else None
        previous = self._active.get(hand_id)
        events: list[GestureEvent] = []
        if previous != desired:
            if previous is not None:
                old_confidence = min(1.0, max(0.0, confidence.get(previous, 0.0)))
                events.append(GestureEvent(hand_id, previous, "end", old_confidence, t))
                self._active.pop(hand_id, None)
            if winner is not None:
                rule, value = winner
                desired = rule.name
                self._active[hand_id] = desired
                trigger_key = (hand_id, desired)
                activation_latency = max(0.0, t - self._pending_since.pop(trigger_key, t))
                events.append(GestureEvent(hand_id, desired, "start", value, t, activation_latency))
                if t - self._last_trigger.get(trigger_key, -math.inf) >= rule.cooldown:
                    events.append(GestureEvent(hand_id, desired, "trigger", value, t, activation_latency))
                    self._last_trigger[trigger_key] = t
        elif winner is not None and desired is not None:
            events.append(GestureEvent(hand_id, desired, "update", winner[1], t))
        return events

    def lose_hand(self, hand_id: str, t: float) -> list[GestureEvent]:
        active = self._active.pop(hand_id, None)
        self._pending_since = {key: value for key, value in self._pending_since.items() if key[0] != hand_id}
        if active is None:
            return []
        return [GestureEvent(hand_id, active, "end", 0.0, t)]

    def lose_all(self, t: float) -> list[GestureEvent]:
        events: list[GestureEvent] = []
        for hand_id in list(self._active):
            events.extend(self.lose_hand(hand_id, t))
        self._pending_since.clear()
        return events


def gesture_confidences(pose: Pose, config: Config | None = None) -> dict[str, float]:
    """Return deterministic pose confidences; temporal swipes are added by the recognizer."""
    up = pose.up
    fingers = ("index", "middle", "ring", "pinky")
    count = sum(bool(up.get(name, False)) for name in fingers)
    palm_confidence = count / 4.0
    thumb_extended = np.linalg.norm(pose.pts[4] - pose.pts[0]) > np.linalg.norm(pose.pts[2] - pose.pts[0]) * 1.2
    thumb_y = float(pose.pts[4, 1] - pose.pts[0, 1])
    config = config or Config()
    pinch_span = max(config.pinch_off - config.pinch_on, 1e-6)
    pinch_index = min(1.0, max(0.0, (config.pinch_off - pose.pinch_index) / pinch_span))
    pinch_middle = min(1.0, max(0.0, (config.pinch_off - pose.pinch_middle) / pinch_span))
    pointing = bool(up.get("index")) and not any(bool(up.get(name)) for name in ("middle", "ring", "pinky"))
    middle_finger = bool(up.get("middle")) and not any(bool(up.get(name)) for name in ("index", "ring", "pinky"))
    other_fingers_down = not any(bool(up.get(name)) for name in fingers)
    return {
        "open_palm": palm_confidence,
        "fist": 1.0 - palm_confidence if other_fingers_down else 0.0,
        "pinch_index": pinch_index,
        "pinch_middle": pinch_middle,
        "peace_sign": 1.0 if pose.two_fingers else 0.0,
        "pointing": 1.0 if pointing else 0.0,
        "middle_finger": 1.0 if middle_finger else 0.0,
        "thumbs_up": 1.0 if thumb_extended and thumb_y < -0.15 and other_fingers_down else 0.0,
        "thumbs_down": 1.0 if thumb_extended and thumb_y > 0.15 and other_fingers_down else 0.0,
    }


class GestureRecognizer:
    """Classify poses and detect bounded directional swipes independently per hand."""

    def __init__(self, engine: GestureEngine | None = None, config: Config | None = None):
        self.engine = engine or GestureEngine()
        self.config = config or Config()
        self._history: dict[str, deque[tuple[float, np.ndarray]]] = defaultdict(deque)
        self._swipe_cooldown: dict[str, float] = {}

    def update(self, hand_id: str, pose: Pose, t: float) -> list[GestureEvent]:
        evidence = gesture_confidences(pose, self.config)
        history = self._history[hand_id]
        palm = pose.palm.copy()
        history.append((t, palm))
        while history and t - history[0][0] > 0.4:
            history.popleft()
        if len(history) >= 3 and t - self._swipe_cooldown.get(hand_id, -math.inf) >= 0.5:
            displacement = history[-1][1] - history[0][1]
            duration = max(1e-3, history[-1][0] - history[0][0])
            distance = float(np.linalg.norm(displacement))
            if duration <= 0.4 and distance >= 0.25 and distance / duration >= 0.8:
                direction = "right" if abs(displacement[0]) > abs(displacement[1]) and displacement[0] > 0 else None
                if abs(displacement[0]) > abs(displacement[1]) and displacement[0] < 0:
                    direction = "left"
                elif abs(displacement[1]) >= abs(displacement[0]):
                    direction = "down" if displacement[1] > 0 else "up"
                if direction:
                    evidence[f"swipe_{direction}"] = min(1.0, distance / 0.35)
                    self._swipe_cooldown[hand_id] = t
                    history.clear()
        return self.engine.update(hand_id, evidence, t)

    def lose_hand(self, hand_id: str, t: float) -> list[GestureEvent]:
        self._history.pop(hand_id, None)
        self._swipe_cooldown.pop(hand_id, None)
        return self.engine.lose_hand(hand_id, t)

    def lose_all(self, t: float) -> list[GestureEvent]:
        self._history.clear()
        self._swipe_cooldown.clear()
        return self.engine.lose_all(t)
