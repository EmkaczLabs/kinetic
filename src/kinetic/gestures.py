"""Hand pose classification and the gesture -> mouse state machine.

Gestures:
  open hand / pointing    move the cursor (palm centre drives it, like a mouse)
  thumb + index pinch     left button (hold = drag)
  thumb + middle pinch    right button
  index + middle up       scroll (move hand up/down)
  fist                    clutch: cursor stops, reposition the hand
  fist held HOLD_TOGGLE s toggle control on/off
"""

from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Protocol

import numpy as np
from evdev import ecodes as e

from .filters import BoundedPredictor, make_filter


class Mouse(Protocol):
    def move(self, dx: int, dy: int) -> None: ...
    def scroll(self, hires: int) -> None: ...
    def button(self, btn: int, down: bool) -> None: ...
    def release_all(self) -> None: ...

WRIST, THUMB_TIP = 0, 4
# (tip, pip) per finger
INDEX, MIDDLE, RING, PINKY = (8, 6), (12, 10), (16, 14), (20, 18)
PALM = [0, 5, 9, 13, 17]


@dataclass
class Config:
    sensitivity: float = 1800.0   # pixels per full frame width at slow speed
    accel: float = 1.5            # extra gain per frame-width/s of hand speed
    scroll_speed: float = 2400.0  # hi-res wheel units per frame height
    pinch_on: float = 0.28        # pinch distance / hand size to press
    pinch_off: float = 0.40       # ... to release (hysteresis)
    pinch_hold: float = 0.05      # minimum stable pinch time before pressing
    pinch_cooldown: float = 0.15  # minimum time between pinch activations
    extend_ratio: float = 1.15    # finger counts as up when tip is this much farther from wrist than pip
    settle: float = 0.12          # seconds without movement after a button change (no click jitter)
    hold_toggle: float = 2.0      # fist hold time to toggle control
    min_cutoff: float = 1.5       # One Euro filter params, see filters.py
    beta: float = 5.0
    smoothing: str = "one-euro"
    deadzone: float = 0.0         # frame-height units; zero preserves the old mapping
    max_hand_speed: float = 3.0   # frame-height units per second; bounds landmark outliers
    prediction_ms: float = 0.0    # optional bounded constant-velocity lead
    prediction_max_displacement: float = 0.04
    control_region: tuple[float, float, float, float] = (0.0, 0.0, 1.0, 1.0)


PRESETS: dict[str, dict[str, float | str]] = {
    "precision": {
        "sensitivity": 1500.0, "accel": 0.7, "min_cutoff": 1.0, "beta": 3.0,
        "deadzone": 0.001, "smoothing": "one-euro",
    },
    "balanced": {
        "sensitivity": 1800.0, "accel": 1.5, "min_cutoff": 1.5, "beta": 5.0,
        "deadzone": 0.0, "smoothing": "one-euro",
    },
    "responsive": {
        "sensitivity": 1800.0, "accel": 1.0, "min_cutoff": 8.0, "beta": 6.0,
        "deadzone": 0.0, "smoothing": "ema",
    },
    "raw": {
        "sensitivity": 1800.0, "accel": 0.0, "min_cutoff": 1.5, "beta": 5.0,
        "deadzone": 0.0, "smoothing": "raw",
    },
}


def apply_preset(cfg: Config, name: str) -> None:
    if name == "custom":
        return
    try:
        values = PRESETS[name]
    except KeyError as exc:
        raise ValueError(f"Unknown cursor preset: {name}") from exc
    for key, value in values.items():
        setattr(cfg, key, value)


@dataclass
class Pose:
    pts: np.ndarray               # (21, 2) in frame-height units (x scaled by aspect)
    up: dict[str, bool]
    pinch_index: float            # thumb-index distance / hand size
    pinch_middle: float
    aspect: float = 1.0

    @property
    def palm(self) -> np.ndarray:
        return self.pts[PALM].mean(axis=0)

    @property
    def fist(self) -> bool:
        return not any(self.up.values())

    @property
    def two_fingers(self) -> bool:
        u = self.up
        return u["index"] and u["middle"] and not u["ring"] and not u["pinky"]


def analyse(landmarks, aspect: float, cfg: Config) -> Pose:
    pts = np.array([(lm.x * aspect, lm.y) for lm in landmarks], dtype=np.float64)
    wrist = pts[WRIST]
    size = np.linalg.norm(pts[9] - wrist) or 1e-6  # wrist -> middle knuckle

    def d(a: int, b: int) -> float:
        return float(np.linalg.norm(pts[a] - pts[b]))

    up = {
        name: d(tip, WRIST) > d(pip, WRIST) * cfg.extend_ratio
        for name, (tip, pip) in (("index", INDEX), ("middle", MIDDLE), ("ring", RING), ("pinky", PINKY))
    }
    return Pose(pts, up, d(THUMB_TIP, INDEX[0]) / size, d(THUMB_TIP, MIDDLE[0]) / size, aspect)


@dataclass
class Controller:
    mouse: Mouse
    cfg: Config = field(default_factory=Config)
    enabled: bool = True
    on_toggle: Callable[[bool], None] | None = None

    def __post_init__(self):
        self.fx = make_filter(self.cfg.smoothing, self.cfg.min_cutoff, self.cfg.beta)
        self.fy = make_filter(self.cfg.smoothing, self.cfg.min_cutoff, self.cfg.beta)
        self.predictor = BoundedPredictor(
            self.cfg.prediction_ms / 1000, self.cfg.prediction_max_displacement
        )
        self.mode = "none"
        self.prev: np.ndarray | None = None
        self.last_raw: np.ndarray | None = None
        self.raw_position: np.ndarray | None = None
        self.filtered_position: np.ndarray | None = None
        self.cursor_update_count = 0
        self.cursor_update_timestamps: list[float] = []
        self.rem = np.zeros(2)     # sub-pixel remainder
        self.scroll_rem = 0.0
        self.left = self.right = False
        self.settle_until = 0.0
        self.pinch_candidate: int | None = None
        self.pinch_candidate_since = 0.0
        self.pinch_cooldown_until = 0.0
        self.fist_since: float | None = None
        self.toggled_this_fist = False

    def _reanchor(self) -> None:
        self.prev = None
        self.fx.reset()
        self.fy.reset()
        self.predictor.reset()
        self.last_raw = None
        self.raw_position = None
        self.filtered_position = None

    def set_smoothing(self, algorithm: str) -> None:
        if algorithm not in ("raw", "one-euro", "ema", "kalman"):
            raise ValueError(f"Unsupported smoothing algorithm: {algorithm}")
        self.cfg.smoothing = algorithm
        self.fx = make_filter(algorithm, self.cfg.min_cutoff, self.cfg.beta)
        self.fy = make_filter(algorithm, self.cfg.min_cutoff, self.cfg.beta)
        self._reanchor()

    def _set_button(self, btn: int, down: bool, t: float) -> None:
        self.mouse.button(btn, down)
        self.settle_until = t + self.cfg.settle

    def lost(self) -> None:
        """Hand left the frame: release everything."""
        self.mouse.release_all()
        self.left = self.right = False
        self.mode = "none"
        self.fist_since = None
        self.pinch_candidate = None
        self._reanchor()

    def update(self, pose: Pose, t: float) -> str:
        cfg = self.cfg

        # fist: clutch, and long hold toggles control
        if pose.fist:
            if self.fist_since is None:
                self.fist_since, self.toggled_this_fist = t, False
            elif not self.toggled_this_fist and t - self.fist_since >= cfg.hold_toggle:
                self.enabled = not self.enabled
                self.toggled_this_fist = True
                if self.on_toggle:
                    self.on_toggle(self.enabled)
        else:
            self.fist_since = None

        if not self.enabled:
            if self.left or self.right:
                self.lost()
            self.mode = "off"
            return self.mode

        if pose.fist:
            if self.left or self.right:
                self.mouse.release_all()
                self.left = self.right = False
            self.pinch_candidate = None
            self.mode = "clutch"
            self._reanchor()
            return self.mode

        # Pinch presses require a stable hold; release retains distance hysteresis.
        candidate = None
        if self.left:
            if pose.pinch_index > cfg.pinch_off:
                self.left = False
                self._set_button(e.BTN_LEFT, False, t)
                self.pinch_cooldown_until = t + cfg.pinch_cooldown
        elif self.right:
            if pose.pinch_middle > cfg.pinch_off:
                self.right = False
                self._set_button(e.BTN_RIGHT, False, t)
                self.pinch_cooldown_until = t + cfg.pinch_cooldown
        elif t >= self.pinch_cooldown_until:
            if pose.pinch_index < cfg.pinch_on:
                candidate = e.BTN_LEFT
            elif pose.pinch_middle < cfg.pinch_on:
                candidate = e.BTN_RIGHT
            if candidate != self.pinch_candidate:
                self.pinch_candidate = candidate
                self.pinch_candidate_since = t
            if candidate is not None and t - self.pinch_candidate_since + 1e-9 >= cfg.pinch_hold:
                self.mouse.button(candidate, True)
                self.left = candidate == e.BTN_LEFT
                self.right = candidate == e.BTN_RIGHT
                self.settle_until = t + cfg.settle
                self.pinch_candidate = None
        else:
            self.pinch_candidate = None

        mode = "scroll" if pose.two_fingers and not (self.left or self.right) else "move"
        if mode != self.mode:
            self._reanchor()
            self.mode = mode

        x, y = pose.palm
        left, top, right, bottom = cfg.control_region
        if not (0 <= left < right <= 1 and 0 <= top < bottom <= 1):
            raise ValueError("control region must be normalized as left, top, right, bottom")
        aspect = max(pose.aspect, 1e-6)
        x_fraction = min(right, max(left, x / aspect))
        y_fraction = min(bottom, max(top, y))
        x = (x_fraction - left) / (right - left) * aspect
        y = (y_fraction - top) / (bottom - top)
        raw = np.array([x, y], dtype=np.float64)
        if self.last_raw is not None:
            raw_dt = max(t - self.last_raw_t, 1e-3)
            raw_delta = raw - self.last_raw
            max_delta = max(0.0, cfg.max_hand_speed) * raw_dt
            distance = float(np.linalg.norm(raw_delta))
            if distance > max_delta and distance > 0:
                raw = self.last_raw + raw_delta * (max_delta / distance)
        self.last_raw = raw
        self.last_raw_t = t
        self.raw_position = raw.copy()
        filtered = np.array([self.fx(raw[0], t), self.fy(raw[1], t)])
        self.filtered_position = filtered.copy()
        predicted = self.predictor(filtered[0], filtered[1], t)
        pos = np.array(predicted)
        if self.prev is None:
            self.prev, self.prev_t = pos, t
            return self.mode
        delta = pos - self.prev
        dt = max(t - self.prev_t, 1e-3)
        self.prev, self.prev_t = pos, t

        if t < self.settle_until:
            return self.mode

        if float(np.linalg.norm(delta)) <= max(0.0, cfg.deadzone):
            return self.mode

        if mode == "scroll":
            self.scroll_rem += -delta[1] * cfg.scroll_speed  # hand up = scroll up
            step = int(self.scroll_rem)
            self.scroll_rem -= step
            self.mouse.scroll(step)
        else:
            speed = float(np.linalg.norm(delta)) / dt
            px = delta * cfg.sensitivity * (1.0 + cfg.accel * speed) + self.rem
            step = np.trunc(px)
            self.rem = px - step
            self.mouse.move(int(step[0]), int(step[1]))
            if step[0] or step[1]:
                self.cursor_update_count += 1
                self.cursor_update_timestamps.append(t)
                if len(self.cursor_update_timestamps) > 1024:
                    del self.cursor_update_timestamps[:-1024]
        return self.mode
