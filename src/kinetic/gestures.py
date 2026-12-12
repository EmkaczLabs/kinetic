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

from .filters import OneEuro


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
    extend_ratio: float = 1.15    # finger counts as up when tip is this much farther from wrist than pip
    settle: float = 0.12          # seconds without movement after a button change (no click jitter)
    hold_toggle: float = 2.0      # fist hold time to toggle control
    min_cutoff: float = 1.5       # One Euro filter params, see filters.py
    beta: float = 5.0


@dataclass
class Pose:
    pts: np.ndarray               # (21, 2) in frame-height units (x scaled by aspect)
    up: dict[str, bool]
    pinch_index: float            # thumb-index distance / hand size
    pinch_middle: float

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
    return Pose(pts, up, d(THUMB_TIP, INDEX[0]) / size, d(THUMB_TIP, MIDDLE[0]) / size)


@dataclass
class Controller:
    mouse: Mouse
    cfg: Config = field(default_factory=Config)
    enabled: bool = True
    on_toggle: Callable[[bool], None] | None = None

    def __post_init__(self):
        self.fx = OneEuro(self.cfg.min_cutoff, self.cfg.beta)
        self.fy = OneEuro(self.cfg.min_cutoff, self.cfg.beta)
        self.mode = "none"
        self.prev: np.ndarray | None = None
        self.rem = np.zeros(2)     # sub-pixel remainder
        self.scroll_rem = 0.0
        self.left = self.right = False
        self.settle_until = 0.0
        self.fist_since: float | None = None
        self.toggled_this_fist = False

    def _reanchor(self) -> None:
        self.prev = None
        self.fx.reset()
        self.fy.reset()

    def _set_button(self, btn: int, down: bool, t: float) -> None:
        self.mouse.button(btn, down)
        self.settle_until = t + self.cfg.settle

    def lost(self) -> None:
        """Hand left the frame: release everything."""
        self.mouse.release_all()
        self.left = self.right = False
        self.mode = "none"
        self.fist_since = None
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
            self.mode = "clutch"
            self._reanchor()
            return self.mode

        # buttons, with hysteresis; never hold both
        if not self.right:
            pi = pose.pinch_index
            if not self.left and pi < cfg.pinch_on:
                self.left = True
                self._set_button(e.BTN_LEFT, True, t)
            elif self.left and pi > cfg.pinch_off:
                self.left = False
                self._set_button(e.BTN_LEFT, False, t)
        if not self.left:
            pm = pose.pinch_middle
            if not self.right and pm < cfg.pinch_on:
                self.right = True
                self._set_button(e.BTN_RIGHT, True, t)
            elif self.right and pm > cfg.pinch_off:
                self.right = False
                self._set_button(e.BTN_RIGHT, False, t)

        mode = "scroll" if pose.two_fingers and not (self.left or self.right) else "move"
        if mode != self.mode:
            self._reanchor()
            self.mode = mode

        x, y = pose.palm
        pos = np.array([self.fx(x, t), self.fy(y, t)])
        if self.prev is None:
            self.prev, self.prev_t = pos, t
            return self.mode
        delta = pos - self.prev
        dt = max(t - self.prev_t, 1e-3)
        self.prev, self.prev_t = pos, t

        if t < self.settle_until:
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
        return self.mode
