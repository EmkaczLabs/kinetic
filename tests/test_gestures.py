import numpy as np
from evdev import ecodes as e

from gesture_mouse.gestures import Config, Controller, Pose

OPEN = {"index": True, "middle": True, "ring": True, "pinky": True}
FIST = dict.fromkeys(OPEN, False)
TWO = {"index": True, "middle": True, "ring": False, "pinky": False}


class FakeMouse:
    def __init__(self):
        self.dx = self.dy = self.wheel = 0
        self.events = []

    def move(self, dx, dy):
        self.dx += dx
        self.dy += dy

    def scroll(self, hires):
        self.wheel += hires

    def button(self, btn, down):
        self.events.append((btn, down))

    def release_all(self):
        self.events.append(("release_all",))


def pose(x, y, up=OPEN, pi=1.0, pm=1.0):
    pts = np.zeros((21, 2))
    pts[[0, 5, 9, 13, 17]] = (x, y)
    return Pose(pts, up, pi, pm)


def run(ctl, poses, t=0.0, dt=1 / 60):
    for p in poses:
        t += dt
        ctl.update(p, t)
    return t


def test_moving_hand_right_moves_cursor_right():
    m = FakeMouse()
    ctl = Controller(m, Config())
    run(ctl, [pose(0.5 + i * 0.005, 0.5) for i in range(30)])
    assert m.dx > 50 and abs(m.dy) < 5


def test_fist_is_clutch_and_long_fist_toggles():
    m = FakeMouse()
    toggles = []
    ctl = Controller(m, Config(), on_toggle=toggles.append)
    run(ctl, [pose(0.5 + i * 0.01, 0.5, FIST) for i in range(60)])
    assert m.dx == 0 and toggles == []
    run(ctl, [pose(0.5, 0.5, FIST) for _ in range(90)], t=1.0)
    assert toggles == [False] and not ctl.enabled
    run(ctl, [pose(0.5 + i * 0.01, 0.5) for i in range(30)], t=3.0)
    assert m.dx == 0


def test_pinch_hysteresis_single_click():
    m = FakeMouse()
    ctl = Controller(m, Config())
    seq = [0.6, 0.3, 0.25, 0.3, 0.35, 0.3, 0.45, 0.6]
    run(ctl, [pose(0.5, 0.5, pi=v) for v in seq])
    assert m.events == [(e.BTN_LEFT, True), (e.BTN_LEFT, False)]


def test_two_fingers_scroll_up():
    m = FakeMouse()
    ctl = Controller(m, Config())
    run(ctl, [pose(0.5, 0.6 - i * 0.005, TWO) for i in range(30)])
    assert m.wheel > 120 and m.dx == 0 and m.dy == 0
