import numpy as np
from evdev import ecodes as e

from kinetic.gestures import Config, Controller, Pose
from kinetic.vmouse import VirtualMouse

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
    seq = [0.6, 0.25, 0.25, 0.25, 0.25, 0.3, 0.35, 0.45, 0.6]
    run(ctl, [pose(0.5, 0.5, pi=v) for v in seq])
    assert m.events == [(e.BTN_LEFT, True), (e.BTN_LEFT, False)]


def test_single_frame_pinch_does_not_click_and_loss_releases_held_button():
    m = FakeMouse()
    ctl = Controller(m, Config())
    run(ctl, [pose(0.5, 0.5, pi=0.2), pose(0.5, 0.5, pi=0.6)])
    assert m.events == []
    run(ctl, [pose(0.5, 0.5, pi=0.2)] * 5, t=1.0)
    assert m.events == [(e.BTN_LEFT, True)]
    ctl.lost()
    assert m.events[-1] == ("release_all",)


def test_stationary_pinch_does_not_move_cursor_during_click():
    m = FakeMouse()
    ctl = Controller(m, Config())
    run(ctl, [pose(0.5, 0.5, pi=0.2)] * 8)
    assert m.events[0] == (e.BTN_LEFT, True)
    assert m.dx == 0 and m.dy == 0


def test_virtual_mouse_close_releases_held_buttons_even_when_closing():
    class FakeUInput:
        def __init__(self):
            self.events = []
            self.closed = False

        def write(self, event_type, code, value):
            self.events.append((event_type, code, value))

        def syn(self):
            pass

        def close(self):
            self.closed = True

    mouse = VirtualMouse.__new__(VirtualMouse)
    mouse.ui = FakeUInput()
    mouse.held = {e.BTN_LEFT, e.BTN_RIGHT}
    mouse._wheel_acc = 0
    mouse.close()
    assert [event[2] for event in mouse.ui.events] == [0, 0]
    assert mouse.ui.closed


def test_two_fingers_scroll_up():
    m = FakeMouse()
    ctl = Controller(m, Config())
    run(ctl, [pose(0.5, 0.6 - i * 0.005, TWO) for i in range(30)])
    assert m.wheel > 120 and m.dx == 0 and m.dy == 0


def test_sudden_landmark_outlier_has_bounded_cursor_motion():
    m = FakeMouse()
    ctl = Controller(m, Config(max_hand_speed=3.0))
    run(ctl, [pose(0.5, 0.5), pose(0.9, 0.5)], dt=1 / 60)
    assert 0 < m.dx < 600


def test_deadzone_suppresses_small_stationary_jitter():
    m = FakeMouse()
    ctl = Controller(m, Config(deadzone=0.02, smoothing="raw"))
    run(ctl, [pose(0.5 + (i % 2) * 0.005, 0.5) for i in range(20)])
    assert m.dx == 0


def test_control_region_clamps_motion_outside_selected_bounds():
    m = FakeMouse()
    ctl = Controller(m, Config(smoothing="raw", control_region=(0.25, 0.25, 0.75, 0.75)))
    run(ctl, [pose(0.9, 0.5), pose(0.95, 0.5)])
    assert m.dx == 0


def test_tracking_reacquisition_reanchors_without_a_cursor_jump():
    m = FakeMouse()
    ctl = Controller(m, Config(smoothing="raw"))
    t = run(ctl, [pose(0.4, 0.5), pose(0.41, 0.5)])
    before_loss = m.dx
    ctl.lost()
    ctl.update(pose(0.95, 0.5), t + 0.1)
    assert m.dx == before_loss


def test_subpixel_relative_motion_accumulates_until_a_whole_pixel():
    m = FakeMouse()
    ctl = Controller(m, Config(smoothing="raw", accel=0.0, sensitivity=1800.0))
    run(ctl, [pose(0.5 + i * 0.0001, 0.5) for i in range(12)])
    assert m.dx == 1
