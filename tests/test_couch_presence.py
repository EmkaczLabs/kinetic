import numpy as np

from gesture_mouse.couch import CouchGestures, ModeSwitch
from gesture_mouse.presence import Presence, PresenceConfig


class FakeDesktop:
    def __init__(self, playing=("vlc",), locked=False):
        self.playing = list(playing)
        self.locked = locked
        self.log = []

    def playing_players(self):
        return list(self.playing)

    def pause(self, players):
        self.log.append(("pause", tuple(players)))

    def play(self, players):
        self.log.append(("play", tuple(players)))

    def lock(self):
        self.log.append(("lock",))
        self.locked = True

    def is_locked(self):
        return self.locked


def feed(obj, values, t0, dt=0.2):
    t = t0
    for v in values:
        obj.update(v, t)
        t += dt
    return t


def test_presence_pauses_then_resumes():
    d = FakeDesktop()
    p = Presence(d, PresenceConfig(pause_after=8, lock_after=0))
    t = feed(p, [True] * 5, 0)
    t = feed(p, [False] * 45, t)   # 9 s away
    assert d.log == [("pause", ("vlc",))]
    feed(p, [True], t)
    assert d.log[-1] == ("play", ("vlc",))


def test_short_absence_does_nothing():
    d = FakeDesktop()
    p = Presence(d, PresenceConfig(pause_after=8, lock_after=0))
    feed(p, [True] + [False] * 20 + [True] * 5, 0)
    assert d.log == []


def test_lock_and_resume_only_after_unlock():
    d = FakeDesktop()
    p = Presence(d, PresenceConfig(pause_after=8, lock_after=20))
    t = feed(p, [False] * 110, 0)  # 22 s
    assert ("lock",) in d.log
    t = feed(p, [True] * 10, t)    # back, still locked
    assert d.log[-1] == ("lock",)
    d.locked = False
    feed(p, [True] * 10, t)
    assert d.log[-1] == ("play", ("vlc",))


def test_mode_switch_needs_dwell_and_hysteresis():
    m = ModeSwitch("desk")
    t = feed(m, [0.2] * 5, 0)        # 1 s far: not yet
    assert m.mode == "desk"
    t = feed(m, [0.2] * 5, t)
    assert m.mode == "couch"
    t = feed(m, [0.4] * 20, t)       # between thresholds: stay
    assert m.mode == "couch"
    feed(m, [0.6] * 10, t)
    assert m.mode == "desk"


def run_couch(g, wrists, hand_open=True, scale=0.25, t0=0.0, dt=1 / 30):
    out, t = [], t0
    for wr in wrists:
        a = g.update(None if wr is None else np.array(wr), scale, hand_open, t)
        if a:
            out.append(a)
        t += dt
    return out, t


def test_open_hand_hold_toggles_once():
    g = CouchGestures()
    out, _ = run_couch(g, [(0.5, 0.3)] * 90)   # 3 s still
    assert out == ["play_pause"]


def test_swipe_right_seeks_forward():
    g = CouchGestures()
    out, _ = run_couch(g, [(0.4 + i * 0.03, 0.3) for i in range(12)], hand_open=False)
    assert out == ["seek+"]


def test_lowered_hand_rearms():
    g = CouchGestures()
    still = [(0.5, 0.3)] * 30
    out, _ = run_couch(g, still + [None] * 45 + still)
    assert out == ["play_pause", "play_pause"]
