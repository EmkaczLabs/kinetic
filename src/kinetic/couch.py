"""Body pose helpers, desk/couch mode switching and couch gestures.

Couch gestures (cursor is off). They use the body model only, because a hand
seen from across the room is too small to tell open from closed:
  one hand raised high above the head, held still   play / pause
  raised hand swiped left or right                  seek -10 s / +10 s
"""

from collections import deque
from dataclasses import dataclass

import numpy as np

NOSE, EYE_L, EYE_R = 0, 2, 5
EAR_L, EAR_R, SH_L, SH_R, EL_L, EL_R, WR_L, WR_R = 7, 8, 11, 12, 13, 14, 15, 16
VISIBLE = 0.5


@dataclass
class Body:
    pts: np.ndarray   # (33, 2) in frame-height units (x scaled by aspect)
    vis: np.ndarray   # (33,)

    @classmethod
    def from_landmarks(cls, landmarks, aspect: float) -> "Body":
        pts = np.array([(lm.x * aspect, lm.y) for lm in landmarks])
        vis = np.array([lm.visibility or 0.0 for lm in landmarks])
        return cls(pts, vis)

    def _dist(self, a: int, b: int) -> float | None:
        if self.vis[a] > VISIBLE and self.vis[b] > VISIBLE:
            return float(np.linalg.norm(self.pts[a] - self.pts[b]))
        return None

    @property
    def scale(self) -> float | None:
        """Body size in the frame: shoulder width, or ear distance when the shoulders are cut off."""
        sw = self._dist(SH_L, SH_R)
        if sw is not None:
            return sw
        ears = self._dist(EAR_L, EAR_R)
        return ears * 2.2 if ears is not None else None

    @property
    def face(self) -> float:
        """How sure the model is that it sees a face (nose and both eyes)."""
        return float(min(self.vis[NOSE], self.vis[EYE_L], self.vis[EYE_R]))

    def is_person(self, cfg: "ModeConfig") -> bool:
        """Far-away detections need a visible face; pillows and furniture have none."""
        scale = self.scale
        if scale is None or scale < cfg.min_body:
            return False
        return scale >= cfg.desk_above or self.face >= cfg.min_face

    def _above_head(self, wrist: int) -> bool:
        if self.vis[wrist] < VISIBLE or self.vis[NOSE] < VISIBLE:
            return False
        return self.pts[wrist][1] < self.pts[NOSE][1] - 0.5 * (self.scale or 0.0)

    def hand_high(self, wrist: int) -> bool:
        """This wrist clearly above the head, as when asking a question.
        Both hands up is a stretch, not a gesture."""
        other = WR_R if wrist == WR_L else WR_L
        return self._above_head(wrist) and not self._above_head(other)

    def raised_wrist(self) -> tuple[int, int] | None:
        """(wrist, elbow) of a hand held up at shoulder height or above, the higher one wins."""
        best = None
        for wr, el, sh in ((WR_L, EL_L, SH_L), (WR_R, EL_R, SH_R)):
            if min(self.vis[wr], self.vis[el]) < VISIBLE:
                continue
            wy = self.pts[wr][1]
            if (wy < self.pts[el][1] and wy < self.pts[sh][1] + 0.05
                    and (best is None or wy < self.pts[best[0]][1])):
                best = (wr, el)
        return best


@dataclass
class ModeConfig:
    couch_below: float = 0.48   # body scale under this = far from the camera (couch measured ~0.35)
    desk_above: float = 0.55    # body scale over this = at the desk (desk measured 0.60-0.70)
    min_body: float = 0.15      # smaller "bodies" are always ignored
    min_face: float = 0.8       # face visibility a body smaller than desk_above needs (pillows have no face)
    dwell: float = 1.5          # seconds the new distance must hold before switching


class ModeSwitch:
    def __init__(self, mode: str = "desk", cfg: ModeConfig | None = None):
        self.mode = mode
        self.cfg = cfg or ModeConfig()
        self.since: float | None = None

    def update(self, scale: float | None, t: float) -> bool:
        """Returns True when the mode changed."""
        if scale is None:
            self.since = None
            return False
        want = self.mode
        if self.mode == "desk" and scale < self.cfg.couch_below:
            want = "couch"
        elif self.mode == "couch" and scale > self.cfg.desk_above:
            want = "desk"
        if want == self.mode:
            self.since = None
            return False
        if self.since is None:
            self.since = t
        if t - self.since >= self.cfg.dwell:
            self.mode, self.since = want, None
            return True
        return False


@dataclass
class CouchConfig:
    hold_time: float = 0.7      # hand held high and still this long = play/pause
    hold_still: float = 0.15    # max wrist drift during the hold, in body scales
    swipe_dist: float = 0.9     # wrist travel for a swipe, in body scales
    swipe_time: float = 0.45    # ... within this many seconds
    seek_seconds: int = 10
    cooldown: float = 1.2


class CouchGestures:
    def __init__(self, cfg: CouchConfig | None = None):
        self.cfg = cfg or CouchConfig()
        self.track: deque[tuple[float, np.ndarray]] = deque()
        self.open_since: float | None = None
        self.armed = True          # hand must drop before the next play/pause
        self.quiet_until = 0.0

    def reset(self) -> None:
        self.track.clear()
        self.open_since = None
        self.armed = True

    def update(self, wrist: np.ndarray | None, scale: float, hand_high: bool, t: float) -> str | None:
        """wrist: raised wrist position or None. Returns 'play_pause', 'seek+', 'seek-' or None."""
        cfg = self.cfg
        if wrist is None:
            self.reset()
            return None
        self.track.append((t, wrist))
        while self.track and t - self.track[0][0] > max(cfg.swipe_time, cfg.hold_time):
            self.track.popleft()
        if t < self.quiet_until:
            return None

        recent = [p for ts, p in self.track if t - ts <= cfg.swipe_time]
        dx = recent[-1][0] - recent[0][0]
        dy = recent[-1][1] - recent[0][1]
        if abs(dx) > cfg.swipe_dist * scale and abs(dy) < 0.6 * abs(dx):
            self.quiet_until = t + cfg.cooldown
            self.track.clear()
            self.open_since = None
            return "seek+" if dx > 0 else "seek-"

        if not hand_high:
            self.open_since = None
            self.armed = True
            return None
        if self.open_since is None:
            self.open_since = t
        held = [p for ts, p in self.track if ts >= self.open_since]
        drift = max(float(np.linalg.norm(p - held[0])) for p in held)
        if drift > cfg.hold_still * scale:
            self.open_since = t
            return None
        if self.armed and t - self.open_since >= cfg.hold_time:
            self.armed = False
            self.quiet_until = t + cfg.cooldown
            return "play_pause"
        return None
