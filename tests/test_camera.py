import threading
import time

import numpy as np

from kinetic.camera import LatestFrameCamera


class FastCapture:
    def __init__(self):
        self.sequence = 0
        self.stopped = threading.Event()

    def read(self):
        if self.stopped.is_set():
            return False, None
        time.sleep(0.002)
        self.sequence += 1
        return True, np.full((2, 2, 3), self.sequence, dtype=np.uint8)

    def release(self):
        self.stopped.set()


def test_latest_frame_camera_skips_backlog_and_stops_cleanly():
    capture = FastCapture()
    camera = LatestFrameCamera("fake", 2, 2, 60, capture_factory=lambda *_: capture)
    try:
        first = camera.read(timeout=1)
        time.sleep(0.03)
        latest = camera.read(first.sequence, timeout=1)

        assert latest.sequence > first.sequence + 1
        assert latest.captured_at > first.captured_at
        assert latest.image[0, 0, 0] == latest.sequence
        assert camera.stats["dropped_frames"] > 0
    finally:
        camera.close()
    assert not camera._thread.is_alive()
