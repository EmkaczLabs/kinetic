import threading
import time

import cv2
import numpy as np

from kinetic import camera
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


class OneFrameCapture(FastCapture):
    def read(self):
        if self.sequence:
            return False, None
        self.sequence = 1
        return True, np.ones((2, 2, 3), dtype=np.uint8)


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
        assert not latest.image.flags.writeable
        assert camera.stats["dropped_frames"] > 0
    finally:
        camera.close()
    assert not camera._thread.is_alive()


def test_latest_frame_camera_recovers_after_disconnect():
    captures = []

    def factory(*_args):
        capture = OneFrameCapture() if not captures else FastCapture()
        captures.append(capture)
        return capture

    camera = LatestFrameCamera("fake", 2, 2, 60, capture_factory=factory)
    try:
        first = camera.read(timeout=1)
        recovered = camera.read(first.sequence, timeout=2)

        assert recovered.sequence > first.sequence
        assert len(captures) == 2
        assert camera.stats["error"] is None
    finally:
        camera.close()
    assert not camera._thread.is_alive()
    assert captures[-1].stopped.is_set()


def test_unsupported_preferred_format_keeps_negotiated_camera_format(monkeypatch, capsys):
    actual_yuyv = cv2.VideoWriter.fourcc(*"YUYV")

    class NegotiatingCapture:
        def __init__(self):
            self.values = {
                cv2.CAP_PROP_FOURCC: actual_yuyv,
                cv2.CAP_PROP_FRAME_WIDTH: 640,
                cv2.CAP_PROP_FRAME_HEIGHT: 480,
                cv2.CAP_PROP_FPS: 30,
            }

        def isOpened(self):
            return True

        def set(self, prop, value):
            if prop == cv2.CAP_PROP_FOURCC:
                return False
            self.values[prop] = value
            return True

        def get(self, prop):
            return self.values.get(prop, 0)

    monkeypatch.setattr(camera, "pick_camera", lambda _device: 0)
    monkeypatch.setattr(cv2, "VideoCapture", lambda *_args: NegotiatingCapture())

    cap = camera.open_camera("/dev/video0", 640, 480, 30, "mjpeg")

    assert cap.get(cv2.CAP_PROP_FOURCC) == actual_yuyv
    assert "was not negotiated" in capsys.readouterr().out
