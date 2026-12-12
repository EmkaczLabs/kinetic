import time
from collections import deque
from threading import Event
from types import SimpleNamespace

import numpy as np

from kinetic.auxiliary import AuxiliaryTracker, face_signals


def result(blend=None, x=0.5, pitch=0.0, yaw=0.0):
    categories = [SimpleNamespace(category_name=name, score=value) for name, value in (blend or {}).items()]
    matrix = np.eye(4)
    matrix[1, 2] = -np.sin(pitch)
    matrix[1, 1] = np.cos(pitch)
    matrix[0, 2] = np.sin(yaw)
    matrix[2, 2] = np.cos(yaw)
    return SimpleNamespace(
        pose_landmarks=[["pose"]],
        face_landmarks=[[SimpleNamespace(x=x, y=0.5), SimpleNamespace(x=x, y=0.5)]],
        face_blendshapes=[categories],
        facial_transformation_matrixes=[SimpleNamespace(data=matrix.reshape(-1))],
    )


class Analyzer:
    def __init__(self, value=None, entered=None, release=None):
        self.value = value or result()
        self.timestamps = []
        self.entered = entered
        self.release = release
        self.closed = False

    def detect_for_video(self, _image, timestamp):
        self.timestamps.append(timestamp)
        if self.entered:
            self.entered.set()
        if self.release:
            self.release.wait(timeout=2)
        return self.value

    def close(self):
        self.closed = True


def wait_sequence(worker, sequence):
    deadline = time.monotonic() + 1
    while time.monotonic() < deadline:
        snapshot = worker.poll()
        if snapshot is not None and snapshot.sequence >= sequence:
            return snapshot
        time.sleep(0.005)
    raise AssertionError(f"worker did not produce sequence {sequence}")


def test_face_signals_report_blendshapes_winks_and_temporal_laughter_score():
    history = deque()
    first = result({"eyeBlinkLeft": 0.8, "eyeBlinkRight": 0.1, "jawOpen": 0.8,
                    "mouthSmileLeft": 0.7, "mouthSmileRight": 0.7})
    signals = face_signals(first, 0, history)
    assert signals.left_wink and not signals.right_wink
    assert signals.eye_openness == 0.55
    second = result({"jawOpen": 0.2, "mouthSmileLeft": 0.2, "mouthSmileRight": 0.2}, x=0.55)
    updated = face_signals(second, 200, history)
    assert updated.experimental_laughter_score > 0.0


def test_pose_and_face_run_on_independent_schedules():
    pose = Analyzer()
    face = Analyzer()
    worker = AuxiliaryTracker(body_fps=2, face_fps=4, pose_tracker=pose, face_tracker=face)
    try:
        expected = [(0, 0, 0), (1, 100, 100), (2, 250, 250), (3, 500, 500), (4, 750, 750), (5, 1000, 1000)]
        for sequence, timestamp, _ in expected:
            worker.submit(np.zeros((4, 4, 3), dtype=np.uint8), sequence, timestamp)
            wait_sequence(worker, sequence)
        assert pose.timestamps == [0, 500, 1000]
        assert face.timestamps == [0, 250, 500, 750, 1000]
        snapshot = worker.poll()
        assert snapshot is not None and snapshot.pose_landmarks == ("pose",)
        assert snapshot.face_signals is not None
    finally:
        worker.close()
    assert pose.closed and face.closed


def test_slow_auxiliary_inference_drops_intermediate_frames_without_blocking_submit():
    entered, release = Event(), Event()
    pose = Analyzer(entered=entered, release=release)
    worker = AuxiliaryTracker(body_fps=30, pose_tracker=pose)
    try:
        worker.submit(np.zeros((4, 4, 3), dtype=np.uint8), 1, 10)
        assert entered.wait(timeout=1)
        worker.submit(np.zeros((4, 4, 3), dtype=np.uint8), 2, 20)
        worker.submit(np.zeros((4, 4, 3), dtype=np.uint8), 3, 30)
        assert worker.stats["dropped"] >= 1
        release.set()
        snapshot = wait_sequence(worker, 3)
        assert snapshot.sequence == 3
    finally:
        release.set()
        worker.close()


def test_head_nod_and_shake_use_temporal_pose_changes():
    for angle, expected in (("pitch", "head_nod"), ("yaw", "head_shake")):
        history = deque()
        for i, value in enumerate((0.0, 0.45, 0.0)):
            signal = face_signals(
                result(pitch=value if angle == "pitch" else 0.0,
                       yaw=value if angle == "yaw" else 0.0),
                i * 100,
                history,
            )
        assert getattr(signal, expected)
