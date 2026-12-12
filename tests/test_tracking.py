from types import SimpleNamespace

from mediapipe.tasks.python import BaseOptions, vision

from kinetic.tracking import MediaPipeHandBackend


class SyncTracker:
    def __init__(self):
        self.closed = False

    def detect_for_video(self, _image, timestamp):
        return SimpleNamespace(hand_landmarks=[[timestamp]])

    def close(self):
        self.closed = True


class LiveTracker:
    def __init__(self, callback):
        self.callback = callback
        self.closed = False

    def detect_async(self, image, timestamp):
        self.callback(SimpleNamespace(hand_landmarks=[[timestamp]]), image, timestamp)

    def close(self):
        self.closed = True


def test_video_backend_returns_detections_synchronously():
    tracker = SyncTracker()
    backend = MediaPipeHandBackend("model.task", tracker_factory=lambda _options: tracker)
    try:
        detection = backend.submit(object(), 100)

        assert detection is not None
        assert detection.timestamp_ms == 100
        assert detection.landmarks == [100]
        assert detection.inference_ms >= 0
        assert backend.stats["unreturned_requests"] == 0
    finally:
        backend.close()
    assert tracker.closed


def test_live_stream_keeps_only_the_newest_unconsumed_result():
    tracker = None

    def factory(options):
        nonlocal tracker
        assert options.running_mode == vision.RunningMode.LIVE_STREAM
        assert options.result_callback is not None
        assert options.base_options.delegate == BaseOptions.Delegate.GPU
        tracker = LiveTracker(options.result_callback)
        return tracker

    backend = MediaPipeHandBackend(
        "model.task", inference_mode="live", delegate="gpu", tracker_factory=factory
    )
    try:
        assert backend.submit(object(), 100) is None
        assert backend.submit(object(), 200) is None
        detection = backend.poll()

        assert detection is not None
        assert detection.timestamp_ms == 200
        assert detection.landmarks == [200]
        assert backend.poll() is None
        assert backend.stats["replaced_results"] == 1
        assert backend.stats["unreturned_requests"] == 0
    finally:
        backend.close()
    assert tracker is not None and tracker.closed


def test_backend_preserves_both_hands_and_handedness():
    class TwoHandTracker(SyncTracker):
        def detect_for_video(self, _image, timestamp):
            return SimpleNamespace(
                hand_landmarks=[[timestamp, "left"], [timestamp, "right"]],
                handedness=[
                    [SimpleNamespace(category_name="Left")],
                    [SimpleNamespace(category_name="Right")],
                ],
            )

    def factory(options):
        assert options.num_hands == 2
        return TwoHandTracker()

    backend = MediaPipeHandBackend("model.task", tracker_factory=factory)
    try:
        detection = backend.submit(object(), 100)
        assert detection is not None
        assert detection.landmarks == [100, "left"]
        assert detection.hands == ((100, "left"), (100, "right"))
        assert detection.handedness == ("left", "right")
    finally:
        backend.close()
