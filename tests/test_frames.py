import numpy as np
import pytest

from kinetic.camera import CapturedFrame
from kinetic.frames import FrameStream


def test_subscribers_receive_the_same_read_only_latest_frame_without_camera_access(monkeypatch):
    from kinetic import camera

    def forbidden_camera_open(*_args, **_kwargs):
        raise AssertionError("reaction frame distribution must not open a camera")

    monkeypatch.setattr(camera, "open_camera", forbidden_camera_open)
    stream = FrameStream()
    preview = stream.subscribe()
    reactions = stream.subscribe()
    image = np.zeros((2, 2, 3), dtype=np.uint8)
    snapshot = CapturedFrame(image, 1.25, 1)

    stream.publish(snapshot)

    assert stream.subscriber_count == 2
    assert preview.read(timeout=0) is snapshot
    assert reactions.read(timeout=0) is snapshot
    assert not image.flags.writeable

    stream.close()
    with pytest.raises(RuntimeError, match="closed"):
        preview.read(timeout=0)


def test_subscription_only_retains_newest_snapshot_and_counts_replacements():
    stream = FrameStream()
    subscription = stream.subscribe()
    frames = [CapturedFrame(np.full((1, 1, 3), i, dtype=np.uint8), float(i), i) for i in range(1, 4)]
    for frame in frames:
        stream.publish(frame)

    assert subscription.read(timeout=0) is frames[-1]
    assert subscription.replaced_frames == 2
    subscription.close()
    assert stream.subscriber_count == 0


def test_frame_stream_requires_monotonic_sequences_and_rejects_publish_after_close():
    stream = FrameStream()
    stream.publish(CapturedFrame(np.zeros((1, 1, 3), dtype=np.uint8), 1.0, 2))
    with pytest.raises(ValueError, match="increase monotonically"):
        stream.publish(CapturedFrame(np.zeros((1, 1, 3), dtype=np.uint8), 2.0, 2))
    stream.close()
    with pytest.raises(RuntimeError, match="closed"):
        stream.publish(CapturedFrame(np.zeros((1, 1, 3), dtype=np.uint8), 3.0, 3))
