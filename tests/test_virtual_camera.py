from __future__ import annotations

import time
from pathlib import Path

import numpy as np

from kinetic.virtual_camera import VirtualCameraOutput, discover_devices


class FakeWriter:
    def __init__(self) -> None:
        self.images: list[np.ndarray] = []
        self.released = False

    def isOpened(self) -> bool:
        return True

    def write(self, image: np.ndarray) -> None:
        self.images.append(image.copy())

    def release(self) -> None:
        self.released = True


def test_virtual_camera_repeats_newest_frame_at_output_cadence() -> None:
    writers: list[FakeWriter] = []

    def make_writer(*_args) -> FakeWriter:
        writer = FakeWriter()
        writers.append(writer)
        return writer

    output = VirtualCameraOutput("/dev/video10", 8, 8, 60, writer_factory=make_writer)
    output.start()
    output.submit(np.full((8, 8, 3), 20, np.uint8), 1.0)
    time.sleep(0.055)
    output.submit(np.full((8, 8, 3), 90, np.uint8), 2.0)
    time.sleep(0.055)
    output.close()

    stats = output.stats()
    assert writers[0].released
    assert stats.writes >= 5
    assert stats.unique_fps > 0
    assert stats.repeated_fps > 0
    assert stats.dropped_frames == 0
    assert any(int(frame[0, 0, 0]) == 90 for frame in writers[0].images)


def test_device_discovery_annotates_loopback_nodes(tmp_path: Path) -> None:
    dev = tmp_path / "dev"
    sysfs = tmp_path / "sys"
    dev.mkdir()
    (dev / "video10").touch()
    node = sysfs / "video10"
    (node / "device" / "driver").mkdir(parents=True)
    (node / "name").write_text("Kinetic Virtual Camera", encoding="utf-8")
    (node / "device" / "driver" / "name").write_text("v4l2loopback", encoding="utf-8")

    devices = discover_devices(str(dev), str(sysfs))
    assert [(item.path, item.name, item.driver) for item in devices] == [
        (str(dev / "video10"), "Kinetic Virtual Camera", "v4l2loopback")
    ]
