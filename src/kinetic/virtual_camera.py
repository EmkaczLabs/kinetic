"""Independent, cadence-controlled v4l2loopback output using newest-frame semantics."""

from __future__ import annotations

import glob
import os
import threading
import time
from collections import deque
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol, cast

import cv2
import numpy as np


class VideoWriter(Protocol):
    def isOpened(self) -> bool: ...
    def write(self, image: np.ndarray) -> None: ...
    def release(self) -> None: ...


@dataclass(frozen=True)
class VirtualCameraDevice:
    path: str
    name: str
    driver: str


@dataclass(frozen=True)
class VirtualCameraStats:
    output_fps: float
    unique_fps: float
    repeated_fps: float
    dropped_frames: int
    frame_age_p95_ms: float
    writes: int
    running: bool
    error: str


def discover_devices(device_root: str = "/dev", sys_root: str = "/sys/class/video4linux") -> list[VirtualCameraDevice]:
    """List camera nodes and annotate loopback devices without opening them."""
    devices: list[VirtualCameraDevice] = []
    for path in sorted(glob.glob(os.path.join(device_root, "video*"))):
        node = Path(path).name
        name_path = Path(sys_root) / node / "name"
        device_path = Path(sys_root) / node / "device" / "driver" / "name"
        try:
            name = name_path.read_text(encoding="utf-8").strip()
        except OSError:
            name = node
        try:
            driver = device_path.read_text(encoding="utf-8").strip()
        except OSError:
            driver = "unknown"
        devices.append(VirtualCameraDevice(path, name, driver))
    return devices


class VirtualCameraOutput:
    """Writes the latest processed frame on a fixed cadence, repeating as needed."""

    def __init__(
        self,
        device: str,
        width: int = 1280,
        height: int = 720,
        fps: float = 30.0,
        pixel_format: str = "YUYV",
        *,
        writer_factory=None,
        clock=time.monotonic,
        wait=time.sleep,
    ) -> None:
        if width <= 0 or height <= 0 or fps <= 0:
            raise ValueError("virtual camera dimensions and frame rate must be positive")
        if pixel_format not in {"YUYV", "MJPG", "NV12"}:
            raise ValueError("pixel format must be YUYV, MJPG or NV12")
        self.device, self.width, self.height, self.fps = device, width, height, fps
        self.pixel_format = pixel_format
        self._writer_factory = writer_factory or cv2.VideoWriter
        self._clock, self._wait = clock, wait
        self._condition = threading.Condition()
        self._latest: np.ndarray | None = None
        self._captured_at = 0.0
        self._sequence = 0
        self._consumed_sequence = -1
        self._last_source_timestamp: float | None = None
        self._writer: VideoWriter | None = None
        self._thread: threading.Thread | None = None
        self._stop = threading.Event()
        self._error = ""
        self._writes = 0
        self._unique = 0
        self._repeated = 0
        self._dropped = 0
        self._output_times: deque[float] = deque(maxlen=300)
        self._unique_times: deque[float] = deque(maxlen=300)
        self._repeat_times: deque[float] = deque(maxlen=300)
        self._ages: deque[float] = deque(maxlen=600)

    @property
    def running(self) -> bool:
        return self._thread is not None and self._thread.is_alive()

    def start(self) -> None:
        if self.running:
            return
        fourcc = cv2.VideoWriter_fourcc(*self.pixel_format)  # type: ignore[attr-defined]
        writer = cast(VideoWriter, self._writer_factory(
            self.device, cv2.CAP_V4L2, fourcc, self.fps, (self.width, self.height), True,
        ))
        if not writer.isOpened():
            writer.release()
            raise RuntimeError(f"Could not open virtual camera writer at {self.device}; check device permissions and format support.")
        self._writer = writer
        self._error = ""
        self._stop.clear()
        self._thread = threading.Thread(target=self._run, name="kinetic-v4l2-output", daemon=True)
        self._thread.start()

    def submit(self, frame: np.ndarray, captured_at: float | None = None) -> None:
        if frame.ndim != 3 or frame.shape[2] != 3 or frame.dtype != np.uint8:
            raise ValueError("virtual camera frames must be uint8 BGR images")
        now = self._clock() if captured_at is None else captured_at
        with self._condition:
            is_new_source_frame = self._last_source_timestamp != now
            if is_new_source_frame:
                if self._latest is not None and self._sequence > self._consumed_sequence:
                    self._dropped += 1
                self._sequence += 1
                self._last_source_timestamp = now
            self._latest = frame
            self._captured_at = now
            self._condition.notify()

    def _run(self) -> None:
        period = 1.0 / self.fps
        deadline = self._clock()
        last_frame = np.zeros((self.height, self.width, 3), dtype=np.uint8)
        last_sequence = -1
        try:
            while not self._stop.is_set():
                with self._condition:
                    if self._latest is not None:
                        frame = self._latest
                        captured_at = self._captured_at
                        sequence = self._sequence
                    else:
                        frame, captured_at, sequence = last_frame, self._clock(), -1
                if sequence != last_sequence:
                    if frame.shape[1] != self.width or frame.shape[0] != self.height:
                        frame = cv2.resize(frame, (self.width, self.height), interpolation=cv2.INTER_AREA)
                    last_frame = frame
                    last_sequence = sequence
                    self._consumed_sequence = sequence
                    self._unique += 1
                    self._unique_times.append(self._clock())
                else:
                    frame = last_frame
                    self._repeated += 1
                    self._repeat_times.append(self._clock())
                writer = self._writer
                if writer is None:
                    break
                writer.write(frame)
                now = self._clock()
                self._writes += 1
                self._output_times.append(now)
                self._ages.append(max(0.0, now - captured_at) * 1000)
                deadline += period
                delay = deadline - self._clock()
                if delay > 0:
                    self._wait(delay)
                else:
                    self._dropped += 1
                    deadline = self._clock()
        except Exception as exc:  # noqa: BLE001 - preserve writer failure for GUI diagnostics.
            self._error = str(exc)
        finally:
            writer, self._writer = self._writer, None
            if writer is not None:
                writer.release()

    def stats(self) -> VirtualCameraStats:
        now = self._clock()
        def rate(times: deque[float]) -> float:
            if len(times) < 2:
                return 0.0
            duration = times[-1] - times[0]
            return (len(times) - 1) / duration if duration > 0 else 0.0
        age = float(np.percentile(self._ages, 95)) if self._ages else 0.0
        del now
        return VirtualCameraStats(
            rate(self._output_times), rate(self._unique_times), rate(self._repeat_times),
            self._dropped, age, self._writes, self.running, self._error,
        )

    def close(self, timeout: float = 5.0) -> None:
        self._stop.set()
        with self._condition:
            self._condition.notify_all()
        if self._thread is not None:
            self._thread.join(timeout)
            if self._thread.is_alive():
                raise TimeoutError("Virtual camera writer did not stop in time")
            self._thread = None
