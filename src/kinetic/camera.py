"""Find and open V4L2 webcams."""

import os
import threading
import time
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import NamedTuple

import cv2
import numpy as np


class CapturedFrame(NamedTuple):
    image: np.ndarray
    captured_at: float
    sequence: int

SYSFS = Path("/sys/class/video4linux")


@dataclass
class Camera:
    path: str        # /dev/videoN
    name: str
    virtual: bool    # v4l2loopback devices (OBS Virtual Camera, DroidCam, ...)
    capture: bool    # index 0 of a device is the picture; higher indexes are metadata


def list_cameras() -> list[Camera]:
    cams = []
    for node in sorted(SYSFS.glob("video*"), key=lambda p: int(p.name.removeprefix("video"))):
        name = (node / "name").read_text().strip()
        index = (node / "index").read_text().strip() if (node / "index").exists() else "0"
        virtual = "/virtual/" in os.path.realpath(node / "device") or "/virtual/" in os.path.realpath(node)
        cams.append(Camera(f"/dev/{node.name}", name, virtual, index == "0"))
    return cams


def pick_camera(device: str) -> int:
    """Resolve 'auto', an index, /dev/videoN or a /dev/v4l/by-* link to a V4L2 index."""
    if device == "auto":
        real = [c for c in list_cameras() if c.capture and not c.virtual]
        if not real:
            raise SystemExit("No webcam found. See --list-cameras, or pass --camera.")
        print(f"Using camera {real[0].path} ({real[0].name})", flush=True)
        device = real[0].path
    if device.isdigit():
        return int(device)
    # OpenCV's V4L2 backend only opens by index, so resolve links to /dev/videoN
    return int(os.path.realpath(device).removeprefix("/dev/video"))


def open_camera(device: str, width: int, height: int, fps: int) -> cv2.VideoCapture:
    cap = cv2.VideoCapture(pick_camera(device), cv2.CAP_V4L2)
    if not cap.isOpened():
        raise SystemExit(f"Cannot open camera {device} (is OBS or another app using it?)")
    cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter.fourcc(*"MJPG"))
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
    cap.set(cv2.CAP_PROP_FPS, fps)
    cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
    negotiated = (
        int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)),
        int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)),
        cap.get(cv2.CAP_PROP_FPS),
    )
    print(
        f"Camera negotiated {negotiated[0]}x{negotiated[1]} "
        f"at {negotiated[2]:.1f} FPS (requested {width}x{height} at {fps})",
        flush=True,
    )
    return cap


class LatestFrameCamera:
    """Capture continuously and expose only the newest frame to consumers."""

    def __init__(
        self,
        device: str,
        width: int,
        height: int,
        fps: int,
        capture_factory: Callable[[str, int, int, int], cv2.VideoCapture] = open_camera,
    ):
        self.device, self.width, self.height, self.fps = device, width, height, fps
        self._capture_factory = capture_factory
        self._capture = capture_factory(device, width, height, fps)
        self._condition = threading.Condition()
        self._stopping = threading.Event()
        self._latest: CapturedFrame | None = None
        self._sequence = 0
        self._last_consumed = 0
        self._dropped = 0
        self._captured = 0
        self._fps = 0.0
        self._fps_window_start = time.monotonic()
        self._fps_window_count = 0
        self._error: str | None = None
        self._thread = threading.Thread(target=self._capture_loop, name="kinetic-camera", daemon=True)
        self._thread.start()

    @property
    def actual_settings(self) -> dict[str, float | int | str]:
        cap = self._capture
        code = int(cap.get(cv2.CAP_PROP_FOURCC))
        fourcc = "".join(chr((code >> (8 * i)) & 0xFF) for i in range(4))
        return {
            "width": int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)),
            "height": int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)),
            "fps": cap.get(cv2.CAP_PROP_FPS),
            "fourcc": fourcc,
        }

    @property
    def stats(self) -> dict[str, float | int | str | None]:
        return {
            "capture_fps": self._fps,
            "dropped_frames": self._dropped,
            "captured_frames": self._captured,
            "error": self._error,
        }

    def read(self, after_sequence: int = 0, timeout: float = 2.0) -> CapturedFrame:
        deadline = time.monotonic() + timeout
        with self._condition:
            while not self._stopping.is_set():
                if self._error:
                    # Keep waiting while the worker attempts camera recovery.
                    pass
                if self._latest is not None and self._latest.sequence > after_sequence:
                    if self._latest.sequence > self._last_consumed + 1:
                        self._dropped += self._latest.sequence - self._last_consumed - 1
                    self._last_consumed = self._latest.sequence
                    return self._latest
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    raise TimeoutError("Timed out waiting for a camera frame")
                self._condition.wait(remaining)
        raise RuntimeError("Camera capture stopped")

    def _capture_loop(self) -> None:
        while not self._stopping.is_set():
            ok, image = self._capture.read()
            captured_at = time.monotonic()
            if not ok:
                self._capture.release()
                if self._stopping.wait(0.5):
                    break
                try:
                    self._capture = self._capture_factory(self.device, self.width, self.height, self.fps)
                except (SystemExit, cv2.error) as exc:
                    with self._condition:
                        self._error = f"Camera recovery failed: {exc}"
                        self._condition.notify_all()
                    if self._stopping.wait(2.0):
                        break
                    continue
                with self._condition:
                    self._error = None
                continue

            with self._condition:
                self._sequence += 1
                self._latest = CapturedFrame(image, captured_at, self._sequence)
                self._captured += 1
                self._fps_window_count += 1
                elapsed = captured_at - self._fps_window_start
                if elapsed >= 1.0:
                    self._fps = self._fps_window_count / elapsed
                    self._fps_window_count = 0
                    self._fps_window_start = captured_at
                self._condition.notify_all()

    def close(self) -> None:
        self._stopping.set()
        with self._condition:
            self._condition.notify_all()
        self._capture.release()
        self._thread.join(timeout=3.0)


def print_cameras() -> None:
    for c in list_cameras():
        if not c.capture:
            continue
        kind = "virtual" if c.virtual else "webcam"
        print(f"{c.path:14} {kind:8} {c.name}")
    links = sorted(Path("/dev/v4l/by-id").glob("*-video-index0")) if Path("/dev/v4l/by-id").exists() else []
    if links:
        print("\nStable names (survive replugging):")
        for link in links:
            print(f"  {link}")
