"""Find and open V4L2 webcams."""

import os
import shutil
import subprocess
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


def open_camera(
    device: str,
    width: int,
    height: int,
    fps: int,
    pixel_format: str = "auto",
) -> cv2.VideoCapture:
    cap = cv2.VideoCapture(pick_camera(device), cv2.CAP_V4L2)
    if not cap.isOpened():
        raise SystemExit(f"Cannot open camera {device} (is OBS or another app using it?)")
    preferred_fourcc = "YUYV" if pixel_format == "yuyv" else "MJPG"
    format_accepted = cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter.fourcc(*preferred_fourcc))
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
    cap.set(cv2.CAP_PROP_FPS, fps)
    cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
    negotiated = (
        int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)),
        int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)),
        cap.get(cv2.CAP_PROP_FPS),
    )
    code = int(cap.get(cv2.CAP_PROP_FOURCC))
    actual_fourcc = "".join(chr((code >> (8 * i)) & 0xFF) for i in range(4))
    if pixel_format != "auto" and (not format_accepted or actual_fourcc != preferred_fourcc):
        print(
            f"Requested {preferred_fourcc} was not negotiated; using camera format {actual_fourcc!r}.",
            flush=True,
        )
    print(
        f"Camera negotiated {negotiated[0]}x{negotiated[1]} "
        f"at {negotiated[2]:.1f} FPS as {actual_fourcc!r} "
        f"(requested {width}x{height} at {fps})",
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
        capture_factory: Callable[..., cv2.VideoCapture] = open_camera,
        pixel_format: str = "auto",
    ):
        self.device, self.width, self.height, self.fps = device, width, height, fps
        self.pixel_format = pixel_format
        self._capture_factory = capture_factory
        self._capture = capture_factory(device, width, height, fps, pixel_format)
        self._capture_lock = threading.Lock()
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
        with self._capture_lock:
            cap = self._capture
            width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
            height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
            fps = cap.get(cv2.CAP_PROP_FPS)
            code = int(cap.get(cv2.CAP_PROP_FOURCC))
        fourcc = "".join(chr((code >> (8 * i)) & 0xFF) for i in range(4))
        return {
            "width": width,
            "height": height,
            "fps": fps,
            "fourcc": fourcc,
        }

    @property
    def stats(self) -> dict[str, float | int | str | None]:
        with self._condition:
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
            with self._capture_lock:
                capture = self._capture
            try:
                ok, image = capture.read()
            except cv2.error:
                ok, image = False, None
            captured_at = time.monotonic()
            if not ok or image is None:
                capture.release()
                if self._stopping.wait(0.5):
                    break
                try:
                    replacement = self._capture_factory(
                        self.device, self.width, self.height, self.fps, self.pixel_format
                    )
                except (SystemExit, OSError, RuntimeError, cv2.error) as exc:
                    with self._condition:
                        self._error = f"Camera recovery failed: {exc}"
                        self._condition.notify_all()
                    if self._stopping.wait(2.0):
                        break
                    continue
                with self._capture_lock:
                    if self._stopping.is_set():
                        replacement.release()
                        break
                    self._capture = replacement
                with self._condition:
                    self._error = None
                continue

            image.setflags(write=False)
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
        with self._capture_lock:
            capture = self._capture
        try:
            capture.release()
        finally:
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


def print_camera_modes(device: str = "auto") -> None:
    """Print V4L2-advertised formats, sizes and rates when v4l2-ctl is installed."""
    tool = shutil.which("v4l2-ctl")
    if tool is None:
        raise SystemExit("Camera mode enumeration requires v4l2-ctl (package: v4l-utils).")
    path = f"/dev/video{pick_camera(device)}"
    try:
        result = subprocess.run(
            [tool, "--device", path, "--list-formats-ext"],
            check=False,
            capture_output=True,
            text=True,
            timeout=5,
        )
    except (OSError, subprocess.TimeoutExpired) as exc:
        raise SystemExit(f"Could not enumerate camera modes for {path}: {exc}") from exc
    if result.returncode:
        raise SystemExit(result.stderr.strip() or f"v4l2-ctl failed for {path}")
    print(result.stdout, end="")
