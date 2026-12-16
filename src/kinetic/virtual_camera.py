"""Independent, cadence-controlled v4l2loopback output using newest-frame semantics."""

from __future__ import annotations

import glob
import logging
import os
import shutil
import subprocess
import threading
import time
from collections import deque
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol, cast

import cv2
import numpy as np

logger = logging.getLogger(__name__)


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
    state: str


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
        pixel_format: str = "YU12",
        *,
        writer_factory=None,
        clock=time.monotonic,
        wait=time.sleep,
    ) -> None:
        if width <= 0 or height <= 0 or fps <= 0:
            raise ValueError("virtual camera dimensions and frame rate must be positive")
        if pixel_format not in {"YU12", "YUYV", "MJPG", "NV12"}:
            raise ValueError("pixel format must be YU12, YUYV, MJPG or NV12")
        self.device, self.width, self.height, self.fps = device, width, height, fps
        self.pixel_format = pixel_format
        self._writer_factory = writer_factory or self._make_ffmpeg_writer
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
        self._state = "STOPPED"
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
        return self._state == "RUNNING" and self._thread is not None and self._thread.is_alive()

    @property
    def state(self) -> str:
        return self._state

    @staticmethod
    def _make_ffmpeg_writer(device: str, _api: int, fourcc: int, fps: float, size: tuple[int, int], _color: bool):
        """Use FFmpeg's V4L2 muxer. OpenCV exposes V4L2 capture, but no V4L2 writer backend."""
        ffmpeg = shutil.which("ffmpeg")
        if ffmpeg is None:
            raise RuntimeError("FFmpeg is required for virtual-camera output. Install the ffmpeg package and retry.")
        width, height = size
        pixel_format = bytes((fourcc >> (8 * index)) & 0xFF for index in range(4)).decode("ascii")
        output_formats = {"YU12": ("rawvideo", "yuv420p"), "YUYV": ("rawvideo", "yuyv422"), "NV12": ("rawvideo", "nv12"), "MJPG": ("mjpeg", "yuvj420p")}
        codec, output_pixel_format = output_formats[pixel_format]
        command = [
            ffmpeg, "-hide_banner", "-loglevel", "error", "-nostdin",
            "-f", "rawvideo", "-pixel_format", "bgr24", "-video_size", f"{width}x{height}",
            "-framerate", str(fps), "-i", "pipe:0", "-an", "-c:v", codec,
            "-pix_fmt", output_pixel_format, "-f", "v4l2", "-video_size", f"{width}x{height}",
            "-framerate", str(fps), device,
        ]
        logger.info("Starting virtual-camera FFmpeg writer for %s at %sx%s %.3g FPS using %s", device, width, height, fps, pixel_format)
        return _FFmpegVideoWriter(command, device, width, height, pixel_format)

    def start(self) -> None:
        if self.running:
            return
        self._state = "STARTING"
        self._error = ""
        try:
            fourcc = cv2.VideoWriter_fourcc(*self.pixel_format)  # type: ignore[attr-defined]
            writer = cast(VideoWriter, self._writer_factory(
                self.device, cv2.CAP_V4L2, fourcc, self.fps, (self.width, self.height), True,
            ))
        except Exception as exc:
            self._error = self._actionable_error(exc)
            self._state = "ERROR"
            logger.exception("Virtual-camera writer initialization failed for %s", self.device)
            raise RuntimeError(self._error) from exc
        if not writer.isOpened():
            writer.release()
            self._state = "ERROR"
            self._error = f"Could not start FFmpeg virtual-camera output at {self.device}. Check that the device is a writable v4l2loopback output and supports {self.width}x{self.height} {self.pixel_format} at {self.fps:g} FPS."
            logger.error("%s", self._error)
            raise RuntimeError(self._error)
        self._writer = writer
        self._error = ""
        self._stop.clear()
        self._state = "RUNNING"
        self._thread = threading.Thread(target=self._run, name="kinetic-v4l2-output", daemon=True)
        self._thread.start()

    @staticmethod
    def _actionable_error(exc: Exception) -> str:
        message = str(exc).strip() or type(exc).__name__
        if isinstance(exc, PermissionError):
            return f"Permission denied opening the virtual camera. Add your user to the video group or grant write access to the device, then sign in again. Details: {message}"
        if isinstance(exc, FileNotFoundError) and "ffmpeg" in message.casefold():
            return "FFmpeg is required for virtual-camera output. Install the ffmpeg package and retry."
        return f"Virtual-camera startup failed: {message}"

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
        except Exception as exc:
            self._error = self._actionable_error(exc)
            self._state = "ERROR"
            logger.exception("Virtual-camera output thread failed for %s", self.device)
        finally:
            writer, self._writer = self._writer, None
            if writer is not None:
                writer.release()
            if self._state != "ERROR":
                self._state = "STOPPED"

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
            self._state,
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
        if self._state != "ERROR":
            self._state = "STOPPED"


class _FFmpegVideoWriter:
    """Small VideoWriter-compatible adapter around FFmpeg's raw-video V4L2 muxer."""

    def __init__(self, command: list[str], device: str, width: int, height: int, pixel_format: str) -> None:
        self._stderr = subprocess.PIPE
        try:
            self._process = subprocess.Popen(command, stdin=subprocess.PIPE, stderr=self._stderr)
        except OSError as exc:
            if isinstance(exc, PermissionError):
                raise
            raise RuntimeError(f"Could not launch FFmpeg: {exc}") from exc
        self._command = command
        self._device = device
        self._width = width
        self._height = height
        self._pixel_format = pixel_format

    def isOpened(self) -> bool:
        return self._process.poll() is None and self._process.stdin is not None

    def write(self, image: np.ndarray) -> None:
        process = self._process
        if process.poll() is not None or process.stdin is None:
            raise RuntimeError(self._failure_message())
        try:
            process.stdin.write(memoryview(np.ascontiguousarray(image)).cast("B"))
        except (BrokenPipeError, OSError) as exc:
            raise RuntimeError(self._failure_message(exc)) from exc

    def _failure_message(self, cause: BaseException | None = None) -> str:
        code = self._process.poll()
        detail = ""
        if self._process.stderr is not None:
            try:
                detail = self._process.stderr.read().decode("utf-8", errors="replace").strip()
            except OSError:
                pass
        reason = detail or (str(cause) if cause else f"FFmpeg exited with status {code}")
        permission_hint = " Ensure your user can write to the node, usually through the video group, then sign in again." if "permission denied" in reason.casefold() else " Check device permissions, advertised format and whether another application is writing to it."
        return f"FFmpeg could not deliver frames to {self._device} in {self._width}x{self._height} {self._pixel_format} mode.{permission_hint} {reason}"

    def release(self) -> None:
        process = self._process
        if process.stdin is not None and not process.stdin.closed:
            try:
                process.stdin.close()
            except OSError:
                pass
        try:
            process.wait(timeout=5)
        except subprocess.TimeoutExpired:
            process.terminate()
            try:
                process.wait(timeout=1)
            except subprocess.TimeoutExpired:
                process.kill()
                process.wait()
        if process.stderr is not None:
            process.stderr.close()
