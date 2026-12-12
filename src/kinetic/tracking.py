"""MediaPipe hand tracking backends with bounded asynchronous result delivery."""

from __future__ import annotations

import threading
import time
from collections.abc import Callable
from typing import Any, NamedTuple, Protocol

from mediapipe.tasks.python import BaseOptions, vision


class HandDetection(NamedTuple):
    timestamp_ms: int
    landmarks: list[Any]
    inference_ms: float


class HandBackend(Protocol):
    def submit(self, image: Any, timestamp_ms: int) -> HandDetection | None: ...
    def poll(self) -> HandDetection | None: ...
    def close(self) -> None: ...


class MediaPipeHandBackend:
    """Use VIDEO synchronously or LIVE_STREAM with one latest-result slot."""

    MAX_PENDING_TIMESTAMPS = 64

    def __init__(
        self,
        model_asset_path: str,
        inference_mode: str = "video",
        delegate: str = "cpu",
        tracker_factory: Callable[[Any], Any] | None = None,
    ):
        if inference_mode not in ("video", "live"):
            raise ValueError(f"Unsupported hand inference mode: {inference_mode}")
        if delegate not in ("cpu", "gpu"):
            raise ValueError(f"Unsupported MediaPipe delegate: {delegate}")
        self.inference_mode = inference_mode
        self._lock = threading.Lock()
        self._submitted_at: dict[int, float] = {}
        self._latest: HandDetection | None = None
        self._last_polled_timestamp = -1
        self._submitted = 0
        self._callbacks = 0
        self._replaced_results = 0
        self._evicted_timestamps = 0
        running_mode = vision.RunningMode.LIVE_STREAM if inference_mode == "live" else vision.RunningMode.VIDEO
        options = vision.HandLandmarkerOptions(
            base_options=BaseOptions(
                model_asset_path=model_asset_path,
                delegate=BaseOptions.Delegate.GPU if delegate == "gpu" else BaseOptions.Delegate.CPU,
            ),
            running_mode=running_mode,
            num_hands=1,
            result_callback=self._on_result if inference_mode == "live" else None,
        )
        factory = tracker_factory or vision.HandLandmarker.create_from_options
        self._tracker = factory(options)

    def submit(self, image: Any, timestamp_ms: int) -> HandDetection | None:
        with self._lock:
            self._submitted += 1
        if self.inference_mode == "video":
            started = time.monotonic()
            result = self._tracker.detect_for_video(image, timestamp_ms)
            elapsed_ms = (time.monotonic() - started) * 1000
            with self._lock:
                self._callbacks += 1
            return HandDetection(
                timestamp_ms,
                result.hand_landmarks[0] if result.hand_landmarks else [],
                elapsed_ms,
            )

        with self._lock:
            self._submitted_at[timestamp_ms] = time.monotonic()
            if len(self._submitted_at) > self.MAX_PENDING_TIMESTAMPS:
                oldest = min(self._submitted_at)
                del self._submitted_at[oldest]
                self._evicted_timestamps += 1
        try:
            self._tracker.detect_async(image, timestamp_ms)
        except Exception:
            with self._lock:
                self._submitted_at.pop(timestamp_ms, None)
            raise
        return None

    def _on_result(self, result: Any, _image: Any, timestamp_ms: int) -> None:
        completed_at = time.monotonic()
        with self._lock:
            submitted_at = self._submitted_at.pop(timestamp_ms, None)
            latency = (completed_at - submitted_at) * 1000 if submitted_at is not None else 0.0
            detection = HandDetection(
                timestamp_ms,
                result.hand_landmarks[0] if result.hand_landmarks else [],
                latency,
            )
            self._callbacks += 1
            if self._latest is not None and self._latest.timestamp_ms > self._last_polled_timestamp:
                self._replaced_results += 1
            self._latest = detection

    def poll(self) -> HandDetection | None:
        with self._lock:
            if self._latest is None or self._latest.timestamp_ms <= self._last_polled_timestamp:
                return None
            self._last_polled_timestamp = self._latest.timestamp_ms
            return self._latest

    @property
    def stats(self) -> dict[str, int]:
        with self._lock:
            return {
                "submitted": self._submitted,
                "callbacks": self._callbacks,
                "pending": len(self._submitted_at),
                "unreturned_requests": max(0, self._submitted - self._callbacks - len(self._submitted_at)),
                "replaced_results": self._replaced_results,
                "evicted_timestamps": self._evicted_timestamps,
            }

    def close(self) -> None:
        self._tracker.close()
