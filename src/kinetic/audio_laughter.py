"""Opt-in, local microphone laughter scoring through MediaPipe AudioClassifier."""

from __future__ import annotations

import os
import queue
import threading
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any, Protocol
from urllib.request import urlopen

import numpy as np

LAUGHTER_LABELS = frozenset({"laughter", "giggle", "chuckle"})
YAMNET_MODEL_URL = "https://storage.googleapis.com/mediapipe-models/audio_classifier/yamnet/float32/1/yamnet.tflite"


def ensure_yamnet_model(path: Path | None = None) -> Path:
    """Fetch the versioned local classifier only after audio was explicitly enabled."""
    if path is None:
        from .profiles import data_directory

        path = data_directory() / "models" / "yamnet.tflite"
    if path.is_file() and 1_000_000 <= path.stat().st_size <= 40_000_000:
        return path
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(path.suffix + ".download")
    try:
        with urlopen(YAMNET_MODEL_URL, timeout=30) as response, temp.open("wb") as output:
            total = 0
            while block := response.read(1024 * 1024):
                total += len(block)
                if total > 40_000_000:
                    raise ValueError("YAMNet model download exceeds the expected size limit")
                output.write(block)
        if total < 1_000_000:
            raise ValueError("YAMNet model download is incomplete")
        os.replace(temp, path)
    finally:
        temp.unlink(missing_ok=True)
    return path


class AudioInput(Protocol):
    def start(self) -> None: ...
    def stop(self) -> None: ...
    def close(self) -> None: ...


def laughter_score(classifications: Any) -> float:
    """Return the strongest laughter category from a MediaPipe result."""
    values: list[float] = []
    for group in classifications or ():
        for item in getattr(group, "categories", ()):
            name = (getattr(item, "category_name", "") or getattr(item, "display_name", "")).casefold()
            if name in LAUGHTER_LABELS:
                values.append(float(item.score))
    return max(0.0, min(1.0, max(values, default=0.0)))


class AudioLaughterWorker:
    """Capture shared-system microphone audio without blocking PortAudio callbacks.

    The instance is created only after the user enables microphone-assisted
    detection. PortAudio's default Linux host backend opens a shared PipeWire or
    PulseAudio input stream; audio data is not written to disk.
    """

    SAMPLE_RATE = 16_000
    BLOCK_FRAMES = 8_000

    def __init__(
        self,
        model_path: Path,
        on_score: Callable[[float, float], None],
        on_error: Callable[[str], None] | None = None,
        *,
        classifier: Any | None = None,
        stream_factory: Callable[..., AudioInput] | None = None,
    ) -> None:
        self._on_score = on_score
        self._on_error = on_error or (lambda _message: None)
        self._queue: queue.Queue[tuple[np.ndarray, float]] = queue.Queue(maxsize=2)
        self._stop = threading.Event()
        self.dropped_blocks = 0
        self._classifier = classifier or self._make_classifier(model_path, self.accept_result)
        if stream_factory is None:
            self._stream_factory, self._input_device = self._make_stream_factory()
        else:
            self._stream_factory, self._input_device = stream_factory, None
        self._worker = threading.Thread(target=self._run, name="kinetic-audio-classifier", daemon=True)
        self._worker.start()
        try:
            self._stream = self._stream_factory(
                samplerate=self.SAMPLE_RATE,
                channels=1,
                dtype="float32",
                blocksize=self.BLOCK_FRAMES,
                device=self._input_device,
                callback=self._on_audio,
            )
            self._stream.start()
        except Exception:
            self._stop.set()
            self._worker.join(timeout=2.0)
            self._classifier.close()
            raise

    @staticmethod
    def _make_classifier(model_path: Path, callback: Callable[[Any, int], None]) -> Any:
        from mediapipe.tasks.python.audio import (
            AudioClassifier,
            AudioClassifierOptions,
            RunningMode,
        )
        from mediapipe.tasks.python.core.base_options import BaseOptions

        options = AudioClassifierOptions(
            base_options=BaseOptions(model_asset_path=str(model_path)),
            running_mode=RunningMode.AUDIO_STREAM,
            max_results=3,
            category_allowlist=["Laughter", "Giggle", "Chuckle"],
            result_callback=callback,
        )
        return AudioClassifier.create_from_options(options)

    @staticmethod
    def _make_stream_factory() -> tuple[Callable[..., AudioInput], int]:
        import sounddevice as sd
        host_apis = sd.query_hostapis()
        shared_host_apis = {
            index for index, info in enumerate(host_apis)
            if str(info["name"]).casefold() in {"pulseaudio", "pipewire"}
        }
        if not shared_host_apis:
            raise RuntimeError(
                "Shared microphone access requires the PipeWire or PulseAudio PortAudio host API; "
                "no exclusive ALSA fallback is opened."
            )
        input_devices = [
            (index, device)
            for index, device in enumerate(sd.query_devices())
            if int(device["hostapi"]) in shared_host_apis and int(device["max_input_channels"]) > 0
        ]
        if not input_devices:
            raise RuntimeError("No microphone input device is available through PipeWire/PulseAudio.")
        default_input = int(sd.default.device[0]) if sd.default.device[0] is not None else -1
        device_index = next(
            (index for index, _device in input_devices if index == default_input),
            next(
                (index for index, device in input_devices if str(device["name"]).casefold() == "default"),
                input_devices[0][0],
            ),
        )
        return sd.InputStream, device_index

    def _on_audio(self, input_data: np.ndarray, _frames: int, _time_info: object, status: object) -> None:
        if status:
            self._on_error(f"Microphone stream status: {status}")
        block = np.asarray(input_data, dtype=np.float32).reshape(-1).copy()
        timestamp = time.monotonic()
        try:
            self._queue.put_nowait((block, timestamp))
        except queue.Full:
            try:
                self._queue.get_nowait()
            except queue.Empty:
                pass
            self.dropped_blocks += 1
            try:
                self._queue.put_nowait((block, timestamp))
            except queue.Full:
                self.dropped_blocks += 1

    def _run(self) -> None:
        from mediapipe.tasks.python.components.containers.audio_data import AudioData

        last_timestamp_ms = -1
        while not self._stop.is_set():
            try:
                block, captured_at = self._queue.get(timeout=0.1)
            except queue.Empty:
                continue
            timestamp_ms = max(int(captured_at * 1000), last_timestamp_ms + 1)
            last_timestamp_ms = timestamp_ms
            try:
                audio_data = AudioData.create_from_array(block, sample_rate=self.SAMPLE_RATE)
                self._classifier.classify_async(audio_data, timestamp_ms)
            except (RuntimeError, ValueError, TypeError) as exc:
                self._on_error(f"Local audio classification failed: {exc}")

    def accept_result(self, result: Any, timestamp_ms: int) -> None:
        self._on_score(laughter_score(getattr(result, "classifications", ())), timestamp_ms / 1000)

    def close(self) -> None:
        self._stop.set()
        stream = getattr(self, "_stream", None)
        if stream is not None:
            stream.stop()
            stream.close()
        self._worker.join(timeout=3.0)
        self._classifier.close()
