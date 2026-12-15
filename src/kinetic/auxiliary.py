"""Latest-frame, independently scheduled face and body inference worker."""

from __future__ import annotations

import math
import threading
import time
from collections import deque
from dataclasses import dataclass
from typing import Any, Protocol

import cv2
import mediapipe as mp
import numpy as np
from mediapipe.tasks.python import BaseOptions, vision


class Analyzer(Protocol):
    def detect_for_video(self, image: Any, timestamp_ms: int) -> Any: ...
    def close(self) -> None: ...


@dataclass(frozen=True)
class FaceSignals:
    eye_openness: float
    mouth_openness: float
    smile_blendshape: float
    left_wink: bool
    right_wink: bool
    eyebrow_raise: float
    head_pitch: float | None
    head_yaw: float | None
    head_nod: bool
    head_shake: bool
    experimental_laughter_score: float
    surprise: float = 0.0
    frown: float = 0.0
    cheek_puff: float = 0.0
    eyes_closed: float = 0.0
    blendshapes: tuple[tuple[str, float], ...] = ()


@dataclass(frozen=True)
class AuxiliarySnapshot:
    sequence: int
    pose_landmarks: tuple[Any, ...] | None = None
    pose_timestamp_ms: int = -1
    pose_inference_ms: float = 0.0
    face_landmarks: tuple[Any, ...] | None = None
    face_timestamp_ms: int = -1
    face_inference_ms: float = 0.0
    face_signals: FaceSignals | None = None


def face_signals(
    result: Any,
    timestamp_ms: int,
    history: deque[tuple[int, float, float, float, float, float]],
) -> FaceSignals:
    """Extract observable landmarks/blendshape values without inferring emotion."""
    blend: dict[str, float] = {}
    if result.face_blendshapes:
        blend = {item.category_name: float(item.score) for item in result.face_blendshapes[0]}
    left_blink = blend.get("eyeBlinkLeft", 0.0)
    right_blink = blend.get("eyeBlinkRight", 0.0)
    jaw = blend.get("jawOpen", 0.0)
    smile = (blend.get("mouthSmileLeft", 0.0) + blend.get("mouthSmileRight", 0.0)) / 2
    brow = max(blend.get("browInnerUp", 0.0), blend.get("browOuterUpLeft", 0.0), blend.get("browOuterUpRight", 0.0))
    frown = max(blend.get("mouthFrownLeft", 0.0), blend.get("mouthFrownRight", 0.0))
    surprise = max(blend.get("eyeWideLeft", 0.0), blend.get("eyeWideRight", 0.0), blend.get("browInnerUp", 0.0))
    cheek_puff = blend.get("cheekPuff", 0.0)

    pitch: float | None = None
    yaw: float | None = None
    if result.facial_transformation_matrixes:
        matrix = np.asarray(result.facial_transformation_matrixes[0].data, dtype=np.float64).reshape(4, 4)
        pitch = math.atan2(-matrix[1, 2], math.hypot(matrix[1, 0], matrix[1, 1]))
        yaw = math.atan2(matrix[0, 2], matrix[2, 2])

    nose_x = nose_y = 0.0
    if result.face_landmarks:
        nose = result.face_landmarks[0][1]
        nose_x, nose_y = float(nose.x), float(nose.y)
    now_ms = timestamp_ms
    history.append((now_ms, nose_x, nose_y, max(jaw, smile), pitch or 0.0, yaw or 0.0))
    while history and now_ms - history[0][0] > 1000:
        history.popleft()
    recent = [item for item in history if now_ms - item[0] <= 600]
    motion = math.hypot(nose_x - recent[0][1], nose_y - recent[0][2]) if len(recent) > 1 else 0.0
    expression_change = abs(max(jaw, smile) - recent[0][3]) if recent else 0.0
    temporal = min(1.0, (motion / 0.015 + expression_change / 0.5) / 2)
    laughter_score = min(jaw, smile) * temporal
    nod = False
    shake = False
    if len(recent) >= 3 and pitch is not None and yaw is not None:
        pitch_values = [item[4] for item in recent]
        yaw_values = [item[5] for item in recent]
        pitch_swing = max(pitch_values) - min(pitch_values)
        yaw_swing = max(yaw_values) - min(yaw_values)
        nod = pitch_swing > 0.3 and abs(pitch_values[-1] - pitch_values[0]) < pitch_swing * 0.7
        shake = yaw_swing > 0.3 and abs(yaw_values[-1] - yaw_values[0]) < yaw_swing * 0.7
    return FaceSignals(
        eye_openness=1.0 - (left_blink + right_blink) / 2,
        mouth_openness=jaw,
        smile_blendshape=smile,
        left_wink=left_blink > 0.65 and right_blink < 0.25,
        right_wink=right_blink > 0.65 and left_blink < 0.25,
        eyebrow_raise=brow,
        head_pitch=pitch,
        head_yaw=yaw,
        head_nod=nod,
        head_shake=shake,
        experimental_laughter_score=laughter_score,
        surprise=surprise,
        frown=frown,
        cheek_puff=cheek_puff,
        eyes_closed=max(left_blink, right_blink),
        blendshapes=tuple(sorted(blend.items())),
    )


class AuxiliaryTracker:
    """Run optional pose/face analyzers on a bounded latest-frame worker."""

    def __init__(
        self,
        pose_model_path: str | None = None,
        face_model_path: str | None = None,
        body_fps: float = 6.0,
        face_fps: float = 10.0,
        pose_tracker: Analyzer | None = None,
        face_tracker: Analyzer | None = None,
    ):
        if body_fps <= 0 or face_fps <= 0:
            raise ValueError("auxiliary tracking rates must be positive")
        self.body_period = 1.0 / body_fps
        self.face_period = 1.0 / face_fps
        self.pose_tracker = pose_tracker or self._make_pose(pose_model_path)
        self.face_tracker = face_tracker or self._make_face(face_model_path)
        self._condition = threading.Condition()
        self._stopping = False
        self._frame: tuple[int, np.ndarray, int] | None = None
        self._submitted = 0
        self._processed = -1
        self._dropped = 0
        self._latest: AuxiliarySnapshot | None = None
        self._error: str | None = None
        self._last_pose_at = -math.inf
        self._last_face_at = -math.inf
        self._face_history: deque[tuple[int, float, float, float, float, float]] = deque()
        self._thread = threading.Thread(target=self._run, name="kinetic-auxiliary", daemon=True)
        self._thread.start()

    @staticmethod
    def _make_pose(path: str | None) -> Analyzer | None:
        if path is None:
            return None
        return vision.PoseLandmarker.create_from_options(vision.PoseLandmarkerOptions(
            base_options=BaseOptions(model_asset_path=path),
            running_mode=vision.RunningMode.VIDEO,
            min_pose_detection_confidence=0.7,
        ))

    @staticmethod
    def _make_face(path: str | None) -> Analyzer | None:
        if path is None:
            return None
        return vision.FaceLandmarker.create_from_options(vision.FaceLandmarkerOptions(
            base_options=BaseOptions(model_asset_path=path),
            running_mode=vision.RunningMode.VIDEO,
            num_faces=1,
            output_face_blendshapes=True,
            output_facial_transformation_matrixes=True,
        ))

    @property
    def stats(self) -> dict[str, int]:
        with self._condition:
            return {"submitted": self._submitted, "processed": self._processed, "dropped": self._dropped}

    def submit(self, bgr_frame: np.ndarray, sequence: int, timestamp_ms: int) -> None:
        owned = bgr_frame.copy()
        with self._condition:
            if self._frame is not None and self._frame[0] > self._processed:
                self._dropped += 1
            self._frame = (sequence, owned, timestamp_ms)
            self._submitted += 1
            self._condition.notify()

    def poll(self) -> AuxiliarySnapshot | None:
        with self._condition:
            return self._latest

    @property
    def error(self) -> str | None:
        with self._condition:
            return self._error

    def _run(self) -> None:
        while True:
            with self._condition:
                while not self._stopping and (self._frame is None or self._frame[0] <= self._processed):
                    self._condition.wait()
                if self._stopping:
                    return
                frame_data = self._frame
                if frame_data is None:
                    continue
                sequence, frame, timestamp_ms = frame_data
                self._processed = sequence
            t = timestamp_ms / 1000
            pose_landmarks = None
            pose_timestamp = -1
            pose_ms = 0.0
            face_landmarks = None
            face_timestamp = -1
            face_ms = 0.0
            signals = None
            try:
                image = mp.Image(image_format=mp.ImageFormat.SRGB, data=cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
                if self.pose_tracker is not None and t - self._last_pose_at >= self.body_period:
                    started = time.monotonic()
                    result = self.pose_tracker.detect_for_video(image, timestamp_ms)
                    pose_ms = (time.monotonic() - started) * 1000
                    pose_landmarks = tuple(result.pose_landmarks[0]) if result.pose_landmarks else None
                    pose_timestamp = timestamp_ms
                    self._last_pose_at = t
                if self.face_tracker is not None and t - self._last_face_at >= self.face_period:
                    started = time.monotonic()
                    result = self.face_tracker.detect_for_video(image, timestamp_ms)
                    face_ms = (time.monotonic() - started) * 1000
                    face_landmarks = tuple(result.face_landmarks[0]) if result.face_landmarks else None
                    face_timestamp = timestamp_ms
                    if face_landmarks:
                        signals = face_signals(result, timestamp_ms, self._face_history)
                    else:
                        self._face_history.clear()
                    self._last_face_at = t
                with self._condition:
                    self._error = None
            except (RuntimeError, ValueError, TypeError, IndexError, cv2.error) as exc:
                with self._condition:
                    self._error = f"Auxiliary tracking failed: {exc}"
            snapshot = AuxiliarySnapshot(
                sequence,
                pose_landmarks,
                pose_timestamp,
                pose_ms,
                face_landmarks,
                face_timestamp,
                face_ms,
                signals,
            )
            with self._condition:
                self._latest = snapshot

    def close(self) -> None:
        with self._condition:
            self._stopping = True
            self._condition.notify_all()
        self._thread.join(timeout=3.0)
        if self._thread.is_alive():
            return
        if self.pose_tracker is not None:
            self.pose_tracker.close()
        if self.face_tracker is not None:
            self.face_tracker.close()
