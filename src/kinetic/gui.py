"""PySide6/Qt Quick desktop shell with inference isolated on a worker thread."""

from __future__ import annotations

import argparse
import logging
import signal
import threading
import time
from collections.abc import Sequence
from concurrent.futures import Future
from pathlib import Path
from typing import Any, cast

import cv2
import mediapipe as mp
import numpy as np
from mediapipe.tasks.python import vision
from PySide6.QtCore import Property, QObject, QSize, Qt, QThread, QTimer, QUrl, Signal, Slot
from PySide6.QtGui import QColor, QIcon, QImage, QPainter, QPen, QPixmap
from PySide6.QtQml import QQmlApplicationEngine
from PySide6.QtQuick import QQuickImageProvider, QQuickWindow
from PySide6.QtWidgets import QApplication, QMenu, QSystemTrayIcon

from .audio_laughter import AudioLaughterWorker, ensure_yamnet_model
from .auxiliary import AuxiliaryTracker
from .camera import LatestFrameCamera
from .camera_controls import (
    CameraControlError,
    apply_stable_rate_preset,
    query_controls,
    query_modes,
    set_control,
)
from .expression_engine import ExpressionEngine, LaughterMode
from .frames import FrameStream
from .gesture_engine import GestureRecognizer, gesture_confidences
from .gestures import Controller, analyse, apply_preset
from .global_shortcut import GlobalEmergencyShortcut
from .metrics import (
    GpuUtilizationSampler,
    percentile,
    process_cpu_percent,
    process_cpu_ticks,
    process_resident_memory_mb,
)
from .profiles import Profile, ProfileManager
from .reaction_rules import canonical_trigger_name
from .reaction_runtime import ReactionRuntime
from .reactions import FaceAnchor, ReactionEvent
from .tracking import HandDetection, MediaPipeHandBackend
from .virtual_camera import discover_devices
from .vmouse import NullMouse, VirtualMouse

logger = logging.getLogger(__name__)


def _connection_pairs(items) -> list[list[int]]:
    return [[int(item.start), int(item.end)] for item in items]


HAND_CONNECTIONS = _connection_pairs(vision.HandLandmarksConnections.HAND_CONNECTIONS)
BODY_CONNECTIONS = _connection_pairs(vision.PoseLandmarksConnections.POSE_LANDMARKS)
FACE_CONNECTIONS = _connection_pairs(vision.FaceLandmarksConnections.FACE_LANDMARKS_CONTOURS)


def _face_anchor_points(face_landmarks: Sequence[Any]) -> tuple[FaceAnchor, ...]:
    """Map one MediaPipe face's landmark sequence into stable effect anchors."""
    anchors: list[FaceAnchor] = []
    if len(face_landmarks) > 263:
        anchors.append(FaceAnchor(
            "eyes",
            (float(face_landmarks[33].x) + float(face_landmarks[263].x)) / 2,
            (float(face_landmarks[33].y) + float(face_landmarks[263].y)) / 2,
        ))
    if len(face_landmarks) > 10:
        anchors.append(FaceAnchor("forehead", float(face_landmarks[10].x), float(face_landmarks[10].y)))
    if len(face_landmarks) > 1:
        anchors.append(FaceAnchor("nose", float(face_landmarks[1].x), float(face_landmarks[1].y)))
    return tuple(anchors)


def _numeric(value: object, default: float = 0.0) -> float:
    return float(value) if isinstance(value, (int, float)) else default


def _integer(value: object, default: int = -1) -> int:
    return int(value) if isinstance(value, (int, float)) else default


class FrameProvider(QQuickImageProvider):
    def __init__(self) -> None:
        super().__init__(QQuickImageProvider.Image)  # type: ignore[attr-defined]
        self._lock = threading.Lock()
        self._frame = QImage()

    def set_frame(self, frame: QImage) -> None:
        with self._lock:
            # QImage is implicitly shared. The published image is immutable, so
            # retaining it here avoids another full-frame memcpy per camera tick.
            self._frame = frame

    def requestImage(self, _image_id: str, size: QSize, requested_size: QSize) -> QImage:
        with self._lock:
            frame = self._frame
        if size is not None:
            size.setWidth(frame.width())
            size.setHeight(frame.height())
        return frame


class LatestMailbox:
    """One-slot cross-thread handoff; newer frames replace stale pending frames."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._version = 0
        self._value: object | None = None

    def publish(self, value: object) -> None:
        with self._lock:
            self._version += 1
            self._value = value

    def snapshot(self) -> tuple[int, object | None]:
        with self._lock:
            return self._version, self._value


class TrackingWorker(QObject):
    reaction_event_ready = Signal(object)
    overlays_ready = Signal(object)
    metrics_ready = Signal(object)
    error = Signal(str)
    stopped = Signal()
    control_state_changed = Signal(bool)
    set_control_requested = Signal(bool)
    set_smoothing_requested = Signal(str)
    set_preset_requested = Signal(str)
    set_inference_mode_requested = Signal(str)
    set_modules_requested = Signal(bool, bool)
    configure_camera_requested = Signal(str, int, int, int, str)
    set_profile_requested = Signal(object)
    set_delegate_requested = Signal(str)
    set_camera_control_requested = Signal(str, int)
    set_laughter_mode_requested = Signal(str)
    set_microphone_requested = Signal(bool)
    stable_rate_requested = Signal()
    camera_capabilities_ready = Signal(object)
    stop_requested = Signal()

    def __init__(
        self,
        camera_name: str,
        width: int,
        height: int,
        fps: int,
        profile: Profile,
        preview_mailbox: LatestMailbox,
        reaction_input_mailbox: LatestMailbox,
    ):
        super().__init__()
        self.camera_name = camera_name
        self.width, self.height, self.fps = width, height, fps
        self.profile = profile
        self.preview_mailbox = preview_mailbox
        self.reaction_input_mailbox = reaction_input_mailbox
        self.delegate = "cpu"
        self.inference_mode = "video"
        self.pixel_format = "auto"
        self._timer: QTimer | None = None
        self._camera = None
        self._pixel_format = "auto"
        self._hands = None
        self._auxiliary = None
        self._frame_stream = FrameStream()
        self._mouse = NullMouse()
        self._controller = Controller(self._mouse)
        self._recognizer = GestureRecognizer(config=self._controller.cfg)
        self._sequence = 0
        self._last_timestamp = -1
        self._last_metrics_at = time.monotonic()
        self._inference_times: list[float] = []
        self._processing_times: list[float] = []
        self._inference_count = 0
        self._control_enabled = False
        self._pose_fps = 0.0
        self._face_fps = 0.0
        self._closed = False
        self._events: list[str] = []
        self._body_points: list[dict[str, float]] = []
        self._face_points: list[dict[str, float]] = []
        self._gesture_summary = "Waiting for hands"
        self._gesture_confidence = 0.0
        self._tracked_hands: set[str] = set()
        self._auxiliary_key: tuple[bool, bool] = (False, False)
        self._last_detection: HandDetection | None = None
        self._last_detection_at = 0.0
        self._last_hand_points: list[dict[str, float]] = []
        self._last_hands_data: list[dict[str, object]] = []
        self._last_gesture = ""
        self._last_gesture_confidence = 0.0
        self._gesture_activation_times: list[float] = []
        self._cursor_count_at_window_start = 0
        self._tracking_subscription = None
        self._preview_subscription = None
        self._dispatch_thread: threading.Thread | None = None
        self._preview_thread: threading.Thread | None = None
        self._stream_stopping = threading.Event()
        self._expressions = ExpressionEngine()
        self._last_face_timestamp = -1
        self._body_pose_active = False
        self._expression_scores: dict[str, float] = {}
        self._expression_lock = threading.Lock()
        self._audio_worker: AudioLaughterWorker | None = None
        self._audio_setup_thread: threading.Thread | None = None
        self._microphone_enabled = False
        self._laughter_mode = LaughterMode.CAMERA_ONLY

    @Slot()
    def start(self) -> None:
        try:
            from .app import model_path

            self._camera = LatestFrameCamera(
                self.camera_name, self.width, self.height, self.fps, pixel_format=self.pixel_format
            )
            self._frame_stream = FrameStream()
            self._tracking_subscription = self._frame_stream.subscribe()
            self._preview_subscription = self._frame_stream.subscribe()
            self._stream_stopping.clear()
            self._dispatch_thread = threading.Thread(target=self._dispatch_frames, name="kinetic-gui-dispatch", daemon=True)
            self._preview_thread = threading.Thread(target=self._preview_frames, name="kinetic-gui-preview", daemon=True)
            self._dispatch_thread.start()
            self._preview_thread.start()
            if self.profile.tracking.hands:
                self._hands = MediaPipeHandBackend(model_path("hand_landmarker.task"), "video", self.delegate)
            self._configure_auxiliary(model_path)
            self._refresh_camera_capabilities()
            apply_preset(self._controller.cfg, self.profile.cursor_preset)
            self._controller.set_smoothing(self._controller.cfg.smoothing)
            self._timer = QTimer(self)
            self._timer.setInterval(1)
            self._timer.timeout.connect(self._tick)
            self._timer.start()
        except (Exception, SystemExit) as exc:  # noqa: BLE001 - camera open raises SystemExit.
            self.error.emit(str(exc))
            self.stop()

    @Slot(bool)
    def set_control_enabled(self, enabled: bool) -> None:
        if enabled == self._control_enabled:
            return
        if enabled:
            try:
                mouse = VirtualMouse()
                self._controller = Controller(mouse)
                apply_preset(self._controller.cfg, self.profile.cursor_preset)
                self._controller.set_smoothing(self._controller.cfg.smoothing)
                self._mouse = mouse
                self._control_enabled = True
            except Exception as exc:  # noqa: BLE001 - uinput initialization is backend-specific.
                self._control_enabled = False
                self.error.emit(f"Could not enable desktop control: {exc}")
        else:
            try:
                self._controller.lost()
                self._mouse.close()
            finally:
                self._mouse = NullMouse()
                self._controller = Controller(self._mouse)
                self._control_enabled = False
        self.control_state_changed.emit(self._control_enabled)

    @Slot(str)
    def set_smoothing(self, algorithm: str) -> None:
        if algorithm not in ("raw", "one-euro", "ema", "kalman"):
            return
        self._controller.set_smoothing(algorithm)

    @Slot(str)
    def set_preset(self, preset: str) -> None:
        if preset not in ("precision", "balanced", "responsive", "raw"):
            return
        self.profile.cursor_preset = preset
        apply_preset(self._controller.cfg, preset)
        self._controller.set_smoothing(self._controller.cfg.smoothing)

    @Slot(str, int)
    def set_camera_control(self, name: str, value: int) -> None:
        try:
            set_control(self.camera_name, name, value)
            self._refresh_camera_capabilities()
        except CameraControlError as exc:
            self.error.emit(str(exc))

    @Slot()
    def apply_stable_rate(self) -> None:
        try:
            apply_stable_rate_preset(self.camera_name)
            self._refresh_camera_capabilities()
        except CameraControlError as exc:
            self.error.emit(str(exc))

    @Slot(str, int, int, int, str)
    def configure_camera(self, name: str, width: int, height: int, fps: int, pixel_format: str) -> None:
        self.camera_name = name
        self.width, self.height, self.fps = width, height, fps
        self.pixel_format = pixel_format
        self.restart()

    @Slot(bool, bool)
    def set_tracking_modules(self, body: bool, face: bool) -> None:
        self.profile.tracking.body = body
        self.profile.tracking.face = face
        from .app import model_path
        self._configure_auxiliary(model_path)

    @Slot(object)
    def set_profile(self, profile: Profile) -> None:
        previous_hands = self.profile.tracking.hands
        self.profile = profile
        apply_preset(self._controller.cfg, self.profile.cursor_preset)
        self._controller.set_smoothing(self._controller.cfg.smoothing)
        if previous_hands != self.profile.tracking.hands:
            if self._hands is not None:
                self._hands.close()
                self._hands = None
            if self.profile.tracking.hands:
                from .app import model_path
                self._hands = MediaPipeHandBackend(model_path("hand_landmarker.task"), "video", self.delegate)
        from .app import model_path
        self._configure_auxiliary(model_path)

    @Slot(str)
    def set_laughter_mode(self, mode: str) -> None:
        try:
            self._laughter_mode = LaughterMode(mode)
        except ValueError:
            return
        with self._expression_lock:
            self._expressions.set_laughter_mode(self._laughter_mode)

    @Slot(bool)
    def set_microphone_enabled(self, enabled: bool) -> None:
        if enabled == self._microphone_enabled:
            return
        self._microphone_enabled = enabled
        if not enabled:
            worker, self._audio_worker = self._audio_worker, None
            if worker is not None:
                worker.close()
            return
        if self._laughter_mode == LaughterMode.CAMERA_ONLY:
            self.error.emit("Select Audio Only or Camera + Audio before enabling microphone analysis.")
            self._microphone_enabled = False
            return
        if self._audio_setup_thread is not None and self._audio_setup_thread.is_alive():
            return

        def setup_audio() -> None:
            try:
                path = ensure_yamnet_model()
                worker = AudioLaughterWorker(path, self._on_audio_score, self.error.emit)
                if self._microphone_enabled:
                    self._audio_worker = worker
                else:
                    worker.close()
            except (OSError, RuntimeError, ValueError, ImportError) as exc:
                self._microphone_enabled = False
                self.error.emit(f"Microphone laughter detection unavailable: {exc}")

        self._audio_setup_thread = threading.Thread(target=setup_audio, name="kinetic-audio-setup", daemon=True)
        self._audio_setup_thread.start()

    def _on_audio_score(self, score: float, timestamp: float) -> None:
        with self._expression_lock:
            events = self._expressions.update_audio(score, timestamp)
        for detected in events:
            name = "laughter" if detected.name in ("laughter", "laughter_combined") else detected.name
            self.reaction_event_ready.emit(ReactionEvent(
                name, "audio" if detected.source == "audio" else "expression",
                "start" if detected.active else "end", detected.timestamp, detected.confidence,
            ))

    @Slot(str)
    def set_delegate(self, delegate: str) -> None:
        if delegate not in ("cpu", "gpu"):
            return
        if delegate == self.delegate:
            return
        self.delegate = delegate
        if self._hands is not None:
            self._hands.close()
            self._hands = None
        if self.profile.tracking.hands:
            from .app import model_path
            self._hands = MediaPipeHandBackend(model_path("hand_landmarker.task"), "video", self.delegate)

    @Slot()
    def restart(self) -> None:
        self._cleanup()
        self._closed = False
        self.start()

    @Slot()
    def _tick(self) -> None:
        if self._camera is None or self._tracking_subscription is None:
            return
        started = time.monotonic()
        try:
            captured = self._tracking_subscription.read(timeout=0)
        except TimeoutError:
            return
        except Exception as exc:  # noqa: BLE001 - camera backend errors vary by device/driver.
            self.error.emit(str(exc))
            return
        self._sequence = captured.sequence
        frame = cv2.flip(captured.image, 1)
        height, width = frame.shape[:2]
        timestamp = max(int(captured.captured_at * 1000), self._last_timestamp + 1)
        self._last_timestamp = timestamp
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
        inference_started = time.monotonic()
        detection = self._hands.submit(image, timestamp) if self._hands is not None else None
        if self._hands is not None:
            self._inference_times.append((time.monotonic() - inference_started) * 1000)
        if self._auxiliary is not None:
            self._auxiliary.submit(frame, self._sequence, timestamp)
        hand_points: list[dict[str, float]] = []
        hands_data: list[dict[str, object]] = []
        events: list[str] = []
        current_gesture = ""
        gesture_confidence = 0.0
        if detection is not None and detection.hands:
            hand_pose = analyse(detection.hands[0], width / height, self._controller.cfg)
            # Keep cursor diagnostics live even while desktop injection is off.
            # The default NullMouse makes this path observable without uinput.
            self._controller.update(hand_pose, timestamp / 1000)
            for index, landmarks in enumerate(detection.hands):
                if not landmarks:
                    continue
                identity = detection.handedness[index] if index < len(detection.handedness) else f"hand-{index}"
                pose = analyse(landmarks, width / height, self._controller.cfg)
                pose_points = [{"x": float(point.x), "y": float(point.y)} for point in landmarks]
                hand_points.extend(pose_points)
                recognized = self._recognizer.update(identity, pose, timestamp / 1000)
                active = next((event for event in reversed(recognized) if event.kind in ("start", "update", "trigger")), None)
                evidence = gesture_confidences(pose, self._recognizer.config)
                current_name, current_score = max(evidence.items(), key=lambda item: item[1])
                if active is not None:
                    current_name, current_score = active.gesture, active.confidence
                if current_score > gesture_confidence:
                    current_gesture, gesture_confidence = current_name, float(current_score)
                hands_data.append({
                    "id": identity,
                    "points": pose_points,
                    "gesture": current_name if current_score >= 0.4 else "",
                    "confidence": float(current_score),
                })
                for event in recognized:
                    phase = "start" if event.kind in ("start", "trigger") else event.kind
                    if phase in ("start", "update", "end"):
                        self.reaction_event_ready.emit(ReactionEvent(
                            event.gesture, "gesture", phase, timestamp / 1000,
                            min(1.0, max(0.0, float(event.confidence))),
                            (("hand_id", str(identity)),),
                        ))
                    if event.kind == "trigger":
                        events.append(f"{identity}: {event.gesture} ({event.confidence:.0%})")
            current_ids = {str(item["id"]) for item in hands_data}
            for missing_id in self._tracked_hands - current_ids:
                self._recognizer.lose_hand(missing_id, timestamp / 1000)
            self._tracked_hands = current_ids
        else:
            self._controller.lost()
            for missing_id in self._tracked_hands:
                self._recognizer.lose_hand(missing_id, timestamp / 1000)
            self._tracked_hands.clear()
        aux = self._auxiliary.poll() if self._auxiliary else None
        body_points = []
        face_points = []
        if aux and aux.pose_landmarks:
            body_points = [{"x": float(point.x), "y": float(point.y)} for point in aux.pose_landmarks]
            self._body_points = body_points
            if len(aux.pose_landmarks) > 16:
                shoulder_y = min(float(aux.pose_landmarks[11].y), float(aux.pose_landmarks[12].y))
                wrists_above = (
                    float(aux.pose_landmarks[15].y) < shoulder_y
                    and float(aux.pose_landmarks[16].y) < shoulder_y
                )
                if wrists_above != self._body_pose_active:
                    self._body_pose_active = wrists_above
                    self.reaction_event_ready.emit(ReactionEvent(
                        "hands_raised", "body", "start" if wrists_above else "end",
                        time.monotonic(), 0.8,
                    ))
        if aux and aux.face_landmarks:
            face_points = [{"x": float(point.x), "y": float(point.y)} for point in aux.face_landmarks]
            self._face_points = face_points
        if aux and aux.face_signals and aux.face_timestamp_ms != self._last_face_timestamp:
            self._last_face_timestamp = aux.face_timestamp_ms
            signals = aux.face_signals
            self._expression_scores = dict(signals.blendshapes) | {
                "smile": float(signals.smile_blendshape),
                "laughter": float(signals.experimental_laughter_score),
                "mouth_open": float(signals.mouth_openness),
                "surprise": float(signals.surprise),
                "raised_eyebrows": float(signals.eyebrow_raise),
                "left_wink": float(signals.left_wink),
                "right_wink": float(signals.right_wink),
                "eyes_closed": float(signals.eyes_closed),
                "frown": float(signals.frown),
                "cheek_puff": float(signals.cheek_puff),
                "head_nod": float(signals.head_nod),
                "head_shake": float(signals.head_shake),
            }
            with self._expression_lock:
                expression_events = self._expressions.update_camera(aux.face_signals, aux.face_timestamp_ms / 1000)
            for detected in expression_events:
                name = "laughter" if detected.name == "laughter" else detected.name
                self.reaction_event_ready.emit(ReactionEvent(
                    name, "expression", "start" if detected.active else "end",
                    detected.timestamp, detected.confidence,
                ))
        anchors: list[FaceAnchor] = []
        if detection is not None and detection.hands and detection.hands[0]:
            wrist = detection.hands[0][0]
            anchors.append(FaceAnchor("hand", float(wrist.x), float(wrist.y)))
        if aux and aux.face_landmarks:
            anchors.extend(_face_anchor_points(aux.face_landmarks))
        if aux and aux.pose_landmarks and len(aux.pose_landmarks) > 24:
            pose = aux.pose_landmarks
            anchors.append(FaceAnchor(
                "body",
                (float(pose[11].x) + float(pose[12].x) + float(pose[23].x) + float(pose[24].x)) / 4,
                (float(pose[11].y) + float(pose[12].y) + float(pose[23].y) + float(pose[24].y)) / 4,
            ))
        self.reaction_input_mailbox.publish((frame, captured.captured_at, tuple(anchors)))
        self._events = (events + self._events)[:40]
        self.overlays_ready.emit({
            "hand": hand_points,
            "hands": hands_data,
            "body": self._body_points,
            "face": self._face_points,
            "events": self._events,
            "gesture": current_gesture,
            "gesture_confidence": gesture_confidence,
            "expression_scores": self._expression_scores,
            "raw_cursor": (
                {"x": float(self._controller.raw_position[0]), "y": float(self._controller.raw_position[1])}
                if self._controller.raw_position is not None else None
            ),
            "filtered_cursor": (
                {"x": float(self._controller.filtered_position[0]), "y": float(self._controller.filtered_position[1])}
                if self._controller.filtered_position is not None else None
            ),
            "frame_age_ms": max(0.0, (time.monotonic() - captured.captured_at) * 1000),
        })
        self._processing_times.append((time.monotonic() - started) * 1000)
        self._inference_count += 1
        now = time.monotonic()
        if now - self._last_metrics_at >= 0.25:
            elapsed = now - self._last_metrics_at
            self.metrics_ready.emit({
                "capture_fps": float(self._camera.stats["capture_fps"] or 0.0),
                "tracking_fps": self._inference_count / elapsed,
                "latency_p95": float(np.percentile(self._inference_times, 95)) if self._inference_times else 0.0,
                "processing_p95": float(np.percentile(self._processing_times, 95)) if self._processing_times else 0.0,
                "cursor_update_fps": max(0, self._controller.cursor_update_count - self._cursor_count_at_window_start) / elapsed,
                "hand_points": hand_points,
                "body_points": body_points,
                "face_points": face_points,
                "events": self._events,
                "frame_age_ms": max(0.0, (time.monotonic() - captured.captured_at) * 1000),
                "profile": self.profile.name,
                "input_enabled": self._control_enabled,
                "camera": self._camera.actual_settings,
            })
            self._last_metrics_at = now
            self._cursor_count_at_window_start = self._controller.cursor_update_count
            self._inference_count = 0
            self._inference_times.clear()
            self._processing_times.clear()

    @Slot()
    def stop(self) -> None:
        self._cleanup()
        self.stopped.emit()

    def _cleanup(self) -> None:
        if self._closed:
            return
        self._closed = True
        if self._timer is not None:
            self._timer.stop()
            self._timer.deleteLater()
            self._timer = None
        try:
            self._controller.lost()
        except Exception:
            logger.exception("Error releasing controller state during GUI shutdown")
        try:
            self._mouse.close()
        except Exception:
            logger.exception("Error closing mouse device during GUI shutdown")
        if self._camera is not None:
            try:
                self._camera.close()
            except Exception:
                logger.exception("Error closing GUI camera")
        self._stream_stopping.set()
        self._frame_stream.close()
        for thread in (self._dispatch_thread, self._preview_thread):
            if thread is not None:
                thread.join(timeout=3.0)
                if thread.is_alive():
                    logger.error("GUI frame thread did not stop: %s", thread.name)
        for resource in (self._hands, self._auxiliary):
            if resource is not None:
                try:
                    resource.close()
                except Exception:
                    logger.exception("Error closing GUI tracking resource %r", resource)
        if self._audio_worker is not None:
            try:
                self._audio_worker.close()
            except Exception:
                logger.exception("Error closing local microphone classifier")
            self._audio_worker = None
        if self._audio_setup_thread is not None:
            self._audio_setup_thread.join(timeout=35.0)
            self._audio_setup_thread = None
        self._camera = self._hands = self._auxiliary = None
        self._auxiliary_key = (False, False)
        self._dispatch_thread = self._preview_thread = None
        self._tracking_subscription = self._preview_subscription = None
        self._mouse = NullMouse()
        self._controller = Controller(self._mouse)
        self._recognizer = GestureRecognizer(config=self._controller.cfg)
        self._control_enabled = False

    def _dispatch_frames(self) -> None:
        camera = self._camera
        stream = self._frame_stream
        if camera is None:
            return
        sequence = 0
        while not self._stream_stopping.is_set():
            try:
                captured = camera.read(sequence, timeout=0.2)
                sequence = captured.sequence
                stream.publish(captured)
            except TimeoutError:
                continue
            except (RuntimeError, ValueError):
                return

    def _preview_frames(self) -> None:
        subscription = self._preview_subscription
        if subscription is None:
            return
        while not self._stream_stopping.is_set():
            try:
                captured = subscription.read(timeout=0.2)
            except TimeoutError:
                continue
            except RuntimeError:
                return
            height, width = captured.image.shape[:2]
            image = QImage(
                captured.image.data, width, height, int(captured.image.strides[0]),
                QImage.Format.Format_BGR888,
            ).copy()
            self.preview_mailbox.publish((image, captured.captured_at))

    def _configure_auxiliary(self, model_path) -> None:
        key = (bool(self.profile.tracking.body), bool(self.profile.tracking.face))
        if key == self._auxiliary_key and (self._auxiliary is not None or not any(key)):
            return
        if self._auxiliary is not None:
            self._auxiliary.close()
            self._auxiliary = None
        self._auxiliary_key = key
        if self.profile.tracking.body or self.profile.tracking.face:
            self._auxiliary = AuxiliaryTracker(
                pose_model_path=model_path("pose_landmarker_lite.task") if self.profile.tracking.body else None,
                face_model_path=model_path("face_landmarker.task") if self.profile.tracking.face else None,
                body_fps=self._pose_fps or 6.0,
                face_fps=self._face_fps or 10.0,
            )

    def _refresh_camera_capabilities(self) -> None:
        try:
            modes = [
                {
                    "format": mode.pixel_format,
                    "width": mode.width,
                    "height": mode.height,
                    "fps": round(rate),
                    "label": f"{mode.width} × {mode.height} · {mode.pixel_format.upper()} · {rate:g} fps",
                }
                for mode in query_modes(self.camera_name)
                for rate in mode.rates
            ]
            controls = {
                name: {
                    "supported": item.supported,
                    "min": item.minimum,
                    "max": item.maximum,
                    "step": item.step,
                    "default": item.default,
                    "value": item.value,
                    "menu": item.menu,
                    "type": item.control_type,
                }
                for name, item in query_controls(self.camera_name).items()
            }
            actual = self._camera.actual_settings if self._camera is not None else {}
            self.camera_capabilities_ready.emit({"modes": modes, "controls": controls, "actual": actual})
        except CameraControlError as exc:
            self.error.emit(str(exc))


class GuiBackend(QObject):
    frame_version_changed = Signal()
    overlay_changed = Signal()
    metrics_changed = Signal()
    profile_changed = Signal()
    control_changed = Signal()
    error_changed = Signal()
    reactions_changed = Signal()
    reaction_config_changed = Signal()
    asset_import_finished = Signal(object)
    assets_changed = Signal()
    def __init__(self, provider: FrameProvider, args: argparse.Namespace, *, autostart: bool = True):
        super().__init__()
        self.provider = provider
        self._raw_preview_mailbox = LatestMailbox()
        self._processed_preview_mailbox = LatestMailbox()
        self._reaction_input_mailbox = LatestMailbox()
        self._last_raw_preview_version = 0
        self._last_processed_preview_version = 0
        self._last_reaction_input_version = 0
        self.args = args
        self.profiles = ProfileManager()
        self.profile = self.profiles.active
        if args.profile:
            self.profile = self.profiles.select(args.profile)
        self.camera_name = args.camera
        self._pixel_format = "auto"
        self._camera_modes: list[dict[str, object]] = []
        self._camera_controls: dict[str, dict[str, object]] = {}
        self._camera_mode_index = 0
        self._frame_version = 0
        self._capture_fps = 0.0
        self._tracking_fps = 0.0
        self._latency_p95 = 0.0
        self._processing_p95 = 0.0
        self._hand_points: list = []
        self._body_points: list = []
        self._face_points: list = []
        self._events: list[str] = []
        self._reaction_timeline: list[dict[str, object]] = []
        self._expression_scores: dict[str, float] = {}
        self._error = ""
        self._input_enabled = False
        self._camera_summary = "Waiting for camera negotiation"
        self._frame_age_ms = 0.0
        self._frame_age_samples: list[float] = []
        self._frame_age_p95 = 0.0
        self._hands: list[dict[str, object]] = []
        self._current_gesture = ""
        self._gesture_confidence = 0.0
        self._raw_cursor: dict[str, float] | None = None
        self._filtered_cursor: dict[str, float] | None = None
        self._frame_width = 1280
        self._frame_height = 720
        self._cpu_utilization = 0.0
        self._gpu_utilization = 0.0
        self._gpu_memory_mb = 0.0
        self._ram_mb = process_resident_memory_mb() or 0.0
        self._dropped_frames = 0
        self._cursor_update_fps = 0.0
        self._event_loop_p95 = 0.0
        self._event_loop_p99 = 0.0
        self._event_loop_samples: list[float] = []
        self._event_loop_interval = 0.016
        self._event_loop_expected = time.monotonic() + self._event_loop_interval
        self._raw_preview = QImage()
        self._processed_preview = QImage()
        self._preview_processed = False
        self._laughter_mode = LaughterMode.CAMERA_ONLY.value
        self._microphone_requested = False
        self._reaction_stats: dict[str, object] = {}
        self._processed_published_frames = 0
        self._asset_library: list[dict[str, object]] = []
        self._virtual_camera_devices: list[dict[str, str]] = []
        self._reaction_runtime = ReactionRuntime(self._publish_reaction_frame)
        self._reaction_runtime.set_enabled(
            self.profile.tracking.reactions,
            reason=f"profile {self.profile.name}",
        )
        self._selected_rule_id = next(iter(self._reaction_runtime.rules), "")
        self._global_shortcut: GlobalEmergencyShortcut | None = None
        self._global_shortcut_status = "Not registered"
        self._reaction_runtime.start()
        self._reaction_timer = QTimer(self)
        self._reaction_timer.setInterval(500)
        self._reaction_timer.timeout.connect(self._refresh_reaction_state)
        self._reaction_timer.start()
        self._cpu_previous = process_cpu_ticks()
        self._cpu_last = time.monotonic()
        self._gpu_sampler = GpuUtilizationSampler()
        self._heartbeat = QTimer(self)
        self._heartbeat.setInterval(16)
        self._heartbeat.timeout.connect(self._sample_event_loop)
        self._heartbeat.start()
        self._preview_timer = QTimer(self)
        self._preview_timer.setInterval(16)
        self._preview_timer.timeout.connect(self._refresh_latest_frames)
        self._preview_timer.start()
        self._resource_timer = QTimer(self)
        self._resource_timer.setInterval(1000)
        self._resource_timer.timeout.connect(self._sample_resources)
        self._resource_timer.start()
        self._worker = TrackingWorker(
            self.camera_name, args.width, args.height, args.fps, self.profile,
            self._raw_preview_mailbox, self._reaction_input_mailbox,
        )
        self._thread = QThread(self)
        self._worker.moveToThread(self._thread)
        self._thread.started.connect(self._worker.start)
        self._thread.finished.connect(self._worker.deleteLater)
        self._worker.set_control_requested.connect(self._worker.set_control_enabled)
        self._worker.set_smoothing_requested.connect(self._worker.set_smoothing)
        self._worker.set_preset_requested.connect(self._worker.set_preset)
        self._worker.set_modules_requested.connect(self._worker.set_tracking_modules)
        self._worker.configure_camera_requested.connect(self._worker.configure_camera)
        self._worker.set_profile_requested.connect(self._worker.set_profile)
        self._worker.set_delegate_requested.connect(self._worker.set_delegate)
        self._worker.set_camera_control_requested.connect(self._worker.set_camera_control)
        self._worker.set_laughter_mode_requested.connect(self._worker.set_laughter_mode)
        self._worker.set_microphone_requested.connect(self._worker.set_microphone_enabled)
        self._worker.stable_rate_requested.connect(self._worker.apply_stable_rate)
        self._worker.camera_capabilities_ready.connect(self._on_camera_capabilities)
        self._worker.stop_requested.connect(self._worker.stop)
        self._worker.stopped.connect(self._thread.quit, Qt.ConnectionType.DirectConnection)
        self._worker.reaction_event_ready.connect(self._on_reaction_event)
        self._worker.overlays_ready.connect(self._on_overlays)
        self._worker.control_state_changed.connect(self._on_control_state)
        self._worker.metrics_ready.connect(self._on_metrics)
        self._worker.error.connect(self._on_error)
        self.asset_import_finished.connect(self._on_asset_import_finished)
        if autostart:
            self._thread.start()

    def _get_frame_version(self) -> int:
        return self._frame_version

    frameVersion = Property(int, _get_frame_version, notify=frame_version_changed)

    def _get_capture_fps(self) -> float:
        return self._capture_fps

    captureFps = Property(float, _get_capture_fps, notify=metrics_changed)

    def _get_tracking_fps(self) -> float:
        return self._tracking_fps

    trackingFps = Property(float, _get_tracking_fps, notify=metrics_changed)

    def _get_latency_p95(self) -> float:
        return self._latency_p95

    latencyP95 = Property(float, _get_latency_p95, notify=metrics_changed)

    def _get_processing_p95(self) -> float:
        return self._processing_p95

    processingP95 = Property(float, _get_processing_p95, notify=metrics_changed)

    def _get_profile_name(self) -> str:
        return self.profile.name

    profileName = Property(str, _get_profile_name, notify=profile_changed)

    def _get_input_enabled(self) -> bool:
        return self._input_enabled

    inputEnabled = Property(bool, _get_input_enabled, notify=control_changed)

    def _get_error(self) -> str:
        return self._error

    error = Property(str, _get_error, notify=error_changed)

    def _get_events(self) -> list[str]:
        return self._events

    events = Property("QVariantList", _get_events, notify=overlay_changed)  # type: ignore[arg-type]

    def _get_profile_names(self) -> list[str]:
        return [profile.name for profile in self.profiles.config.profiles]

    profileNames = Property("QVariantList", _get_profile_names, notify=profile_changed)  # type: ignore[arg-type]

    def _get_body_enabled(self) -> bool:
        return self.profile.tracking.body

    bodyEnabled = Property(bool, _get_body_enabled, notify=profile_changed)

    def _get_face_enabled(self) -> bool:
        return self.profile.tracking.face

    faceEnabled = Property(bool, _get_face_enabled, notify=profile_changed)

    def _get_camera_summary(self) -> str:
        return self._camera_summary

    cameraSummary = Property(str, _get_camera_summary, notify=metrics_changed)

    frameAgeMs = Property(float, lambda self: self._frame_age_ms, notify=overlay_changed)
    frameWidth = Property(int, lambda self: self._frame_width, notify=metrics_changed)
    frameHeight = Property(int, lambda self: self._frame_height, notify=metrics_changed)
    currentGesture = Property(str, lambda self: self._current_gesture, notify=overlay_changed)
    gestureConfidence = Property(float, lambda self: self._gesture_confidence, notify=overlay_changed)
    expressionScores = Property("QVariantMap", lambda self: self._expression_scores, notify=overlay_changed)  # type: ignore[arg-type]
    reactionTimeline = Property("QVariantList", lambda self: self._reaction_timeline, notify=reactions_changed)  # type: ignore[arg-type]
    rawCursor = Property(object, lambda self: self._raw_cursor, notify=overlay_changed)
    filteredCursor = Property(object, lambda self: self._filtered_cursor, notify=overlay_changed)
    cpuUtilization = Property(float, lambda self: self._cpu_utilization, notify=metrics_changed)
    gpuUtilization = Property(float, lambda self: self._gpu_utilization, notify=metrics_changed)
    gpuMemoryMb = Property(float, lambda self: self._gpu_memory_mb, notify=metrics_changed)
    ramMb = Property(float, lambda self: self._ram_mb, notify=metrics_changed)
    droppedFrames = Property(int, lambda self: self._dropped_frames, notify=metrics_changed)
    cursorUpdateFps = Property(float, lambda self: self._cursor_update_fps, notify=metrics_changed)
    eventLoopP95 = Property(float, lambda self: self._event_loop_p95, notify=metrics_changed)
    eventLoopP99 = Property(float, lambda self: self._event_loop_p99, notify=metrics_changed)
    previewAgeP95 = Property(float, lambda self: self._frame_age_p95, notify=metrics_changed)
    cameraGain = Property(float, lambda self: _numeric(self._camera_controls.get("gain", {}).get("value")), notify=metrics_changed)

    def _get_camera_modes(self) -> list[dict[str, object]]:
        return self._camera_modes

    cameraModes = Property("QVariantList", _get_camera_modes, notify=metrics_changed)  # type: ignore[arg-type]
    cameraModeIndex = Property(int, lambda self: self._camera_mode_index, notify=metrics_changed)
    def _get_camera_formats(self) -> list[str]:
        return ["auto", *sorted({str(item["format"]) for item in self._camera_modes})]

    cameraFormats = Property("QVariantList", _get_camera_formats, notify=metrics_changed)  # type: ignore[arg-type]
    pixelFormat = Property(str, lambda self: self._pixel_format, notify=metrics_changed)
    reactionRules = Property(
        "QVariantList",  # type: ignore[arg-type]
        lambda self: [
            {"id": rule.id, "name": rule.name, "enabled": rule.enabled, "trigger": rule.trigger}
            | {"threshold": rule.threshold}
            for rule in self._reaction_runtime.rules.values()
        ],
        notify=reactions_changed,
    )  # type: ignore[arg-type]
    reactionEnabled = Property(bool, lambda self: self._reaction_runtime.enabled, notify=reactions_changed)
    virtualCameraDevices = Property("QVariantList", lambda self: self._virtual_camera_devices, notify=reactions_changed)  # type: ignore[arg-type]
    compositorFps = Property(float, lambda self: float(self._reaction_stats.get("compositor_fps", 0.0)), notify=reactions_changed)
    compositingMs = Property(float, lambda self: float(self._reaction_stats.get("compositing_ms", 0.0)), notify=reactions_changed)
    reactionQueueStats = Property(
        "QVariantMap",  # type: ignore[arg-type]
        lambda self: {
            "commands": int(self._reaction_stats.get("command_queue_depth", 0)),
            "events": int(self._reaction_stats.get("event_queue_depth", 0)),
            "asset_loads": int(self._reaction_stats.get("pending_asset_loads", 0)),
        },
        notify=reactions_changed,
    )
    reactionError = Property(str, lambda self: str(self._reaction_stats.get("error", "")), notify=reactions_changed)
    virtualCameraState = Property(str, lambda self: str(self._reaction_stats.get("virtual_camera", {}).get("state", "STOPPED")), notify=reactions_changed)
    enabledReactionRuleCount = Property(int, lambda self: sum(1 for rule in self._reaction_runtime.rules.values() if rule.enabled), notify=reactions_changed)
    reactionPipelineSummary = Property(str, lambda self: self._reaction_pipeline_summary(), notify=reactions_changed)
    reactionDiagnosticEvents = Property("QVariantList", lambda self: self._reaction_diagnostic_events(), notify=reactions_changed)  # type: ignore[arg-type]
    virtualCameraRunning = Property(bool, lambda self: bool(self._virtual_camera_stat("running")), notify=reactions_changed)
    virtualCameraOutputFps = Property(float, lambda self: float(self._virtual_camera_stat("output_fps") or 0.0), notify=reactions_changed)
    virtualCameraRepeatedFps = Property(float, lambda self: float(self._virtual_camera_stat("repeated_fps") or 0.0), notify=reactions_changed)
    processedPreview = Property(bool, lambda self: self._preview_processed, notify=reactions_changed)
    emergencyShortcutStatus = Property(str, lambda self: self._global_shortcut_status, notify=reactions_changed)
    assetLibrary = Property("QVariantList", lambda self: self._asset_library, notify=assets_changed)  # type: ignore[arg-type]
    selectedRuleId = Property(str, lambda self: self._selected_rule_id, notify=reactions_changed)
    selectedRuleIndex = Property(int, lambda self: list(self._reaction_runtime.rules).index(self._selected_rule_id), notify=reactions_changed)
    selectedEffect = Property("QVariantMap", lambda self: self._selected_effect(), notify=reactions_changed)  # type: ignore[arg-type]
    laughterMode = Property(str, lambda self: self._laughter_mode, notify=reaction_config_changed)
    microphoneRequested = Property(bool, lambda self: self._microphone_requested, notify=reaction_config_changed)

    def _get_hand_points(self) -> list:
        return self._hand_points

    handPoints = Property("QVariantList", _get_hand_points, notify=overlay_changed)  # type: ignore[arg-type]

    def _get_hands(self) -> list[dict[str, object]]:
        return self._hands

    handFrames = Property("QVariantList", _get_hands, notify=overlay_changed)  # type: ignore[arg-type]

    def _get_hand_connections(self) -> list[list[int]]:
        return HAND_CONNECTIONS

    handConnections = Property("QVariantList", _get_hand_connections, constant=True)  # type: ignore[arg-type]

    def _get_body_connections(self) -> list[list[int]]:
        return BODY_CONNECTIONS

    bodyConnections = Property("QVariantList", _get_body_connections, constant=True)  # type: ignore[arg-type]

    def _get_face_connections(self) -> list[list[int]]:
        return FACE_CONNECTIONS

    faceConnections = Property("QVariantList", _get_face_connections, constant=True)  # type: ignore[arg-type]

    def _get_body_points(self) -> list:
        return self._body_points

    bodyPoints = Property("QVariantList", _get_body_points, notify=overlay_changed)  # type: ignore[arg-type]

    def _get_face_points(self) -> list:
        return self._face_points

    facePoints = Property("QVariantList", _get_face_points, notify=overlay_changed)  # type: ignore[arg-type]

    @Slot()
    def _refresh_latest_frames(self) -> None:
        reaction_version, reaction_input = self._reaction_input_mailbox.snapshot()
        if reaction_version != self._last_reaction_input_version:
            self._last_reaction_input_version = reaction_version
            if isinstance(reaction_input, tuple) and len(reaction_input) == 3:
                frame, captured_at, anchors = reaction_input
                if isinstance(frame, np.ndarray) and isinstance(captured_at, (int, float)):
                    self._reaction_runtime.submit_frame(
                        frame, float(captured_at), anchors if isinstance(anchors, tuple) else (),
                    )

        if self._preview_processed:
            version, value = self._processed_preview_mailbox.snapshot()
            if version == self._last_processed_preview_version or not isinstance(value, tuple):
                return
            self._last_processed_preview_version = version
            frame, captured_at = value
            if not isinstance(frame, QImage) or not isinstance(captured_at, (int, float)):
                return
            self._processed_preview = frame
        else:
            version, value = self._raw_preview_mailbox.snapshot()
            if version == self._last_raw_preview_version or not isinstance(value, tuple):
                return
            self._last_raw_preview_version = version
            frame, captured_at = value
            if not isinstance(frame, QImage) or not isinstance(captured_at, (int, float)):
                return
            self._raw_preview = frame

        self.provider.set_frame(frame)
        self._frame_width, self._frame_height = frame.width(), frame.height()
        self._frame_age_ms = max(0.0, (time.monotonic() - float(captured_at)) * 1000)
        self._record_frame_age(self._frame_age_ms)
        self._frame_version += 1
        self.frame_version_changed.emit()
        self.overlay_changed.emit()

    @Slot(object)
    def _on_reaction_event(self, event: object) -> None:
        if isinstance(event, ReactionEvent):
            self._reaction_runtime.publish(event)
            self._reaction_timeline.append({
                "time": time.strftime("%H:%M:%S"),
                "name": event.name.replace("_", " "),
                "source": event.source,
                "phase": event.phase,
                "confidence": event.confidence,
            })
            self._reaction_timeline = self._reaction_timeline[-24:]
            self.reactions_changed.emit()

    def _publish_reaction_frame(self, frame: np.ndarray, captured_at: float) -> None:
        if not self._preview_processed:
            return
        height, width = frame.shape[:2]
        image = QImage(frame.data, width, height, int(frame.strides[0]), QImage.Format.Format_BGR888).copy()
        self._processed_preview_mailbox.publish((image, captured_at))
        self._processed_published_frames += 1

    def _reaction_pipeline_summary(self) -> str:
        diagnostics = self._reaction_stats.get("diagnostics", {})
        if not isinstance(diagnostics, dict):
            return "Pipeline diagnostics are starting."
        engine = diagnostics.get("engine", {})
        engine_counts = engine.get("counts", {}) if isinstance(engine, dict) else {}
        if not isinstance(engine_counts, dict):
            engine_counts = {}
        queued = int(engine_counts.get("event_queued", 0))
        matched = int(engine_counts.get("event_matched", 0))
        rejected = sum(int(value) for key, value in engine_counts.items() if str(key).startswith("event_rejected:"))
        active = diagnostics.get("active_effects", [])
        rendered = diagnostics.get("rendered_layers", [])
        skipped = diagnostics.get("skipped_layers", [])
        pending_value = self._reaction_stats.get("pending_asset_loads", 0)
        pending = int(pending_value) if isinstance(pending_value, (int, float)) else 0
        pipeline_counts = diagnostics.get("counts", {})
        failures = int(pipeline_counts.get("asset:failed", 0)) if isinstance(pipeline_counts, dict) else 0
        globally_rejected = int(pipeline_counts.get("event:rejected", 0)) if isinstance(pipeline_counts, dict) else 0
        camera = self._reaction_stats.get("virtual_camera", {})
        camera_state = camera.get("state", "STOPPED") if isinstance(camera, dict) else "STOPPED"
        writes = int(camera.get("writes", 0)) if isinstance(camera, dict) else 0
        if not self._reaction_runtime.enabled:
            reason = self._reaction_runtime._enable_reason
            state = f"DISARMED ({reason}) · {globally_rejected} events rejected"
        else:
            state = "ARMED"
        synchronized = self._reaction_runtime.rules is self._reaction_runtime.engine.rules
        rule_state = "scheduler rules synced" if synchronized else "SCHEDULER RULE MISMATCH"
        return (
            f"{state} · {rule_state} | Events {queued} queued · {matched} matched · "
            f"{rejected} rule rejects · {globally_rejected} global rejects | "
            f"Effects {len(active)} active · {len(rendered)} rendered · {len(skipped)} skipped | "
            f"Assets {pending} loading · {failures} failed | "
            f"Preview {self._processed_published_frames} frames | Camera {camera_state} · {writes} writes"
        )

    @Slot(str, result=str)
    def reactionRuleStatus(self, rule_id: str) -> str:
        rule = self._reaction_runtime.rules.get(rule_id)
        if rule is None:
            return "Scheduler has no registered rule with this ID."
        if not self._reaction_runtime.enabled:
            reason = self._reaction_runtime._enable_reason
            return f"DISARMED: {reason}. Enable reactions to accept this rule's events."
        if self._reaction_runtime.rules is not self._reaction_runtime.engine.rules:
            return "Scheduler rule registration is out of sync with the GUI."
        if not rule.enabled:
            return "Rule disabled. Enable it to accept matching events."

        for effect in self._reaction_runtime.compositor.active:
            if effect.rule_id == rule_id:
                state = "asset decoded" if effect.asset is not None else "asset pending"
                remaining = max(0.0, effect.expires_at - time.monotonic()) * 1000
                return f"Effect active · {state} · {remaining:.0f} ms remaining."
        for item in self._reaction_runtime._last_rendered_layers:
            if item.get("rule_id") == rule_id:
                return f"Effect rendered · {item.get('kind')} layer {item.get('layer')}."

        diagnostics = self._reaction_runtime.engine.diagnostics
        recent_value = diagnostics.get("recent", [])
        recent = recent_value if isinstance(recent_value, list) else []
        records = [
            item for item in recent
            if isinstance(item, dict) and item.get("rule_id") == rule_id
            and item.get("stage") in {
                "event_rejected", "event_matched", "trigger_resumed", "trigger_deferred",
                "trigger_rejected", "command_emitted",
            }
        ]
        if not records:
            return f"Listening for {rule.trigger} at ≥{rule.threshold:.0%}; no matching event received yet."
        matching = [
            item for item in records
            if isinstance(item.get("event"), str)
            and canonical_trigger_name(str(item["event"])) == canonical_trigger_name(rule.trigger)
        ]
        if not matching:
            mismatch = next((item for item in reversed(records) if item.get("reason") == "trigger_mismatch"), None)
            if mismatch is not None:
                return (
                    f"Listening for {rule.trigger}; latest event {mismatch.get('event')} did not match this trigger."
                )
            return f"Listening for {rule.trigger} at ≥{rule.threshold:.0%}; no matching event received yet."
        meaningful = [
            item for item in matching
            if item.get("stage") in {
                "event_rejected", "trigger_resumed", "trigger_deferred", "trigger_rejected", "command_emitted",
            }
        ]
        item = meaningful[-1] if meaningful else matching[-1]
        stage = item.get("stage")
        event = str(item.get("event", rule.trigger))
        phase = str(item.get("phase", ""))
        reason = str(item.get("reason", ""))
        confidence = item.get("confidence")
        sample = f"{event} {phase}".strip()
        if isinstance(confidence, (int, float)):
            sample += f" at {confidence:.0%}"
        if stage == "event_rejected":
            return f"Rejected {sample}: {reason.replace('_', ' ')}."
        if stage == "trigger_deferred":
            return f"Matched {sample}; waiting for {reason.replace('_', ' ')}."
        if stage == "trigger_rejected":
            return f"Matched {sample}; activation suppressed: {reason.replace('_', ' ')}."
        if stage == "trigger_resumed":
            return f"Matched sustained {sample}; activating after a missing START."
        if stage == "command_emitted":
            return "Automatic reaction command emitted." if reason == "automatic" else "Manual test command emitted."
        return f"Matched {sample}; scheduler is evaluating activation."

    def _reaction_diagnostic_events(self) -> list[dict[str, str]]:
        diagnostics = self._reaction_stats.get("diagnostics", {})
        if not isinstance(diagnostics, dict):
            return []
        engine = diagnostics.get("engine", {})
        engine_recent = engine.get("recent", []) if isinstance(engine, dict) else []
        pipeline_recent = diagnostics.get("recent", [])
        records = [item for item in [*engine_recent, *pipeline_recent] if isinstance(item, dict)]
        actionable = [
            item for item in records
            if item.get("stage") in {"event_rejected", "trigger_rejected", "manual_test_rejected", "scheduler_error"}
            or item.get("status") in {"failed", "rejected", "layer_skipped"}
        ]
        selected = (actionable or records)[-6:]
        rows: list[dict[str, str]] = []
        for item in selected:
            name = str(item.get("event", item.get("rule", item.get("rule_id", "pipeline"))))
            target = str(item.get("rule", item.get("stage", "")))
            reason = str(item.get("reason", item.get("status", "")))
            detail = str(item.get("detail", ""))
            summary = " → ".join(part for part in (name, target, reason, detail) if part)
            rows.append({"label": summary, "time": str(item.get("time", ""))})
        active = diagnostics.get("active_effects", [])
        rendered = diagnostics.get("rendered_layers", [])
        skipped = diagnostics.get("skipped_layers", [])
        if isinstance(active, list):
            for item in active:
                if isinstance(item, dict):
                    rows.append({"time": "active", "label": f"{item.get('rule_id')} · {item.get('kind')} · asset {'ready' if item.get('asset_decoded') else 'missing'}"})
        if isinstance(rendered, list):
            for item in rendered:
                if isinstance(item, dict):
                    rows.append({"time": "rendered", "label": f"{item.get('rule_id')} · {item.get('kind')} · layer {item.get('layer')}"})
        if isinstance(skipped, list):
            for item in skipped:
                if isinstance(item, dict):
                    rows.append({"time": "skipped", "label": f"{item.get('id')} · {item.get('reason')}"})
        return rows[-10:]

    def _refresh_reaction_state(self) -> None:
        self._reaction_stats = self._reaction_runtime.stats()
        manager = self._reaction_runtime.assets
        with manager._lock:
            self._asset_library = [
                {
                    "id": item.id,
                    "name": item.name,
                    "path": item.path,
                    "kind": item.kind,
                    "category": item.category,
                    "favorite": item.favorite,
                    "available": item.available,
                }
                for item in manager.assets.values()
            ]
        self._virtual_camera_devices = [
            {"path": item.path, "name": item.name, "driver": item.driver}
            for item in discover_devices()
            if "v4l2loopback" in item.driver.casefold() or "kinetic virtual camera" in item.name.casefold()
        ]
        self.reactions_changed.emit()
        self.assets_changed.emit()

    def _virtual_camera_stat(self, name: str) -> object:
        value = self._reaction_stats.get("virtual_camera", {})
        return value.get(name) if isinstance(value, dict) else None

    def _selected_effect(self) -> dict[str, object]:
        rule = self._reaction_runtime.rules.get(self._selected_rule_id)
        if rule is None or not rule.effects:
            return {"x": 0.5, "y": 0.5, "scale": 1.0, "opacity": 1.0, "rotation": 0.0, "duration": 2.0, "anchor": "center", "z_order": 0}
        effect = rule.effects[0]
        return {"x": effect.x, "y": effect.y, "scale": effect.scale, "opacity": effect.opacity, "rotation": effect.rotation, "duration": effect.duration, "anchor": effect.anchor, "z_order": effect.z_order}

    @Slot(int)
    def setEffectLayerOrder(self, z_order: int) -> None:
        try:
            self._reaction_runtime.configure_effect(self._selected_rule_id, z_order=max(-20, min(20, z_order)))
            self.reactions_changed.emit()
        except (KeyError, ValueError) as exc:
            self._on_error(str(exc))

    @Slot(object)
    def _on_overlays(self, data: object) -> None:
        if not isinstance(data, dict):
            return
        self._hand_points = data.get("hand", [])
        self._hands = data.get("hands", [])
        self._body_points = data.get("body", self._body_points)
        self._face_points = data.get("face", self._face_points)
        self._events = data.get("events", self._events)
        self._frame_age_ms = float(data.get("frame_age_ms", 0.0))
        self._current_gesture = str(data.get("gesture", ""))
        self._gesture_confidence = float(data.get("gesture_confidence", 0.0))
        scores = data.get("expression_scores", {})
        self._expression_scores = scores if isinstance(scores, dict) else {}
        raw_cursor = data.get("raw_cursor")
        filtered_cursor = data.get("filtered_cursor")
        self._raw_cursor = raw_cursor if isinstance(raw_cursor, dict) else None
        self._filtered_cursor = filtered_cursor if isinstance(filtered_cursor, dict) else None
        self.overlay_changed.emit()

    @Slot(object)
    def _on_metrics(self, metrics: dict) -> None:
        self._capture_fps = metrics["capture_fps"]
        self._tracking_fps = metrics["tracking_fps"]
        self._latency_p95 = metrics["latency_p95"]
        self._processing_p95 = metrics["processing_p95"]
        self._cursor_update_fps = float(metrics.get("cursor_update_fps", 0.0))
        camera = metrics["camera"]
        if isinstance(camera, dict):
            self._camera_summary = (
                f"Negotiated {camera.get('width', '?')} × {camera.get('height', '?')} "
                f"{str(camera.get('fourcc', '')).strip()} @ {_numeric(camera.get('fps')):.0f} fps; "
                f"measured {self._capture_fps:.1f} fps"
            )
        else:
            self._camera_summary = str(camera)
        self._frame_age_ms = float(metrics.get("frame_age_ms", self._frame_age_ms))
        if self._input_enabled != metrics["input_enabled"]:
            self._input_enabled = metrics["input_enabled"]
            self.control_changed.emit()
        self.metrics_changed.emit()

    @Slot(str)
    def _on_error(self, message: str) -> None:
        self._error = message
        self.error_changed.emit()

    @Slot(object)
    def _on_camera_capabilities(self, data: object) -> None:
        if not isinstance(data, dict):
            return
        raw_modes = data.get("modes", [])
        raw_controls = data.get("controls", {})
        self._camera_modes = cast(list[dict[str, object]], raw_modes) if isinstance(raw_modes, list) else []
        self._camera_controls = cast(dict[str, dict[str, object]], raw_controls) if isinstance(raw_controls, dict) else {}
        actual = data.get("actual", {})
        if isinstance(actual, dict):
            for index, mode in enumerate(self._camera_modes):
                if (
                    _integer(mode.get("width")) == _integer(actual.get("width"))
                    and _integer(mode.get("height")) == _integer(actual.get("height"))
                    and _integer(mode.get("fps")) == round(_numeric(actual.get("fps"), -1))
                    and str(mode["format"]).upper() == str(actual.get("fourcc", "")).lower().upper()
                ):
                    self._camera_mode_index = index
                    break
        self.metrics_changed.emit()

    @Slot(str, result=bool)
    def cameraControlSupported(self, name: str) -> bool:
        return bool(self._camera_controls.get(name, {}).get("supported", False))

    @Slot(str, result=float)
    def cameraControlMinimum(self, name: str) -> float:
        return _numeric(self._camera_controls.get(name, {}).get("min"))

    @Slot(str, result=float)
    def cameraControlMaximum(self, name: str) -> float:
        return _numeric(self._camera_controls.get(name, {}).get("max"), 1)

    @Slot(str, result=float)
    def cameraControlValue(self, name: str) -> float:
        return _numeric(self._camera_controls.get(name, {}).get("value"))

    @Slot(str)
    def setPixelFormat(self, pixel_format: str) -> None:
        if pixel_format not in self._get_camera_formats():
            self._on_error(f"Camera does not advertise pixel format {pixel_format!r}.")
            return
        self._pixel_format = pixel_format
        self.metrics_changed.emit()

    @Slot(int)
    def configureCameraMode(self, index: int) -> None:
        if not 0 <= index < len(self._camera_modes):
            self._on_error("Select an advertised camera mode before applying it.")
            return
        mode = self._camera_modes[index]
        self._pixel_format = str(mode["format"])
        self.setDesktopControl(False)
        self._worker.configure_camera_requested.emit(
            self.camera_name, _integer(mode.get("width")), _integer(mode.get("height")),
            _integer(mode.get("fps")), self._pixel_format
        )
        self.metrics_changed.emit()

    @Slot(str)
    def setExposureMode(self, mode: str) -> None:
        control = self._camera_controls.get("auto_exposure", {})
        menu = control.get("menu", {})
        if not isinstance(menu, dict):
            self._on_error("Exposure mode choices are unavailable for this camera.")
            return
        wanted = "manual" if mode == "manual" else "auto"
        candidate = next(
            (
                int(key)
                for key, label in menu.items()
                if (
                    "manual" in str(label).lower()
                    if wanted == "manual"
                    else "manual" not in str(label).lower()
                    and ("auto" in str(label).lower() or "priority" in str(label).lower())
                )
            ),
            None,
        )
        if candidate is None:
            self._on_error(f"Camera does not advertise {wanted} exposure mode.")
            return
        self._worker.set_camera_control_requested.emit("auto_exposure", candidate)

    @Slot(str)
    def setWhiteBalanceMode(self, mode: str) -> None:
        if not self.cameraControlSupported("white_balance_automatic"):
            self._on_error("Automatic white balance mode is not supported by this camera.")
            return
        self._worker.set_camera_control_requested.emit("white_balance_automatic", 1 if mode == "auto" else 0)

    @Slot(str, float)
    def setCameraControl(self, name: str, value: float) -> None:
        if not self.cameraControlSupported(name):
            self._on_error(f"Camera control {name!r} is unavailable.")
            return
        self._worker.set_camera_control_requested.emit(name, round(value))

    @Slot()
    def applyStableFrameRate(self) -> None:
        self._worker.stable_rate_requested.emit()

    @Slot(str)
    def setCursorPreset(self, preset: str) -> None:
        if preset not in ("precision", "balanced", "responsive", "raw"):
            self._on_error(f"Unknown cursor preset {preset!r}.")
            return
        self.profile.cursor_preset = preset
        self.profiles.store.save(self.profiles.config)
        self._worker.set_preset_requested.emit(preset)
        self.profile_changed.emit()

    @Slot(bool)
    def setDesktopControl(self, enabled: bool) -> None:
        self._worker.set_control_requested.emit(enabled)

    @Slot(bool)
    def _on_control_state(self, enabled: bool) -> None:
        if self._input_enabled != enabled:
            self._input_enabled = enabled
            self.control_changed.emit()

    @Slot(str)
    def selectProfile(self, name: str) -> None:
        try:
            self.profile = self.profiles.select(name)
            self._reaction_runtime.set_enabled(
                self.profile.tracking.reactions,
                reason=f"profile {self.profile.name}",
            )
            self.profile_changed.emit()
            self._worker.set_profile_requested.emit(self.profile)
            self._worker.set_control_requested.emit(False)
            self._input_enabled = False
            self.control_changed.emit()
        except (KeyError, ValueError) as exc:
            self._on_error(str(exc))

    @Slot(str)
    def setSmoothing(self, algorithm: str) -> None:
        self._worker.set_smoothing_requested.emit(algorithm)

    @Slot(bool)
    def setProcessedPreview(self, processed: bool) -> None:
        self._preview_processed = processed
        if processed:
            self._last_processed_preview_version = -1
        else:
            self._last_raw_preview_version = -1
        self.reactions_changed.emit()

    @Slot(bool)
    def setReactionsEnabled(self, enabled: bool) -> None:
        self._reaction_runtime.set_enabled(enabled, reason="user re-armed reactions" if enabled else "user disabled reactions")
        self.reactions_changed.emit()

    @Slot()
    def emergencyStopReactions(self) -> None:
        self._reaction_runtime.emergency_stop()
        self.reactions_changed.emit()

    @Slot(str)
    def testReactionRule(self, rule_id: str) -> None:
        self._reaction_runtime.test_rule(rule_id)

    @Slot(str, float)
    def setReactionThreshold(self, rule_id: str, threshold: float) -> None:
        try:
            self._reaction_runtime.set_rule_threshold(rule_id, threshold)
            self.reactions_changed.emit()
        except (KeyError, ValueError) as exc:
            self._on_error(str(exc))

    @Slot(str)
    def selectEffectRule(self, rule_id: str) -> None:
        if rule_id in self._reaction_runtime.rules:
            self._selected_rule_id = rule_id
            self.reactions_changed.emit()

    @Slot(float, float)
    def setEffectPlacement(self, x: float, y: float) -> None:
        try:
            self._reaction_runtime.configure_effect(self._selected_rule_id, x=max(0.0, min(1.0, x)), y=max(0.0, min(1.0, y)))
            self.reactions_changed.emit()
        except (KeyError, ValueError) as exc:
            self._on_error(str(exc))

    @Slot(float, float, float, float, float, float, str)
    def setEffectOptions(self, scale: float, opacity: float, rotation: float, duration: float, x: float, y: float, anchor: str) -> None:
        try:
            self._reaction_runtime.configure_effect(
                self._selected_rule_id,
                scale=max(0.05, min(8.0, scale)),
                opacity=max(0.0, min(1.0, opacity)),
                rotation=rotation,
                duration=max(0.0, duration),
                x=max(0.0, min(1.0, x)),
                y=max(0.0, min(1.0, y)),
                anchor=anchor,
            )
            self.reactions_changed.emit()
        except (KeyError, ValueError) as exc:
            self._on_error(str(exc))

    @Slot(str)
    def importAssetsFromFolder(self, folder_url: str) -> None:
        folder = QUrl(folder_url).toLocalFile() or folder_url
        try:
            future = self._reaction_runtime.assets.import_folder_async(Path(folder))
            future.add_done_callback(lambda done: self.asset_import_finished.emit(done))
        except (RuntimeError, ValueError) as exc:
            self._on_error(f"Could not queue asset import: {exc}")

    @Slot(object)
    def _on_asset_import_finished(self, future: Future) -> None:
        try:
            future.result()
            self._refresh_reaction_state()
        except (OSError, RuntimeError, ValueError) as exc:
            self._on_error(f"Asset import failed: {exc}")

    @Slot(str, bool)
    def setAssetFavorite(self, asset_id: str, favorite: bool) -> None:
        self._reaction_runtime.assets.update_metadata(asset_id, favorite=favorite)
        self._refresh_reaction_state()

    @Slot(str)
    def deleteAsset(self, asset_id: str) -> None:
        try:
            self._reaction_runtime.assets.delete(asset_id)
            self._refresh_reaction_state()
        except (KeyError, OSError) as exc:
            self._on_error(f"Could not delete asset: {exc}")

    @Slot(str, bool)
    def setReactionRuleEnabled(self, rule_id: str, enabled: bool) -> None:
        try:
            self._reaction_runtime.set_rule_enabled(rule_id, enabled)
            self.reactions_changed.emit()
        except KeyError:
            self._on_error(f"Unknown reaction rule: {rule_id}")

    @Slot(str)
    def setLaughterMode(self, mode: str) -> None:
        if mode not in {value.value for value in LaughterMode}:
            self._on_error(f"Unknown laughter detection mode: {mode}")
            return
        self._laughter_mode = mode
        self._worker.set_laughter_mode_requested.emit(mode)
        if mode == LaughterMode.CAMERA_ONLY.value and self._microphone_requested:
            self._microphone_requested = False
            self._worker.set_microphone_requested.emit(False)
        self.reaction_config_changed.emit()

    @Slot(bool)
    def setMicrophoneEnabled(self, enabled: bool) -> None:
        if enabled and self._laughter_mode == LaughterMode.CAMERA_ONLY.value:
            self._on_error("Choose Audio Only or Camera + Audio before enabling microphone analysis.")
            return
        self._microphone_requested = enabled
        self._worker.set_microphone_requested.emit(enabled)
        self.reaction_config_changed.emit()

    @Slot(str)
    def startVirtualCamera(self, device: str) -> None:
        self._reaction_stats = {
            **self._reaction_stats,
            "virtual_camera": {"state": "STARTING"},
            "error": "",
        }
        self.reactions_changed.emit()
        # Yield once so QML paints STARTING before device and FFmpeg initialization.
        QTimer.singleShot(0, lambda selected=device: self._start_virtual_camera(selected))

    def _start_virtual_camera(self, device: str) -> None:
        try:
            self._reaction_runtime.set_virtual_camera(device)
            self._refresh_reaction_state()
        except Exception as exc:  # noqa: BLE001 - driver errors vary by kernel and device.
            self._refresh_reaction_state()
            self._on_error(f"Could not start virtual camera: {exc}")
            self.reactions_changed.emit()

    @Slot()
    def stopVirtualCamera(self) -> None:
        try:
            self._reaction_runtime.stop_virtual_camera()
            self._refresh_reaction_state()
        except Exception as exc:  # noqa: BLE001
            self._reaction_stats = {
                **self._reaction_stats,
                "virtual_camera": {"state": "ERROR"},
                "error": f"Could not stop virtual camera: {exc}",
            }
            self._on_error(f"Could not stop virtual camera: {exc}")
            self.reactions_changed.emit()

    @Slot(str)
    def setDelegate(self, delegate: str) -> None:
        self.setDesktopControl(False)
        self._worker.set_delegate_requested.emit(delegate)

    @Slot(bool, bool)
    def setTrackingModules(self, body: bool, face: bool) -> None:
        self.setDesktopControl(False)
        self.profile.tracking.body = body
        self.profile.tracking.face = face
        self.profiles.store.save(self.profiles.config)
        self._worker.set_modules_requested.emit(body, face)

    @Slot(str, int, int, int)
    def configureCamera(self, name: str, width: int, height: int, fps: int) -> None:
        self.setDesktopControl(False)
        self._worker.configure_camera_requested.emit(name, width, height, fps, self._pixel_format)

    @Slot()
    def closeWorker(self) -> None:
        self._heartbeat.stop()
        self._preview_timer.stop()
        self._resource_timer.stop()
        self._gpu_sampler.close()
        self._reaction_timer.stop()
        self._reaction_runtime.close()
        if self._global_shortcut is not None:
            self._global_shortcut.close()
            self._global_shortcut = None
        if self._thread.isRunning():
            self._worker.stop_requested.emit()
            if not self._thread.wait(15000):
                logger.error("Timed out waiting for the tracking worker to close")

    @Slot()
    def stopTracking(self) -> None:
        self.setDesktopControl(False)
        if self._thread.isRunning():
            self._worker.stop_requested.emit()
            self._thread.wait(15000)

    @Slot()
    def registerEmergencyShortcut(self) -> None:
        if self._global_shortcut is not None:
            return
        try:
            shortcut = GlobalEmergencyShortcut(self.emergencyStopReactions, self)
            shortcut.status_changed.connect(self._on_shortcut_status)
            self._global_shortcut = shortcut
            shortcut.register()
        except (RuntimeError, ValueError) as exc:
            self._on_shortcut_status(f"Could not register emergency shortcut: {exc}")

    @Slot(str)
    def _on_shortcut_status(self, status: str) -> None:
        self._global_shortcut_status = status
        self.reactions_changed.emit()

    @Slot()
    def _sample_event_loop(self) -> None:
        now = time.monotonic()
        delay_ms = max(0.0, now - self._event_loop_expected) * 1000
        self._event_loop_samples.append(delay_ms)
        if len(self._event_loop_samples) > 1024:
            del self._event_loop_samples[:-1024]
        self._event_loop_p95 = float(np.percentile(self._event_loop_samples, 95))
        self._event_loop_p99 = percentile(self._event_loop_samples, 0.99)
        self._event_loop_expected = now + self._event_loop_interval

    @Slot()
    def _sample_resources(self) -> None:
        now = time.monotonic()
        current = process_cpu_ticks()
        cpu = process_cpu_percent(self._cpu_previous, current, now - self._cpu_last)
        if cpu is not None:
            self._cpu_utilization = cpu
        self._cpu_previous, self._cpu_last = current, now
        self._gpu_utilization = self._gpu_sampler.utilization_percent or 0.0
        self._gpu_memory_mb = self._gpu_sampler.memory_used_mb or 0.0
        self._ram_mb = process_resident_memory_mb() or self._ram_mb
        self.metrics_changed.emit()

    def _record_frame_age(self, age_ms: float) -> None:
        self._frame_age_samples.append(age_ms)
        if len(self._frame_age_samples) > 1024:
            del self._frame_age_samples[:-1024]
        self._frame_age_p95 = percentile(self._frame_age_samples, 0.95)


def launch(args: argparse.Namespace) -> int:
    app = cast(QApplication, QApplication.instance() or QApplication([]))
    app.setApplicationName("Kinetic")
    app.setDesktopFileName("")
    provider = FrameProvider()
    engine = QQmlApplicationEngine()
    engine.addImageProvider("kinetic", provider)
    backend = GuiBackend(provider, args)
    engine.rootContext().setContextProperty("backend", backend)
    ui_path = Path(__file__).resolve().parent / "ui" / "Main.qml"
    engine.load(str(ui_path))
    if not engine.rootObjects():
        backend.closeWorker()
        return 2
    window = cast(QQuickWindow, engine.rootObjects()[0])
    backend.registerEmergencyShortcut()
    icon_pixmap = QPixmap(32, 32)
    icon_pixmap.fill(Qt.GlobalColor.transparent)
    painter = QPainter(icon_pixmap)
    painter.setRenderHint(QPainter.RenderHint.Antialiasing)
    painter.setPen(Qt.PenStyle.NoPen)
    painter.setBrush(QColor("#8B5CF6"))
    painter.drawRoundedRect(1, 1, 30, 30, 9, 9)
    painter.setPen(QPen(QColor("white"), 2.4, Qt.PenStyle.SolidLine, Qt.PenCapStyle.RoundCap))
    painter.drawLine(10, 8, 10, 24)
    painter.drawLine(10, 9, 22, 9)
    painter.drawLine(10, 16, 20, 16)
    painter.end()
    tray = QSystemTrayIcon(QIcon(icon_pixmap))
    menu = QMenu()
    show_action = menu.addAction("Show Kinetic")
    stop_action = menu.addAction("Stop tracking")
    quit_action = menu.addAction("Quit Kinetic")
    show_action.triggered.connect(window.show)
    stop_action.triggered.connect(backend.stopTracking)
    quit_action.triggered.connect(app.quit)
    tray.setContextMenu(menu)
    tray.setToolTip("Kinetic gesture tracking")
    tray_available = QSystemTrayIcon.isSystemTrayAvailable()
    app.setQuitOnLastWindowClosed(not tray_available)
    if tray_available:
        tray.show()
    app.aboutToQuit.connect(backend.closeWorker)
    previous_signals = {item: signal.getsignal(item) for item in (signal.SIGINT, signal.SIGTERM)}
    signal.signal(signal.SIGINT, lambda _signum, _frame: app.quit())
    signal.signal(signal.SIGTERM, lambda _signum, _frame: app.quit())
    try:
        return app.exec()
    finally:
        tray.hide()
        for item, handler in previous_signals.items():
            signal.signal(item, handler)
