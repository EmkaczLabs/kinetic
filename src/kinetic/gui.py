"""PySide6/Qt Quick desktop shell with inference isolated on a worker thread."""

from __future__ import annotations

import argparse
import logging
import threading
import time
from pathlib import Path
from typing import cast

import cv2
import mediapipe as mp
import numpy as np
from PySide6.QtCore import Property, QObject, QSize, Qt, QThread, QTimer, Signal, Slot
from PySide6.QtGui import QIcon, QImage
from PySide6.QtQml import QQmlApplicationEngine
from PySide6.QtQuick import QQuickImageProvider, QQuickWindow
from PySide6.QtWidgets import QApplication, QMenu, QSystemTrayIcon

from .auxiliary import AuxiliaryTracker
from .camera import LatestFrameCamera
from .frames import FrameStream
from .gesture_engine import GestureRecognizer
from .gestures import Controller, analyse, apply_preset
from .profiles import Profile, ProfileManager
from .tracking import MediaPipeHandBackend
from .vmouse import NullMouse, VirtualMouse

logger = logging.getLogger(__name__)


class FrameProvider(QQuickImageProvider):
    def __init__(self) -> None:
        super().__init__(QQuickImageProvider.Image)  # type: ignore[attr-defined]
        self._lock = threading.Lock()
        self._frame = QImage()

    def set_frame(self, frame: QImage) -> None:
        with self._lock:
            self._frame = frame.copy()

    def requestImage(self, _image_id: str, size: QSize, requested_size: QSize) -> QImage:
        with self._lock:
            frame = self._frame.copy()
        if size is not None:
            size.setWidth(frame.width())
            size.setHeight(frame.height())
        if requested_size is not None and not requested_size.isEmpty() and not frame.isNull():
            frame = frame.scaled(requested_size, Qt.AspectRatioMode.KeepAspectRatio, Qt.TransformationMode.SmoothTransformation)
        return frame


class TrackingWorker(QObject):
    frame_ready = Signal(QImage, object)
    metrics_ready = Signal(object)
    error = Signal(str)
    stopped = Signal()
    set_control_requested = Signal(bool)
    set_smoothing_requested = Signal(str)
    set_modules_requested = Signal(bool, bool)
    configure_camera_requested = Signal(str, int, int, int)
    set_profile_requested = Signal(object)
    set_delegate_requested = Signal(str)
    stop_requested = Signal()

    def __init__(self, camera_name: str, width: int, height: int, fps: int, profile: Profile):
        super().__init__()
        self.camera_name = camera_name
        self.width, self.height, self.fps = width, height, fps
        self.profile = profile
        self.delegate = "cpu"
        self._timer: QTimer | None = None
        self._camera = None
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

    @Slot()
    def start(self) -> None:
        try:
            from .app import model_path

            self._camera = LatestFrameCamera(self.camera_name, self.width, self.height, self.fps)
            self._frame_stream = FrameStream()
            self._hands = MediaPipeHandBackend(model_path("hand_landmarker.task"), "video", self.delegate)
            self._auxiliary = AuxiliaryTracker(
                pose_model_path=model_path("pose_landmarker_lite.task") if self.profile.tracking.body else None,
                face_model_path=model_path("face_landmarker.task") if self.profile.tracking.face else None,
                body_fps=self._pose_fps or 6.0,
                face_fps=self._face_fps or 10.0,
            ) if self.profile.tracking.body or self.profile.tracking.face else None
            apply_preset(self._controller.cfg, self.profile.cursor_preset)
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

    @Slot(str)
    def set_smoothing(self, algorithm: str) -> None:
        if algorithm not in ("raw", "one-euro", "ema", "kalman"):
            return
        self._controller.cfg.smoothing = algorithm
        self._controller._reanchor()

    @Slot(str, int, int, int)
    def configure_camera(self, name: str, width: int, height: int, fps: int) -> None:
        self.camera_name = name
        self.width, self.height, self.fps = width, height, fps
        self.restart()

    @Slot(bool, bool)
    def set_tracking_modules(self, body: bool, face: bool) -> None:
        self.profile.tracking.body = body
        self.profile.tracking.face = face
        self.restart()

    @Slot(object)
    def set_profile(self, profile: Profile) -> None:
        self.profile = profile
        self.restart()

    @Slot(str)
    def set_delegate(self, delegate: str) -> None:
        if delegate not in ("cpu", "gpu"):
            return
        self.delegate = delegate
        self.restart()

    @Slot()
    def restart(self) -> None:
        self._cleanup()
        self._closed = False
        self.start()

    @Slot()
    def _tick(self) -> None:
        if self._camera is None or self._hands is None:
            return
        started = time.monotonic()
        try:
            captured = self._camera.read(self._sequence, timeout=0.001)
        except TimeoutError:
            return
        except Exception as exc:  # noqa: BLE001 - camera backend errors vary by device/driver.
            self.error.emit(str(exc))
            return
        self._sequence = captured.sequence
        self._frame_stream.publish(captured)
        frame = cv2.flip(captured.image, 1)
        height, width = frame.shape[:2]
        timestamp = max(int(captured.captured_at * 1000), self._last_timestamp + 1)
        self._last_timestamp = timestamp
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
        inference_started = time.monotonic()
        detection = self._hands.submit(image, timestamp)
        self._inference_times.append((time.monotonic() - inference_started) * 1000)
        if self._auxiliary is not None:
            self._auxiliary.submit(frame, self._sequence, timestamp)
        hand_points: list[dict[str, float]] = []
        events: list[str] = []
        if detection is not None and detection.landmarks:
            hand_pose = analyse(detection.landmarks, width / height, self._controller.cfg)
            if self._control_enabled:
                self._controller.update(hand_pose, timestamp / 1000)
            hand_points = [{"x": float(point.x), "y": float(point.y)} for point in detection.landmarks]
            for index, landmarks in enumerate(detection.hands):
                if not landmarks:
                    continue
                identity = detection.handedness[index] if index < len(detection.handedness) else f"hand-{index}"
                pose = analyse(landmarks, width / height, self._controller.cfg)
                for event in self._recognizer.update(identity, pose, timestamp / 1000):
                    if event.kind == "trigger":
                        events.append(f"{identity}: {event.gesture}")
        elif self._control_enabled:
            self._controller.lost()
        provider_frame = QImage(
            rgb.data, width, height, int(rgb.strides[0]), QImage.Format.Format_RGB888,
        ).copy()
        self._events = (events + self._events)[:40]
        self.frame_ready.emit(provider_frame, {"hand": hand_points})
        self._processing_times.append((time.monotonic() - started) * 1000)
        self._inference_count += 1
        now = time.monotonic()
        if now - self._last_metrics_at >= 0.25:
            elapsed = now - self._last_metrics_at
            aux = self._auxiliary.poll() if self._auxiliary else None
            body_points = []
            face_points = []
            if aux and aux.pose_landmarks:
                body_points = [{"x": float(point.x), "y": float(point.y)} for point in aux.pose_landmarks]
            if aux and aux.face_landmarks:
                face_points = [{"x": float(point.x), "y": float(point.y)} for point in aux.face_landmarks]
            self.metrics_ready.emit({
                "capture_fps": float(self._camera.stats["capture_fps"] or 0.0),
                "tracking_fps": self._inference_count / elapsed,
                "latency_p95": float(np.percentile(self._inference_times, 95)) if self._inference_times else 0.0,
                "processing_p95": float(np.percentile(self._processing_times, 95)) if self._processing_times else 0.0,
                "hand_points": hand_points,
                "body_points": body_points,
                "face_points": face_points,
                "events": self._events,
                "profile": self.profile.name,
                "input_enabled": self._control_enabled,
                "camera": self._camera.actual_settings,
            })
            self._last_metrics_at = now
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
        for resource in (self._camera, self._hands, self._auxiliary):
            if resource is not None:
                try:
                    resource.close()
                except Exception:
                    logger.exception("Error closing GUI tracking resource %r", resource)
        self._frame_stream.close()
        self._camera = self._hands = self._auxiliary = None
        self._mouse = NullMouse()
        self._controller = Controller(self._mouse)
        self._recognizer = GestureRecognizer(config=self._controller.cfg)
        self._control_enabled = False


class GuiBackend(QObject):
    frame_version_changed = Signal()
    metrics_changed = Signal()
    profile_changed = Signal()
    control_changed = Signal()
    error_changed = Signal()
    def __init__(self, provider: FrameProvider, args: argparse.Namespace, *, autostart: bool = True):
        super().__init__()
        self.provider = provider
        self.args = args
        self.profiles = ProfileManager()
        self.profile = self.profiles.active
        if args.profile:
            self.profile = self.profiles.select(args.profile)
        self.camera_name = args.camera
        self._frame_version = 0
        self._capture_fps = 0.0
        self._tracking_fps = 0.0
        self._latency_p95 = 0.0
        self._processing_p95 = 0.0
        self._hand_points: list = []
        self._body_points: list = []
        self._face_points: list = []
        self._events: list[str] = []
        self._error = ""
        self._input_enabled = False
        self._camera_summary = "Waiting for camera negotiation"
        self._worker = TrackingWorker(
            self.camera_name, args.width, args.height, args.fps, self.profile,
        )
        self._thread = QThread(self)
        self._worker.moveToThread(self._thread)
        self._thread.started.connect(self._worker.start)
        self._thread.finished.connect(self._worker.deleteLater)
        self._worker.set_control_requested.connect(self._worker.set_control_enabled)
        self._worker.set_smoothing_requested.connect(self._worker.set_smoothing)
        self._worker.set_modules_requested.connect(self._worker.set_tracking_modules)
        self._worker.configure_camera_requested.connect(self._worker.configure_camera)
        self._worker.set_profile_requested.connect(self._worker.set_profile)
        self._worker.set_delegate_requested.connect(self._worker.set_delegate)
        self._worker.stop_requested.connect(self._worker.stop)
        self._worker.stopped.connect(self._thread.quit, Qt.ConnectionType.DirectConnection)
        self._worker.frame_ready.connect(self._on_frame)
        self._worker.metrics_ready.connect(self._on_metrics)
        self._worker.error.connect(self._on_error)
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

    events = Property("QVariantList", _get_events, notify=metrics_changed)  # type: ignore[arg-type]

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

    def _get_hand_points(self) -> list:
        return self._hand_points

    handPoints = Property("QVariantList", _get_hand_points, notify=metrics_changed)  # type: ignore[arg-type]

    def _get_body_points(self) -> list:
        return self._body_points

    bodyPoints = Property("QVariantList", _get_body_points, notify=metrics_changed)  # type: ignore[arg-type]

    def _get_face_points(self) -> list:
        return self._face_points

    facePoints = Property("QVariantList", _get_face_points, notify=metrics_changed)  # type: ignore[arg-type]

    @Slot(QImage, object)
    def _on_frame(self, frame: QImage, _data: object) -> None:
        self.provider.set_frame(frame)
        self._frame_version += 1
        self.frame_version_changed.emit()

    @Slot(object)
    def _on_metrics(self, metrics: dict) -> None:
        self._capture_fps = metrics["capture_fps"]
        self._tracking_fps = metrics["tracking_fps"]
        self._latency_p95 = metrics["latency_p95"]
        self._processing_p95 = metrics["processing_p95"]
        self._hand_points = metrics["hand_points"]
        self._body_points = metrics["body_points"]
        self._face_points = metrics["face_points"]
        self._events = metrics["events"]
        self._camera_summary = str(metrics["camera"])
        self._input_enabled = metrics["input_enabled"]
        self.control_changed.emit()
        self.metrics_changed.emit()

    @Slot(str)
    def _on_error(self, message: str) -> None:
        self._error = message
        self.error_changed.emit()

    @Slot(bool)
    def setDesktopControl(self, enabled: bool) -> None:
        self._input_enabled = enabled
        self.control_changed.emit()
        self._worker.set_control_requested.emit(enabled)

    @Slot(str)
    def selectProfile(self, name: str) -> None:
        try:
            self.profile = self.profiles.select(name)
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
        self._worker.configure_camera_requested.emit(name, width, height, fps)

    @Slot()
    def closeWorker(self) -> None:
        if not self._thread.isRunning():
            return
        self._worker.stop_requested.emit()
        self._thread.wait(15000)

    @Slot()
    def stopTracking(self) -> None:
        self.setDesktopControl(False)
        if self._thread.isRunning():
            self._worker.stop_requested.emit()
            self._thread.wait(15000)


def launch(args: argparse.Namespace) -> int:
    app = cast(QApplication, QApplication.instance() or QApplication([]))
    app.setApplicationName("Kinetic")
    app.setDesktopFileName("kinetic")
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
    tray = QSystemTrayIcon(QIcon.fromTheme("camera-web"))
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
    result = app.exec()
    tray.hide()
    return result
