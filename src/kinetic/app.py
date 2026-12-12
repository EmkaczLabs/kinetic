"""Control the computer with hand gestures from a webcam (MediaPipe + uinput).

Modes switch by distance from the camera:
  desk   hand gestures drive the mouse
  couch  hand raised above the head = play/pause, swipe = seek
Presence runs in both: media pauses when you leave and resumes when you return.
"""

import argparse
import signal
import threading
import time
import urllib.request
from pathlib import Path

import cv2
import mediapipe as mp

from .actions import ActionRegistry
from .auxiliary import AuxiliaryTracker, FaceSignals
from .camera import LatestFrameCamera, print_camera_modes, print_cameras
from .couch import Body, CouchConfig, CouchGestures, ModeConfig, ModeSwitch
from .emergency import EmergencyStopServer, request_emergency_stop
from .events import EventBus
from .frames import FrameStream
from .gesture_engine import GestureEvent, GestureRecognizer
from .gestures import PRESETS, Config, Controller, analyse, apply_preset
from .keyboard import VirtualKeyboard
from .lifecycle import ShutdownRegistry
from .media import Desktop
from .metrics import (
    GpuUtilizationSampler,
    percentile,
    process_cpu_percent,
    process_cpu_ticks,
)
from .presence import Presence, PresenceConfig
from .profiles import ProfileManager, config_directory
from .tracking import HandDetection, MediaPipeHandBackend
from .vmouse import NullMouse, VirtualMouse

MODELS_DIR = Path(__file__).resolve().parents[2] / "models"
CONFIG_DIR = config_directory()
MODEL_URLS = {
    "hand_landmarker.task": "https://storage.googleapis.com/mediapipe-models/hand_landmarker/"
                            "hand_landmarker/float16/latest/hand_landmarker.task",
    "pose_landmarker_lite.task": "https://storage.googleapis.com/mediapipe-models/pose_landmarker/"
                                 "pose_landmarker_lite/float16/latest/pose_landmarker_lite.task",
    "face_landmarker.task": "https://storage.googleapis.com/mediapipe-models/face_landmarker/"
                            "face_landmarker/float16/latest/face_landmarker.task",
}
MODE_COLORS = {"move": (0, 200, 0), "scroll": (255, 160, 0), "clutch": (0, 200, 255), "off": (0, 0, 255),
               "couch": (255, 0, 200), "couch: hand up": (0, 255, 255)}


def model_path(name: str) -> str:
    path = MODELS_DIR / name
    if not path.exists():
        print(f"Downloading {name} to {path}", flush=True)
        path.parent.mkdir(parents=True, exist_ok=True)
        urllib.request.urlretrieve(MODEL_URLS[name], path)
    return str(path)


def draw(
    frame, hand_lms, label: str, pose, body, presence: str, raw_body, person: bool,
    face_landmarks=(), face_signals: FaceSignals | None = None,
) -> None:
    h, w = frame.shape[:2]
    for lm in hand_lms:
        cv2.circle(frame, (int(lm.x * w), int(lm.y * h)), 4, (255, 255, 255), -1)
    for lm in face_landmarks[::12]:
        cv2.circle(frame, (int(lm.x * w), int(lm.y * h)), 1, (160, 80, 255), -1)
    if body is not None:
        for i in (11, 12, 13, 14, 15, 16):
            x, y = body.pts[i] * h
            cv2.circle(frame, (int(x), int(y)), 6, (255, 0, 200), -1)
    cv2.putText(frame, label, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 1.0, MODE_COLORS.get(label, (200, 200, 200)), 2)
    info = f"presence {presence}"
    if raw_body is not None and raw_body.scale is not None:
        verdict = "person" if person else "ignored"
        info += f"  body {raw_body.scale:.2f}  face {raw_body.face:.2f}  ({verdict})"
    cv2.putText(frame, info, (10, 90), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1)
    if pose is not None:
        fingers = "".join("1" if v else "0" for v in pose.up.values())
        text = f"pinchI {pose.pinch_index:.2f}  pinchM {pose.pinch_middle:.2f}  up {fingers}"
        cv2.putText(frame, text, (10, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1)
    if face_signals is not None:
        text = f"eyes {face_signals.eye_openness:.2f}  mouth {face_signals.mouth_openness:.2f}  smile {face_signals.smile_blendshape:.2f}"
        cv2.putText(frame, text, (10, 120), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (210, 180, 255), 1)


class TimedMouse:
    """Record when an input event is submitted to the underlying mouse."""

    def __init__(self, mouse):
        self.mouse = mouse
        self.last_event_at: float | None = None

    def _call(self, name: str, *args) -> None:
        getattr(self.mouse, name)(*args)
        self.last_event_at = time.monotonic()

    def move(self, dx: int, dy: int) -> None:
        self._call("move", dx, dy)

    def scroll(self, hires: int) -> None:
        self._call("scroll", hires)

    def button(self, btn: int, down: bool) -> None:
        self._call("button", btn, down)

    def release_all(self) -> None:
        self._call("release_all")


def main() -> None:
    cfg, pcfg, mcfg = Config(), PresenceConfig(), ModeConfig()
    p = argparse.ArgumentParser(
        prog="kinetic",
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    p.add_argument("--camera", default="auto",
                   help="'auto' (first real webcam), an index, /dev/videoN or a /dev/v4l/by-id path")
    p.add_argument("--list-cameras", action="store_true", help="list cameras and exit")
    p.add_argument("--list-camera-modes", action="store_true",
                   help="list V4L2 formats, resolutions and rates for the selected camera")
    p.add_argument("--width", type=int, default=1280)
    p.add_argument("--height", type=int, default=720)
    p.add_argument("--fps", type=int, default=30, help="requested capture FPS (camera may negotiate lower)")
    p.add_argument("--pixel-format", choices=("auto", "mjpeg", "yuyv"), default="auto",
                   help="preferred V4L2 format; actual negotiated format is reported")
    p.add_argument("--mode", choices=("auto", "desk", "couch"), default=None)
    p.add_argument("--inference-mode", choices=("video", "live"), default="video",
                   help="hand inference mode: blocking VIDEO or asynchronous LIVE_STREAM")
    p.add_argument("--hand-delegate", choices=("cpu", "gpu"), default="cpu",
                   help="MediaPipe hand delegate; GPU requires a compatible EGL/OpenGL runtime")
    p.add_argument("--cursor-preset", choices=(*PRESETS, "custom"), default=None,
                   help="cursor tuning preset: precision, balanced, responsive, raw or custom")
    p.add_argument("--smoothing", choices=("raw", "one-euro", "ema", "kalman"), default=None,
                   help="override the preset's cursor smoothing algorithm")
    p.add_argument("--deadzone", type=float, default=None,
                   help="ignore filtered hand motion below this frame-height distance")
    p.add_argument("--max-hand-speed", type=float, default=None,
                   help="bound hand landmark movement in frame-height units per second")
    p.add_argument("--prediction-ms", type=float, default=None,
                   help="bounded cursor lead time in milliseconds (default: disabled)")
    p.add_argument("--prediction-max-displacement", type=float, default=None,
                   help="maximum normalized frame displacement added by prediction (default: 0.04)")
    p.add_argument("--control-region", type=float, nargs=4, default=None,
                   metavar=("LEFT", "TOP", "RIGHT", "BOTTOM"),
                   help="normalized hand control bounds (0..1), default: full camera frame")
    p.add_argument("--no-presence", action="store_true", help="do not pause media / lock when you leave")
    face_toggle = p.add_mutually_exclusive_group()
    face_toggle.add_argument("--face-tracking", dest="face_tracking", action="store_true",
                             help="enable local face landmarks and blendshape metrics (extra model download)")
    face_toggle.add_argument("--no-face-tracking", dest="face_tracking", action="store_false",
                             help="disable profile face tracking")
    p.set_defaults(face_tracking=None)
    p.add_argument("--profile", default=None, help="select a saved profile (Desktop, Gaming, Media, Discord, Custom)")
    p.add_argument("--list-profiles", action="store_true", help="list saved profiles and their module settings")
    p.add_argument("--stop", action="store_true", help="request emergency stop of the active Kinetic session")
    p.add_argument("--gui", action="store_true", help="open the Kinetic desktop application")
    p.add_argument("--enable-desktop-control", action="store_true", default=None,
                   help="enable uinput control when the selected profile disables it")
    p.add_argument("--body-fps", type=float, default=6.0,
                   help="maximum auxiliary body-pose inference rate")
    p.add_argument("--face-fps", type=float, default=10.0,
                   help="maximum auxiliary face-tracking inference rate")
    p.add_argument("--preview", action="store_true", help="show camera window with debug overlay")
    p.add_argument("--dry-run", action="store_true", help="detect gestures but send no mouse events or actions")
    p.add_argument("--metrics", action="store_true", help="print live capture and processing metrics")
    tunables = [(cfg, "sensitivity"), (cfg, "accel"), (cfg, "scroll_speed"), (cfg, "pinch_on"),
                (cfg, "pinch_off"), (cfg, "min_cutoff"), (cfg, "beta"), (pcfg, "pause_after"),
                (pcfg, "lock_after"), (mcfg, "couch_below"), (mcfg, "desk_above"), (mcfg, "min_body"),
                (mcfg, "min_face")]
    for obj, name in tunables:
        p.add_argument("--" + name.replace("_", "-"), type=float, default=None)
    args = p.parse_args()
    if args.stop:
        if request_emergency_stop():
            print("Emergency stop requested.", flush=True)
        else:
            print("No active Kinetic session accepted the emergency stop.", flush=True)
        return
    if args.gui:
        from .gui import launch

        raise SystemExit(launch(args))
    if args.list_cameras:
        print_cameras()
        return
    if args.list_camera_modes:
        print_camera_modes(args.camera)
        return
    profile_manager = ProfileManager()
    if args.list_profiles:
        for profile in profile_manager.config.profiles:
            print(f"{profile.name}: mode={profile.mode} cursor={profile.cursor_preset} "
                  f"input={'enabled' if profile.desktop_input_enabled else 'disabled'} "
                  f"hands={profile.tracking.hands} body={profile.tracking.body} face={profile.tracking.face}")
        return
    profile = None
    if args.profile:
        try:
            profile = profile_manager.select(args.profile)
        except (KeyError, ValueError) as exc:
            p.error(str(exc))
    requested_mode = args.mode
    args.mode = args.mode or (profile.mode if profile else "auto")
    args.cursor_preset = args.cursor_preset or (profile.cursor_preset if profile else "balanced")
    args.face_tracking = args.face_tracking if args.face_tracking is not None else bool(profile and profile.tracking.face)
    if profile is not None and not profile.tracking.body:
        if args.mode == "auto":
            if requested_mode is None:
                args.mode = "desk"
            else:
                p.error("automatic desk/couch mode requires body tracking")
        args.no_presence = True
    control_enabled = (
        args.enable_desktop_control if args.enable_desktop_control is not None
        else profile.desktop_input_enabled if profile else True
    )
    apply_preset(cfg, args.cursor_preset)
    for obj, name in tunables:
        value = getattr(args, name)
        if value is not None:
            setattr(obj, name, value)
    if args.smoothing is not None:
        cfg.smoothing = args.smoothing
    if args.deadzone is not None:
        cfg.deadzone = args.deadzone
    if args.max_hand_speed is not None:
        cfg.max_hand_speed = args.max_hand_speed
    if args.prediction_ms is not None:
        cfg.prediction_ms = args.prediction_ms
    if args.prediction_max_displacement is not None:
        cfg.prediction_max_displacement = args.prediction_max_displacement
    if args.control_region is not None:
        cfg.control_region = tuple(args.control_region)
    left, top, right, bottom = cfg.control_region
    if not (0 <= left < right <= 1 and 0 <= top < bottom <= 1):
        p.error("--control-region must be normalized as LEFT TOP RIGHT BOTTOM within 0..1")
    if cfg.deadzone < 0 or cfg.max_hand_speed <= 0 or cfg.prediction_ms < 0:
        p.error("--deadzone must be non-negative; --max-hand-speed must be positive; --prediction-ms must be non-negative")
    if cfg.prediction_max_displacement < 0:
        p.error("--prediction-max-displacement must be non-negative")

    shutdown = ShutdownRegistry()
    emergency_stop = threading.Event()
    try:
        mouse = NullMouse() if args.dry_run or not control_enabled else VirtualMouse()
        shutdown.register("mouse", mouse.close)
    except Exception:
        for error in shutdown.close():
            print(f"Cleanup error: {error}", flush=True)
        raise
    desktop = Desktop(dry_run=args.dry_run)
    actions = ActionRegistry(dry_run=args.dry_run)
    actions.register("media.play_pause", desktop.play_pause)
    actions.register("media.seek", desktop.seek)
    actions.register("notification.notify", desktop.notify)
    event_bus = EventBus()
    if args.metrics:
        event_bus.subscribe(
            GestureEvent,
            lambda event: print(f"gesture_trigger={event.hand_id}:{event.gesture}", flush=True)
            if event.kind == "trigger" else None,
        )
    try:
        hand_backend = None
        if profile is None or profile.tracking.hands:
            hand_backend = MediaPipeHandBackend(
                model_path("hand_landmarker.task"),
                inference_mode=args.inference_mode,
                delegate=args.hand_delegate,
            )
            shutdown.register("hand tracker", hand_backend.close)
    except Exception:
        for error in shutdown.close():
            print(f"Cleanup error: {error}", flush=True)
        raise
    need_pose = args.mode != "desk" or not args.no_presence
    try:
        auxiliary = AuxiliaryTracker(
            pose_model_path=model_path("pose_landmarker_lite.task") if need_pose else None,
            face_model_path=model_path("face_landmarker.task") if args.face_tracking else None,
            body_fps=args.body_fps,
            face_fps=args.face_fps,
        ) if need_pose or args.face_tracking else None
        if auxiliary is not None:
            shutdown.register("auxiliary trackers", auxiliary.close)
        cap = LatestFrameCamera(args.camera, args.width, args.height, args.fps,
                                pixel_format=args.pixel_format)
        shutdown.register("camera", cap.close)
        frame_stream = FrameStream()
        shutdown.register("shared frame stream", frame_stream.close)
        frame_subscription = frame_stream.subscribe()
        shutdown.register("application frame subscription", frame_subscription.close)
    except Exception:
        for error in shutdown.close():
            print(f"Cleanup error: {error}", flush=True)
        raise

    timed_mouse = TimedMouse(mouse)
    ctl = Controller(
        timed_mouse,
        cfg,
        on_toggle=lambda on: actions.execute("notification.notify", f"Hand mouse {'ON' if on else 'OFF'}"),
    )
    gesture_recognizer = GestureRecognizer(config=cfg)

    keyboard_holder: dict[str, VirtualKeyboard] = {}

    def send_shortcut(shortcut: str) -> None:
        if not control_enabled:
            raise PermissionError("desktop input is disabled for the selected profile")
        if "keyboard" not in keyboard_holder:
            keyboard_holder["keyboard"] = VirtualKeyboard()
            shutdown.register("virtual keyboard", keyboard_holder["keyboard"].close)
        keyboard_holder["keyboard"].shortcut(shortcut)

    def key_down(key: str) -> None:
        if not control_enabled:
            raise PermissionError("desktop input is disabled for the selected profile")
        if "keyboard" not in keyboard_holder:
            keyboard_holder["keyboard"] = VirtualKeyboard()
            shutdown.register("virtual keyboard", keyboard_holder["keyboard"].close)
        keyboard_holder["keyboard"].key_down(key)

    def key_up(key: str) -> None:
        if "keyboard" in keyboard_holder:
            keyboard_holder["keyboard"].key_up(key)

    def release_inputs() -> None:
        try:
            ctl.lost()
        finally:
            if "keyboard" in keyboard_holder:
                keyboard_holder["keyboard"].release_all()

    shutdown.register("cursor controller", release_inputs)
    actions.register("keyboard.shortcut", send_shortcut)
    actions.register("keyboard.key_down", key_down)
    actions.register("keyboard.key_up", key_up)
    try:
        emergency_server = EmergencyStopServer(emergency_stop.set)
        shutdown.register("emergency stop", emergency_server.close)
    except OSError:
        for error in shutdown.close():
            print(f"Cleanup error: {error}", flush=True)
        raise
    couch = CouchGestures(CouchConfig())
    modes = ModeSwitch("couch" if args.mode == "couch" else "desk", mcfg)
    presence = None if args.no_presence else Presence(desktop, pcfg)
    print(f"Kinetic running in {modes.mode} mode. Ctrl+C to quit.", flush=True)
    if not need_pose:
        print("Pose inference disabled (forced desk mode with presence off).", flush=True)
    if args.metrics:
        print(f"Camera settings: {cap.actual_settings}", flush=True)

    last_ts = -1
    last_hand = -1e9
    sequence = 0
    body: Body | None = None
    raw_body: Body | None = None
    scale: float | None = None
    last_face_landmarks = ()
    last_face_signals: FaceSignals | None = None
    last_auxiliary_sequence = -1
    last_pose_timestamp = -1
    last_face_timestamp = -1
    infer_latencies: list[float] = []
    pose_latencies: list[float] = []
    face_latencies: list[float] = []
    processing_latencies: list[float] = []
    frame_queue_ages: list[float] = []
    input_latencies: list[float] = []
    last_hand_result_timestamp = -1
    last_hand_result_at = 0.0
    last_hand_landmarks = []
    last_hand_pose = None
    last_label = "none"
    tracking_lost = False
    known_hand_ids: set[str] = set()
    metrics_at = time.monotonic()
    inference_window = 0
    cpu_ticks = process_cpu_ticks()
    gpu_sampler = GpuUtilizationSampler() if args.metrics else None

    def close_gestures() -> None:
        for event in gesture_recognizer.lose_all(time.monotonic()):
            event_bus.publish(event)

    try:
        while not emergency_stop.is_set():
            try:
                captured = cap.read(sequence)
            except TimeoutError:
                if args.metrics:
                    print(f"Waiting for camera recovery: {cap.stats['error'] or 'no frame yet'}", flush=True)
                continue
            frame_stream.publish(captured)
            captured = frame_subscription.read(timeout=0.0)
            sequence = captured.sequence
            frame = captured.image
            captured_at = captured.captured_at
            processing_start = time.monotonic()
            frame = cv2.flip(frame, 1)  # mirror: hand right = cursor right
            h, w = frame.shape[:2]
            t = captured_at
            queue_age = max(0.0, processing_start - captured_at)
            frame_queue_ages.append(queue_age * 1000)
            ts = max(int(t * 1000), last_ts + 1)
            last_ts = ts
            image = mp.Image(image_format=mp.ImageFormat.SRGB, data=cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
            pose_updated = False
            if auxiliary is not None:
                auxiliary.submit(frame, sequence, ts)
                snapshot = auxiliary.poll()
                if snapshot is not None and snapshot.sequence > last_auxiliary_sequence:
                    last_auxiliary_sequence = snapshot.sequence
                    if snapshot.pose_timestamp_ms > last_pose_timestamp:
                        last_pose_timestamp = snapshot.pose_timestamp_ms
                        pose_updated = True
                        pose_latencies.append(snapshot.pose_inference_ms)
                        raw_body = None
                        if snapshot.pose_landmarks:
                            raw_body = Body.from_landmarks(snapshot.pose_landmarks, w / h)
                            body = raw_body if raw_body.is_person(mcfg) else None
                        else:
                            body = None
                        scale = body.scale if body is not None else None
                    if snapshot.face_timestamp_ms > last_face_timestamp:
                        last_face_timestamp = snapshot.face_timestamp_ms
                        face_latencies.append(snapshot.face_inference_ms)
                        last_face_landmarks = snapshot.face_landmarks or ()
                        last_face_signals = snapshot.face_signals
                if last_pose_timestamp >= 0 and ts - last_pose_timestamp > 1000:
                    body = raw_body = None
                    scale = None

            detection: HandDetection | None = None
            if modes.mode == "desk" and hand_backend is not None:
                detection = hand_backend.submit(image, ts)

            if modes.mode == "desk":
                if args.inference_mode == "live" and hand_backend is not None:
                    detection = hand_backend.poll()
                if detection is not None and detection.timestamp_ms > last_hand_result_timestamp:
                    last_hand_result_timestamp = detection.timestamp_ms
                    last_hand_result_at = detection.timestamp_ms / 1000
                    infer_latencies.append(detection.inference_ms)
                    inference_window += 1
                    last_hand_landmarks = detection.landmarks
                    last_hand_pose = None
                    observed_ids: set[str] = set()
                    for hand_index, hand_landmarks in enumerate(detection.hands or (tuple(detection.landmarks),)):
                        if not hand_landmarks:
                            continue
                        hand_id = detection.handedness[hand_index] if hand_index < len(detection.handedness) else f"hand-{hand_index}"
                        observed_ids.add(hand_id)
                        hand_pose = analyse(hand_landmarks, w / h, cfg)
                        gesture_events = gesture_recognizer.update(hand_id, hand_pose, last_hand_result_at)
                        for event in gesture_events:
                            event_bus.publish(event)
                    for missing_id in known_hand_ids - observed_ids:
                        for event in gesture_recognizer.lose_hand(missing_id, last_hand_result_at):
                            event_bus.publish(event)
                    known_hand_ids = observed_ids
                    if detection.landmarks:
                        last_hand_pose = analyse(detection.landmarks, w / h, cfg)
                        last_label = ctl.update(last_hand_pose, last_hand_result_at)
                        last_hand = last_hand_result_at
                        tracking_lost = False
                    else:
                        release_inputs()
                        for event in gesture_recognizer.lose_all(last_hand_result_at):
                            event_bus.publish(event)
                        known_hand_ids.clear()
                        last_label = "off" if not ctl.enabled else "none"
                        tracking_lost = True
                elif (
                    args.inference_mode == "live"
                    and not tracking_lost
                    and t - last_hand_result_at > 0.25
                ):
                    release_inputs()
                    for event in gesture_recognizer.lose_all(t):
                        event_bus.publish(event)
                    known_hand_ids.clear()
                    last_label = "off" if not ctl.enabled else "none"
                    tracking_lost = True
                hand_lms = last_hand_landmarks
                pose = last_hand_pose
                label = last_label
            else:
                label = "couch"
                action = None
                if pose_updated:
                    raised = body.raised_wrist() if body is not None else None
                    if body is not None and raised is not None and scale:
                        high = body.hand_high(raised[0])
                        if high:
                            label = "couch: hand up"
                        action = couch.update(body.pts[raised[0]], scale, high, t)
                    else:
                        action = couch.update(None, 0.0, False, t)
                if action == "play_pause":
                    actions.execute("media.play_pause")
                elif action in ("seek+", "seek-"):
                    actions.execute("media.seek", couch.cfg.seek_seconds * (1 if action == "seek+" else -1))

            if need_pose:
                if presence is not None:
                    presence.update(body is not None or t - last_hand < 1.0, t)
                if args.mode == "auto" and pose_updated and modes.update(scale, t):
                    release_inputs()
                    for event in gesture_recognizer.lose_all(t):
                        event_bus.publish(event)
                    known_hand_ids.clear()
                    couch.reset()
                    actions.execute("notification.notify", f"Mode: {modes.mode}")

            if args.preview:
                draw(frame, hand_lms, label, pose, body,
                     presence.state if presence else "off", raw_body, scale is not None,
                     last_face_landmarks, last_face_signals)
                cv2.imshow("Kinetic", frame)
                if cv2.waitKey(1) & 0xFF in (27, ord("q")):
                    break
            processing_end = time.monotonic()
            processing_latencies.append((processing_end - processing_start) * 1000)
            if timed_mouse.last_event_at is not None and timed_mouse.last_event_at >= processing_start:
                input_source_time = last_hand_result_timestamp / 1000 if last_hand_result_timestamp >= 0 else captured_at
                input_latencies.append((timed_mouse.last_event_at - input_source_time) * 1000)
            if args.metrics and processing_end - metrics_at >= 2.0:
                elapsed = processing_end - metrics_at
                inf_fps = inference_window / elapsed
                capture_stats = cap.stats
                hand_stats = hand_backend.stats if hand_backend is not None else {
                    "unreturned_requests": 0, "replaced_results": 0,
                }
                current_cpu_ticks = process_cpu_ticks()
                process_cpu_pct = process_cpu_percent(cpu_ticks, current_cpu_ticks, elapsed)
                cpu_ticks = current_cpu_ticks
                gpu_pct = gpu_sampler.utilization_percent if gpu_sampler else None
                if auxiliary is not None and auxiliary.error:
                    print(auxiliary.error, flush=True)
                cpu_text = f"{process_cpu_pct:.1f}" if process_cpu_pct is not None else "unavailable"
                gpu_text = f"{gpu_pct:.0f}" if gpu_pct is not None else "unavailable"
                input_metric = (
                    "read_to_mouse_call_ms_p95" if args.dry_run or not control_enabled
                    else "read_to_uinput_ms_p95"
                )
                print(
                    "metrics "
                    f"capture_fps={capture_stats['capture_fps']:.1f} "
                    f"inference_fps={inf_fps:.1f} "
                    f"frame_queue_age_ms p50/p95/p99="
                    f"{percentile(frame_queue_ages, .50):.1f}/{percentile(frame_queue_ages, .95):.1f}/{percentile(frame_queue_ages, .99):.1f} "
                    f"hand_inference_ms p50/p95/p99="
                    f"{percentile(infer_latencies, .50):.1f}/{percentile(infer_latencies, .95):.1f}/{percentile(infer_latencies, .99):.1f} "
                    f"pose_inference_ms_p95={percentile(pose_latencies, .95):.1f} "
                    f"face_inference_ms_p95={percentile(face_latencies, .95):.1f} "
                    f"processing_ms p50/p95/p99="
                    f"{percentile(processing_latencies, .50):.1f}/{percentile(processing_latencies, .95):.1f}/{percentile(processing_latencies, .99):.1f} "
                    f"{input_metric}={percentile(input_latencies, .95):.1f} "
                    f"dropped_frames={capture_stats['dropped_frames']} "
                    f"hand_unreturned={hand_stats['unreturned_requests']} "
                    f"hand_replaced_results={hand_stats['replaced_results']} "
                    f"process_cpu_one_core_pct={cpu_text} gpu_device_pct={gpu_text}",
                    flush=True,
                )
                metrics_at = processing_end
                inference_window = 0
                infer_latencies.clear()
                pose_latencies.clear()
                face_latencies.clear()
                processing_latencies.clear()
                frame_queue_ages.clear()
                input_latencies.clear()
        if emergency_stop.is_set():
            print("Emergency stop received; releasing virtual input.", flush=True)
    except KeyboardInterrupt:
        pass
    finally:
        previous_sigint = signal.signal(signal.SIGINT, signal.SIG_IGN)
        try:
            if gpu_sampler is not None:
                shutdown.register("GPU metrics", gpu_sampler.close)
            shutdown.register("gesture engine", close_gestures)
            shutdown.register("OpenCV windows", cv2.destroyAllWindows)
            for error in shutdown.close():
                print(f"Cleanup error: {error}", flush=True)
        finally:
            signal.signal(signal.SIGINT, previous_sigint)
