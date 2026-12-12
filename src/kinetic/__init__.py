"""Control the computer with hand gestures from a webcam (MediaPipe + uinput).

Modes switch by distance from the camera:
  desk   hand gestures drive the mouse
  couch  hand raised above the head = play/pause, swipe = seek
Presence runs in both: media pauses when you leave and resumes when you return.
"""

import argparse
import os
import signal
import time
import urllib.request
from pathlib import Path

import cv2
import mediapipe as mp
from mediapipe.tasks.python import BaseOptions, vision

from .camera import LatestFrameCamera, print_camera_modes, print_cameras
from .couch import Body, CouchConfig, CouchGestures, ModeConfig, ModeSwitch
from .gestures import PRESETS, Config, Controller, analyse, apply_preset
from .media import Desktop
from .metrics import (
    GpuUtilizationSampler,
    percentile,
    process_cpu_percent,
    process_cpu_ticks,
)
from .presence import Presence, PresenceConfig
from .tracking import HandDetection, MediaPipeHandBackend
from .vmouse import NullMouse, VirtualMouse

MODELS_DIR = Path(__file__).resolve().parents[2] / "models"
CONFIG_DIR = Path(os.environ.get("XDG_CONFIG_HOME", "~/.config")).expanduser() / "kinetic"
MODEL_URLS = {
    "hand_landmarker.task": "https://storage.googleapis.com/mediapipe-models/hand_landmarker/"
                            "hand_landmarker/float16/latest/hand_landmarker.task",
    "pose_landmarker_lite.task": "https://storage.googleapis.com/mediapipe-models/pose_landmarker/"
                                 "pose_landmarker_lite/float16/latest/pose_landmarker_lite.task",
}
DESK_POSE_EVERY = 5   # at the desk the body model only feeds presence and distance, so run it less often
MODE_COLORS = {"move": (0, 200, 0), "scroll": (255, 160, 0), "clutch": (0, 200, 255), "off": (0, 0, 255),
               "couch": (255, 0, 200), "couch: hand up": (0, 255, 255)}


def model_path(name: str) -> str:
    path = MODELS_DIR / name
    if not path.exists():
        print(f"Downloading {name} to {path}", flush=True)
        path.parent.mkdir(parents=True, exist_ok=True)
        urllib.request.urlretrieve(MODEL_URLS[name], path)
    return str(path)


def draw(frame, hand_lms, label: str, pose, body, presence: str, raw_body, person: bool) -> None:
    h, w = frame.shape[:2]
    for lm in hand_lms:
        cv2.circle(frame, (int(lm.x * w), int(lm.y * h)), 4, (255, 255, 255), -1)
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
    p.add_argument("--mode", choices=("auto", "desk", "couch"), default="auto")
    p.add_argument("--inference-mode", choices=("video", "live"), default="video",
                   help="hand inference mode: blocking VIDEO or asynchronous LIVE_STREAM")
    p.add_argument("--hand-delegate", choices=("cpu", "gpu"), default="cpu",
                   help="MediaPipe hand delegate; GPU requires a compatible EGL/OpenGL runtime")
    p.add_argument("--cursor-preset", choices=(*PRESETS, "custom"), default="balanced",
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
    if args.list_cameras:
        print_cameras()
        return
    if args.list_camera_modes:
        print_camera_modes(args.camera)
        return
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

    mouse = NullMouse() if args.dry_run else VirtualMouse()
    desktop = Desktop(dry_run=args.dry_run)
    hand_backend = MediaPipeHandBackend(
        model_path("hand_landmarker.task"),
        inference_mode=args.inference_mode,
        delegate=args.hand_delegate,
    )
    need_pose = args.mode != "desk" or not args.no_presence
    poses = vision.PoseLandmarker.create_from_options(vision.PoseLandmarkerOptions(
        base_options=BaseOptions(model_asset_path=model_path("pose_landmarker_lite.task")),
        running_mode=vision.RunningMode.VIDEO, min_pose_detection_confidence=0.7)) if need_pose else None
    cap = LatestFrameCamera(args.camera, args.width, args.height, args.fps,
                            pixel_format=args.pixel_format)

    timed_mouse = TimedMouse(mouse)
    ctl = Controller(timed_mouse, cfg, on_toggle=lambda on: desktop.notify(f"Hand mouse {'ON' if on else 'OFF'}"))
    couch = CouchGestures(CouchConfig())
    modes = ModeSwitch("couch" if args.mode == "couch" else "desk", mcfg)
    presence = None if args.no_presence else Presence(desktop, pcfg)
    print(f"Kinetic running in {modes.mode} mode. Ctrl+C to quit.", flush=True)
    if not need_pose:
        print("Pose inference disabled (forced desk mode with presence off).", flush=True)
    if args.metrics:
        print(f"Camera settings: {cap.actual_settings}", flush=True)

    raw_body = None
    last_ts = -1
    last_hand = -1e9
    frame_no = 0
    sequence = 0
    scale = None
    infer_latencies: list[float] = []
    pose_latencies: list[float] = []
    processing_latencies: list[float] = []
    frame_queue_ages: list[float] = []
    input_latencies: list[float] = []
    last_hand_result_timestamp = -1
    last_hand_result_at = 0.0
    last_hand_landmarks = []
    last_hand_pose = None
    last_label = "none"
    tracking_lost = False
    metrics_at = time.monotonic()
    inference_window = 0
    cpu_ticks = process_cpu_ticks()
    gpu_sampler = GpuUtilizationSampler() if args.metrics else None
    try:
        while True:
            try:
                captured = cap.read(sequence)
            except TimeoutError:
                if args.metrics:
                    print(f"Waiting for camera recovery: {cap.stats['error'] or 'no frame yet'}", flush=True)
                continue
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
            frame_no += 1
            image = mp.Image(image_format=mp.ImageFormat.SRGB, data=cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))

            body = None
            run_pose = poses is not None and (modes.mode == "couch" or frame_no % DESK_POSE_EVERY == 0)
            detection: HandDetection | None = None
            if modes.mode == "desk":
                detection = hand_backend.submit(image, ts)

            if run_pose and poses is not None:
                pose_start = time.monotonic()
                res = poses.detect_for_video(image, ts)
                pose_latencies.append((time.monotonic() - pose_start) * 1000)
                raw_body = None
                if res.pose_landmarks:
                    body = raw_body = Body.from_landmarks(res.pose_landmarks[0], w / h)
                    if not body.is_person(mcfg):
                        body = None
                scale = body.scale if body is not None else None

            if modes.mode == "desk":
                if args.inference_mode == "live":
                    detection = hand_backend.poll()
                if detection is not None and detection.timestamp_ms > last_hand_result_timestamp:
                    last_hand_result_timestamp = detection.timestamp_ms
                    last_hand_result_at = detection.timestamp_ms / 1000
                    infer_latencies.append(detection.inference_ms)
                    inference_window += 1
                    last_hand_landmarks = detection.landmarks
                    last_hand_pose = None
                    if detection.landmarks:
                        last_hand_pose = analyse(detection.landmarks, w / h, cfg)
                        last_label = ctl.update(last_hand_pose, last_hand_result_at)
                        last_hand = last_hand_result_at
                        tracking_lost = False
                    else:
                        ctl.lost()
                        last_label = "off" if not ctl.enabled else "none"
                        tracking_lost = True
                elif (
                    args.inference_mode == "live"
                    and not tracking_lost
                    and t - last_hand_result_at > 0.25
                ):
                    ctl.lost()
                    last_label = "off" if not ctl.enabled else "none"
                    tracking_lost = True
                hand_lms = last_hand_landmarks
                pose = last_hand_pose
                label = last_label
            else:
                label = "couch"
                raised = body.raised_wrist() if body is not None else None
                if body is not None and raised is not None and scale:
                    high = body.hand_high(raised[0])
                    if high:
                        label = "couch: hand up"
                    action = couch.update(body.pts[raised[0]], scale, high, t)
                else:
                    action = couch.update(None, 0.0, False, t)
                if action == "play_pause":
                    desktop.play_pause()
                elif action in ("seek+", "seek-"):
                    desktop.seek(couch.cfg.seek_seconds * (1 if action == "seek+" else -1))

            if run_pose:
                if presence is not None:
                    presence.update(body is not None or t - last_hand < 1.0, t)
                if args.mode == "auto" and modes.update(scale, t):
                    ctl.lost()
                    couch.reset()
                    desktop.notify(f"Mode: {modes.mode}")

            if args.preview:
                draw(frame, hand_lms, label, pose, body,
                     presence.state if presence else "off", raw_body, scale is not None)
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
                hand_stats = hand_backend.stats
                current_cpu_ticks = process_cpu_ticks()
                process_cpu_pct = process_cpu_percent(cpu_ticks, current_cpu_ticks, elapsed)
                cpu_ticks = current_cpu_ticks
                gpu_pct = gpu_sampler.utilization_percent if gpu_sampler else None
                cpu_text = f"{process_cpu_pct:.1f}" if process_cpu_pct is not None else "unavailable"
                gpu_text = f"{gpu_pct:.0f}" if gpu_pct is not None else "unavailable"
                input_metric = "read_to_mouse_call_ms_p95" if args.dry_run else "read_to_uinput_ms_p95"
                print(
                    "metrics "
                    f"capture_fps={capture_stats['capture_fps']:.1f} "
                    f"inference_fps={inf_fps:.1f} "
                    f"frame_queue_age_ms p50/p95/p99="
                    f"{percentile(frame_queue_ages, .50):.1f}/{percentile(frame_queue_ages, .95):.1f}/{percentile(frame_queue_ages, .99):.1f} "
                    f"hand_inference_ms p50/p95/p99="
                    f"{percentile(infer_latencies, .50):.1f}/{percentile(infer_latencies, .95):.1f}/{percentile(infer_latencies, .99):.1f} "
                    f"pose_inference_ms_p95={percentile(pose_latencies, .95):.1f} "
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
                processing_latencies.clear()
                frame_queue_ages.clear()
                input_latencies.clear()
    except KeyboardInterrupt:
        pass
    finally:
        previous_sigint = signal.signal(signal.SIGINT, signal.SIG_IGN)
        try:
            if gpu_sampler is not None:
                gpu_sampler.close()
            mouse.close()
            cap.close()
            hand_backend.close()
            if poses is not None:
                poses.close()
            cv2.destroyAllWindows()
        finally:
            signal.signal(signal.SIGINT, previous_sigint)
