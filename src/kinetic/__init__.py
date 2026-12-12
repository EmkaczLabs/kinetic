"""Control the computer with hand gestures from a webcam (MediaPipe + uinput).

Modes switch by distance from the camera:
  desk   hand gestures drive the mouse
  couch  hand raised above the head = play/pause, swipe = seek
Presence runs in both: media pauses when you leave and resumes when you return.
"""

import argparse
import os
import time
import urllib.request
from pathlib import Path

import cv2
import mediapipe as mp
from mediapipe.tasks.python import BaseOptions, vision

from .camera import LatestFrameCamera, print_cameras
from .couch import Body, CouchConfig, CouchGestures, ModeConfig, ModeSwitch
from .gestures import Config, Controller, analyse
from .media import Desktop
from .presence import Presence, PresenceConfig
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


def percentile(values: list[float], pct: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    index = min(int((len(ordered) - 1) * pct), len(ordered) - 1)
    return ordered[index]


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
    p.add_argument("--width", type=int, default=1280)
    p.add_argument("--height", type=int, default=720)
    p.add_argument("--fps", type=int, default=60)
    p.add_argument("--mode", choices=("auto", "desk", "couch"), default="auto")
    p.add_argument("--no-presence", action="store_true", help="do not pause media / lock when you leave")
    p.add_argument("--preview", action="store_true", help="show camera window with debug overlay")
    p.add_argument("--dry-run", action="store_true", help="detect gestures but send no mouse events or actions")
    p.add_argument("--metrics", action="store_true", help="print live capture and processing metrics")
    tunables = [(cfg, "sensitivity"), (cfg, "accel"), (cfg, "scroll_speed"), (cfg, "pinch_on"),
                (cfg, "pinch_off"), (cfg, "min_cutoff"), (cfg, "beta"), (pcfg, "pause_after"),
                (pcfg, "lock_after"), (mcfg, "couch_below"), (mcfg, "desk_above"), (mcfg, "min_body"),
                (mcfg, "min_face")]
    for obj, name in tunables:
        p.add_argument("--" + name.replace("_", "-"), type=float, default=getattr(obj, name))
    args = p.parse_args()
    if args.list_cameras:
        print_cameras()
        return
    for obj, name in tunables:
        setattr(obj, name, getattr(args, name))

    mouse = NullMouse() if args.dry_run else VirtualMouse()
    desktop = Desktop(dry_run=args.dry_run)
    desk_hands = vision.HandLandmarker.create_from_options(vision.HandLandmarkerOptions(
        base_options=BaseOptions(model_asset_path=model_path("hand_landmarker.task")), running_mode=vision.RunningMode.VIDEO, num_hands=1))
    need_pose = args.mode != "desk" or not args.no_presence
    poses = vision.PoseLandmarker.create_from_options(vision.PoseLandmarkerOptions(
        base_options=BaseOptions(model_asset_path=model_path("pose_landmarker_lite.task")),
        running_mode=vision.RunningMode.VIDEO, min_pose_detection_confidence=0.7)) if need_pose else None
    cap = LatestFrameCamera(args.camera, args.width, args.height, args.fps)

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
    processing_latencies: list[float] = []
    frame_ages: list[float] = []
    input_latencies: list[float] = []
    metrics_at = time.monotonic()
    inference_count = 0
    inference_window = 0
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
            frame_age = max(0.0, processing_start - captured_at)
            frame_ages.append(frame_age * 1000)
            ts = max(int(t * 1000), last_ts + 1)
            last_ts = ts
            frame_no += 1
            image = mp.Image(image_format=mp.ImageFormat.SRGB, data=cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))

            body = None
            run_pose = poses is not None and (modes.mode == "couch" or frame_no % DESK_POSE_EVERY == 0)
            inference_start = time.monotonic()
            if run_pose and poses is not None:
                res = poses.detect_for_video(image, ts)
                raw_body = None
                if res.pose_landmarks:
                    body = raw_body = Body.from_landmarks(res.pose_landmarks[0], w / h)
                    if not body.is_person(mcfg):
                        body = None
                scale = body.scale if body is not None else None

            hand_lms, pose = [], None
            if modes.mode == "desk":
                result = desk_hands.detect_for_video(image, ts)
                if result.hand_landmarks:
                    hand_lms = result.hand_landmarks[0]
                    pose = analyse(hand_lms, w / h, cfg)
                    label = ctl.update(pose, t)
                    last_hand = t
                else:
                    ctl.lost()
                    label = "off" if not ctl.enabled else "none"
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

            inference_end = time.monotonic()
            infer_latencies.append((inference_end - inference_start) * 1000)
            inference_count += 1
            inference_window += 1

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
                input_latencies.append((timed_mouse.last_event_at - captured_at) * 1000)
            if args.metrics and processing_end - metrics_at >= 2.0:
                elapsed = processing_end - metrics_at
                inf_fps = inference_window / elapsed
                capture_stats = cap.stats
                print(
                    "metrics "
                    f"capture_fps={capture_stats['capture_fps']:.1f} "
                    f"inference_fps={inf_fps:.1f} "
                    f"frame_age_ms p50/p95/p99="
                    f"{percentile(frame_ages, .50):.1f}/{percentile(frame_ages, .95):.1f}/{percentile(frame_ages, .99):.1f} "
                    f"inference_ms p50/p95/p99="
                    f"{percentile(infer_latencies, .50):.1f}/{percentile(infer_latencies, .95):.1f}/{percentile(infer_latencies, .99):.1f} "
                    f"processing_ms p50/p95/p99="
                    f"{percentile(processing_latencies, .50):.1f}/{percentile(processing_latencies, .95):.1f}/{percentile(processing_latencies, .99):.1f} "
                    f"capture_to_input_ms_p95={percentile(input_latencies, .95):.1f} "
                    f"dropped_frames={capture_stats['dropped_frames']} cpu_gpu=unavailable",
                    flush=True,
                )
                metrics_at = processing_end
                inference_window = 0
                infer_latencies.clear()
                processing_latencies.clear()
                frame_ages.clear()
                input_latencies.clear()
    except KeyboardInterrupt:
        pass
    finally:
        mouse.close()
        cap.close()
        for model in (desk_hands, poses):
            if model is not None:
                model.close()
        cv2.destroyAllWindows()
