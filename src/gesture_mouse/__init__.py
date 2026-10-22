"""Control the mouse with hand gestures from a webcam (MediaPipe + uinput)."""

import argparse
import os
import subprocess
import time
import urllib.request
from pathlib import Path

import cv2
import mediapipe as mp
from mediapipe.tasks.python import BaseOptions, vision

from .gestures import Config, Controller, analyse
from .vmouse import NullMouse, VirtualMouse

DEFAULT_CAMERA = "/dev/v4l/by-id/usb-Insta360_Insta360_Link_2C_Pro-video-index0"
DEFAULT_MODEL = Path(__file__).resolve().parents[2] / "models" / "hand_landmarker.task"
MODEL_URL = ("https://storage.googleapis.com/mediapipe-models/hand_landmarker/"
             "hand_landmarker/float16/latest/hand_landmarker.task")
MODE_COLORS = {"move": (0, 200, 0), "scroll": (255, 160, 0), "clutch": (0, 200, 255), "off": (0, 0, 255)}


def open_camera(device: str, width: int, height: int, fps: int) -> cv2.VideoCapture:
    # OpenCV's V4L2 backend only opens by index, so resolve /dev/v4l/by-id links to /dev/videoN
    real = os.path.realpath(device)
    index = int(device) if device.isdigit() else int(real.removeprefix("/dev/video"))
    cap = cv2.VideoCapture(index, cv2.CAP_V4L2)
    if not cap.isOpened():
        raise SystemExit(f"Cannot open camera {device} (is OBS or another app using it?)")
    cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
    cap.set(cv2.CAP_PROP_FPS, fps)
    cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
    return cap


def ensure_model(path: Path) -> None:
    if path.exists():
        return
    print(f"Downloading hand model to {path}", flush=True)
    path.parent.mkdir(parents=True, exist_ok=True)
    urllib.request.urlretrieve(MODEL_URL, path)


def notify(enabled: bool) -> None:
    msg = "Gesture control ON" if enabled else "Gesture control OFF"
    print(msg, flush=True)
    subprocess.Popen(["notify-send", "-t", "1500", "gesture-mouse", msg],
                     stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)


def draw(frame, landmarks, mode: str, pose) -> None:
    h, w = frame.shape[:2]
    for lm in landmarks:
        cv2.circle(frame, (int(lm.x * w), int(lm.y * h)), 4, (255, 255, 255), -1)
    color = MODE_COLORS.get(mode, (200, 200, 200))
    cv2.putText(frame, mode, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 1.0, color, 2)
    if pose is not None:
        fingers = "".join("1" if v else "0" for v in pose.up.values())
        text = f"pinchI {pose.pinch_index:.2f}  pinchM {pose.pinch_middle:.2f}  up {fingers}"
        cv2.putText(frame, text, (10, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1)


def main() -> None:
    cfg = Config()
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--camera", default=DEFAULT_CAMERA, help="V4L2 device path or index")
    p.add_argument("--width", type=int, default=1280)
    p.add_argument("--height", type=int, default=720)
    p.add_argument("--fps", type=int, default=60)
    p.add_argument("--model", default=str(DEFAULT_MODEL))
    p.add_argument("--preview", action="store_true", help="show camera window with debug overlay")
    p.add_argument("--dry-run", action="store_true", help="detect gestures but do not create a virtual mouse")
    for name in ("sensitivity", "accel", "scroll_speed", "pinch_on", "pinch_off", "min_cutoff", "beta"):
        p.add_argument("--" + name.replace("_", "-"), type=float, default=getattr(cfg, name))
    args = p.parse_args()
    for name in ("sensitivity", "accel", "scroll_speed", "pinch_on", "pinch_off", "min_cutoff", "beta"):
        setattr(cfg, name, getattr(args, name))

    mouse = NullMouse() if args.dry_run else VirtualMouse()

    ensure_model(Path(args.model))
    landmarker = vision.HandLandmarker.create_from_options(vision.HandLandmarkerOptions(
        base_options=BaseOptions(model_asset_path=args.model),
        running_mode=vision.RunningMode.VIDEO,
        num_hands=1,
    ))
    cap = open_camera(args.camera, args.width, args.height, args.fps)
    ctl = Controller(mouse, cfg, on_toggle=notify)
    print("gesture-mouse running. Hold a fist 2 s to toggle. Ctrl+C to quit.", flush=True)

    t0 = time.monotonic()
    last_ts = -1
    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                raise SystemExit("Camera stopped delivering frames")
            frame = cv2.flip(frame, 1)  # mirror: hand right = cursor right
            t = time.monotonic()
            ts = max(int((t - t0) * 1000), last_ts + 1)
            last_ts = ts
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            result = landmarker.detect_for_video(mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb), ts)

            pose = None
            if result.hand_landmarks:
                lms = result.hand_landmarks[0]
                h, w = frame.shape[:2]
                pose = analyse(lms, w / h, cfg)
                mode = ctl.update(pose, t)
            else:
                lms = []
                ctl.lost()
                mode = "off" if not ctl.enabled else "none"

            if args.preview:
                draw(frame, lms, mode, pose)
                cv2.imshow("gesture-mouse", frame)
                if cv2.waitKey(1) & 0xFF in (27, ord("q")):
                    break
    except KeyboardInterrupt:
        pass
    finally:
        mouse.close()
        cap.release()
        landmarker.close()
        cv2.destroyAllWindows()
