"""Control the computer with hand gestures from a webcam (MediaPipe + uinput).

Modes switch by distance from the camera:
  desk   hand gestures drive the mouse
  couch  raised open hand = play/pause, swipe = seek
Presence runs in both: media pauses when you leave and resumes when you return.
"""

import argparse
import os
import time
import urllib.request
from pathlib import Path

import cv2
import mediapipe as mp
import numpy as np
from mediapipe.tasks.python import BaseOptions, vision

from .couch import Body, CouchConfig, CouchGestures, ModeConfig, ModeSwitch
from .gestures import Config, Controller, analyse
from .media import Desktop
from .presence import Presence, PresenceConfig
from .vmouse import NullMouse, VirtualMouse

DEFAULT_CAMERA = "/dev/v4l/by-id/usb-Insta360_Insta360_Link_2C_Pro-video-index0"
MODELS_DIR = Path(__file__).resolve().parents[2] / "models"
MODEL_URLS = {
    "hand_landmarker.task": "https://storage.googleapis.com/mediapipe-models/hand_landmarker/"
                            "hand_landmarker/float16/latest/hand_landmarker.task",
    "pose_landmarker_lite.task": "https://storage.googleapis.com/mediapipe-models/pose_landmarker/"
                                 "pose_landmarker_lite/float16/latest/pose_landmarker_lite.task",
}
DESK_POSE_EVERY = 5   # at the desk the body model only feeds presence and distance, so run it less often
MODE_COLORS = {"move": (0, 200, 0), "scroll": (255, 160, 0), "clutch": (0, 200, 255), "off": (0, 0, 255),
               "couch": (255, 0, 200)}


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


def model_path(name: str) -> str:
    path = MODELS_DIR / name
    if not path.exists():
        print(f"Downloading {name} to {path}", flush=True)
        path.parent.mkdir(parents=True, exist_ok=True)
        urllib.request.urlretrieve(MODEL_URLS[name], path)
    return str(path)


def hand_crop(frame, body: Body, wrist: int, elbow: int):
    """Square crop around a raised hand, so a small far-away hand fills the hand model's input."""
    h, w = frame.shape[:2]
    wr, el = body.pts[wrist] * h, body.pts[elbow] * h   # height units -> pixels
    centre = wr + 0.4 * (wr - el)
    half = max(48.0, 0.6 * float(np.linalg.norm(wr - el)))
    x0, y0 = int(max(centre[0] - half, 0)), int(max(centre[1] - half, 0))
    x1, y1 = int(min(centre[0] + half, w)), int(min(centre[1] + half, h))
    if x1 - x0 < 16 or y1 - y0 < 16:
        return None, None
    return frame[y0:y1, x0:x1], (x0, y0, x1, y1)


def draw(frame, hand_lms, label: str, pose, body, box, presence: str, raw_body, person: bool) -> None:
    h, w = frame.shape[:2]
    for lm in hand_lms:
        cv2.circle(frame, (int(lm.x * w), int(lm.y * h)), 4, (255, 255, 255), -1)
    if body is not None:
        for i in (11, 12, 13, 14, 15, 16):
            x, y = body.pts[i] * h
            cv2.circle(frame, (int(x), int(y)), 6, (255, 0, 200), -1)
    if box is not None:
        cv2.rectangle(frame, box[:2], box[2:], (255, 0, 200), 2)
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


def main() -> None:
    cfg, pcfg, mcfg = Config(), PresenceConfig(), ModeConfig()
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--camera", default=DEFAULT_CAMERA, help="V4L2 device path or index")
    p.add_argument("--width", type=int, default=1280)
    p.add_argument("--height", type=int, default=720)
    p.add_argument("--fps", type=int, default=60)
    p.add_argument("--mode", choices=("auto", "desk", "couch"), default="auto")
    p.add_argument("--no-presence", action="store_true", help="do not pause media / lock when you leave")
    p.add_argument("--preview", action="store_true", help="show camera window with debug overlay")
    p.add_argument("--dry-run", action="store_true", help="detect gestures but send no mouse events or actions")
    tunables = [(cfg, "sensitivity"), (cfg, "accel"), (cfg, "scroll_speed"), (cfg, "pinch_on"),
                (cfg, "pinch_off"), (cfg, "min_cutoff"), (cfg, "beta"), (pcfg, "pause_after"),
                (pcfg, "lock_after"), (mcfg, "couch_below"), (mcfg, "desk_above"), (mcfg, "min_body"),
                (mcfg, "min_face")]
    for obj, name in tunables:
        p.add_argument("--" + name.replace("_", "-"), type=float, default=getattr(obj, name))
    args = p.parse_args()
    for obj, name in tunables:
        setattr(obj, name, getattr(args, name))

    mouse = NullMouse() if args.dry_run else VirtualMouse()
    desktop = Desktop(dry_run=args.dry_run)
    hand_model = BaseOptions(model_asset_path=model_path("hand_landmarker.task"))
    desk_hands = vision.HandLandmarker.create_from_options(vision.HandLandmarkerOptions(
        base_options=hand_model, running_mode=vision.RunningMode.VIDEO, num_hands=1))
    couch_hands = vision.HandLandmarker.create_from_options(vision.HandLandmarkerOptions(
        base_options=hand_model, running_mode=vision.RunningMode.IMAGE, num_hands=1))
    poses = vision.PoseLandmarker.create_from_options(vision.PoseLandmarkerOptions(
        base_options=BaseOptions(model_asset_path=model_path("pose_landmarker_lite.task")),
        running_mode=vision.RunningMode.VIDEO, min_pose_detection_confidence=0.7))
    cap = open_camera(args.camera, args.width, args.height, args.fps)

    ctl = Controller(mouse, cfg, on_toggle=lambda on: desktop.notify(f"Gesture mouse {'ON' if on else 'OFF'}"))
    couch = CouchGestures(CouchConfig())
    modes = ModeSwitch("couch" if args.mode == "couch" else "desk", mcfg)
    presence = None if args.no_presence else Presence(desktop, pcfg)
    print(f"gesture-mouse running in {modes.mode} mode. Ctrl+C to quit.", flush=True)

    t0 = time.monotonic()
    raw_body = None
    last_ts = -1
    last_hand = -1e9
    frame_no = 0
    scale = None
    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                raise SystemExit("Camera stopped delivering frames")
            frame = cv2.flip(frame, 1)  # mirror: hand right = cursor right
            h, w = frame.shape[:2]
            t = time.monotonic()
            ts = max(int((t - t0) * 1000), last_ts + 1)
            last_ts = ts
            frame_no += 1
            image = mp.Image(image_format=mp.ImageFormat.SRGB, data=cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))

            body = None
            run_pose = modes.mode == "couch" or frame_no % DESK_POSE_EVERY == 0
            if run_pose:
                res = poses.detect_for_video(image, ts)
                raw_body = None
                if res.pose_landmarks:
                    body = raw_body = Body.from_landmarks(res.pose_landmarks[0], w / h)
                    if not body.is_person(mcfg):
                        body = None
                scale = body.scale if body is not None else None

            hand_lms, pose, box = [], None, None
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
                if raised is not None and scale:
                    crop, box = hand_crop(frame, body, *raised)
                    hand_open = False
                    if crop is not None:
                        rgb = np.ascontiguousarray(cv2.cvtColor(crop, cv2.COLOR_BGR2RGB))
                        r = couch_hands.detect(mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb))
                        if r.hand_landmarks:
                            pose = analyse(r.hand_landmarks[0], crop.shape[1] / crop.shape[0], cfg)
                            hand_open = all(pose.up.values())
                    action = couch.update(body.pts[raised[0]], scale, hand_open, t)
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
                draw(frame, hand_lms, label, pose, body, box,
                     presence.state if presence else "off", raw_body, scale is not None)
                cv2.imshow("gesture-mouse", frame)
                if cv2.waitKey(1) & 0xFF in (27, ord("q")):
                    break
    except KeyboardInterrupt:
        pass
    finally:
        mouse.close()
        cap.release()
        for model in (desk_hands, couch_hands, poses):
            model.close()
        cv2.destroyAllWindows()
