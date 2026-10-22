"""Find and open V4L2 webcams."""

import os
from dataclasses import dataclass
from pathlib import Path

import cv2

SYSFS = Path("/sys/class/video4linux")


@dataclass
class Camera:
    path: str        # /dev/videoN
    name: str
    virtual: bool    # v4l2loopback devices (OBS Virtual Camera, DroidCam, ...)
    capture: bool    # index 0 of a device is the picture; higher indexes are metadata


def list_cameras() -> list[Camera]:
    cams = []
    for node in sorted(SYSFS.glob("video*"), key=lambda p: int(p.name.removeprefix("video"))):
        name = (node / "name").read_text().strip()
        index = (node / "index").read_text().strip() if (node / "index").exists() else "0"
        virtual = "/virtual/" in os.path.realpath(node / "device") or "/virtual/" in os.path.realpath(node)
        cams.append(Camera(f"/dev/{node.name}", name, virtual, index == "0"))
    return cams


def pick_camera(device: str) -> int:
    """Resolve 'auto', an index, /dev/videoN or a /dev/v4l/by-* link to a V4L2 index."""
    if device == "auto":
        real = [c for c in list_cameras() if c.capture and not c.virtual]
        if not real:
            raise SystemExit("No webcam found. See --list-cameras, or pass --camera.")
        print(f"Using camera {real[0].path} ({real[0].name})", flush=True)
        device = real[0].path
    if device.isdigit():
        return int(device)
    # OpenCV's V4L2 backend only opens by index, so resolve links to /dev/videoN
    return int(os.path.realpath(device).removeprefix("/dev/video"))


def open_camera(device: str, width: int, height: int, fps: int) -> cv2.VideoCapture:
    cap = cv2.VideoCapture(pick_camera(device), cv2.CAP_V4L2)
    if not cap.isOpened():
        raise SystemExit(f"Cannot open camera {device} (is OBS or another app using it?)")
    cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
    cap.set(cv2.CAP_PROP_FPS, fps)
    cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
    return cap


def print_cameras() -> None:
    for c in list_cameras():
        if not c.capture:
            continue
        kind = "virtual" if c.virtual else "webcam"
        print(f"{c.path:14} {kind:8} {c.name}")
    links = sorted(Path("/dev/v4l/by-id").glob("*-video-index0")) if Path("/dev/v4l/by-id").exists() else []
    if links:
        print("\nStable names (survive replugging):")
        for link in links:
            print(f"  {link}")
