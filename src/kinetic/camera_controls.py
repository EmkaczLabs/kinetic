"""Read and safely apply capabilities advertised by V4L2 cameras."""

from __future__ import annotations

import re
import shutil
import subprocess
from dataclasses import dataclass

from .camera import list_cameras, pick_camera


@dataclass(frozen=True)
class CameraMode:
    pixel_format: str
    width: int
    height: int
    rates: tuple[float, ...]


@dataclass(frozen=True)
class CameraControl:
    name: str
    control_type: str
    minimum: int | None
    maximum: int | None
    step: int | None
    default: int | None
    value: int | None
    menu: dict[int, str]
    inactive: bool

    @property
    def supported(self) -> bool:
        return not self.inactive


class CameraControlError(RuntimeError):
    """A camera control is unsupported or could not be applied."""


def camera_path(device: str) -> str:
    if device == "auto":
        cameras = [camera for camera in list_cameras() if camera.capture and not camera.virtual]
        if not cameras:
            raise CameraControlError("No physical V4L2 camera is available.")
        return cameras[0].path
    return f"/dev/video{pick_camera(device)}"


def query_modes(device: str) -> list[CameraMode]:
    tool = shutil.which("v4l2-ctl")
    if tool is None:
        raise CameraControlError("Camera mode discovery requires v4l2-ctl from v4l-utils.")
    path = camera_path(device)
    result = subprocess.run(
        [tool, "-d", path, "--list-formats-ext"], capture_output=True, text=True, timeout=5, check=False
    )
    if result.returncode:
        raise CameraControlError(result.stderr.strip() or f"Could not query camera modes for {path}.")
    modes: list[CameraMode] = []
    pixel_format = ""
    width = height = 0
    rates: list[float] = []
    size_re = re.compile(r"Size:\s+Discrete\s+(\d+)x(\d+)")
    rate_re = re.compile(r"Interval:\s+Discrete\s+[\d.]+s\s+\(([\d.]+)\s+fps\)")
    for line in result.stdout.splitlines():
        fmt = re.search(r"'([A-Z0-9]{4})'", line)
        if fmt and not line.startswith("\t\t"):
            if width and rates:
                modes.append(CameraMode(pixel_format, width, height, tuple(sorted(set(rates), reverse=True))))
            width = height = 0
            rates = []
            pixel_format = fmt.group(1).lower()
        size = size_re.search(line)
        if size:
            if width and rates:
                modes.append(CameraMode(pixel_format, width, height, tuple(sorted(set(rates), reverse=True))))
            width, height = int(size.group(1)), int(size.group(2))
            rates = []
        rate = rate_re.search(line)
        if rate:
            rates.append(float(rate.group(1)))
    if width and rates:
        modes.append(CameraMode(pixel_format, width, height, tuple(sorted(set(rates), reverse=True))))
    return modes


def parse_controls(output: str) -> dict[str, CameraControl]:
    controls: dict[str, CameraControl] = {}
    current: CameraControl | None = None
    menu_re = re.compile(r"^\s+(\d+):\s+(.+?)\s*$")
    head_re = re.compile(r"^\s{2,}([a-zA-Z0-9_]+)\s+\S+\s+\(([^)]+)\)\s*:\s*(.*)$")
    for line in output.splitlines():
        menu_item = menu_re.match(line)
        if menu_item and current is not None:
            current.menu[int(menu_item.group(1))] = menu_item.group(2)
            continue
        match = head_re.match(line)
        if not match:
            continue
        name, control_type, values = match.groups()
        parsed = dict(re.findall(r"(min|max|step|default|value)=(-?\d+)", values))
        current = CameraControl(
            name=name,
            control_type=control_type,
            minimum=int(parsed["min"]) if "min" in parsed else None,
            maximum=int(parsed["max"]) if "max" in parsed else None,
            step=int(parsed["step"]) if "step" in parsed else None,
            default=int(parsed["default"]) if "default" in parsed else None,
            value=int(parsed["value"]) if "value" in parsed else None,
            menu={},
            inactive="inactive" in values or "disabled" in values,
        )
        controls[name] = current
    return controls


def query_controls(device: str) -> dict[str, CameraControl]:
    tool = shutil.which("v4l2-ctl")
    if tool is None:
        raise CameraControlError("Camera control discovery requires v4l2-ctl from v4l-utils.")
    path = camera_path(device)
    result = subprocess.run(
        [tool, "-d", path, "--list-ctrls-menus"], capture_output=True, text=True, timeout=5, check=False
    )
    if result.returncode:
        raise CameraControlError(result.stderr.strip() or f"Could not query controls for {path}.")
    return parse_controls(result.stdout)


def set_control(device: str, name: str, value: int) -> None:
    controls = query_controls(device)
    control = controls.get(name)
    if control is None or not control.supported:
        raise CameraControlError(f"Camera does not support active control '{name}'.")
    if control.minimum is not None and value < control.minimum:
        raise CameraControlError(f"{name} must be at least {control.minimum}.")
    if control.maximum is not None and value > control.maximum:
        raise CameraControlError(f"{name} must be at most {control.maximum}.")
    if control.step and control.minimum is not None and (value - control.minimum) % control.step:
        raise CameraControlError(f"{name} must use steps of {control.step} from {control.minimum}.")
    if control.control_type == "menu" and value not in control.menu:
        raise CameraControlError(f"{name} does not advertise menu value {value}.")
    tool = shutil.which("v4l2-ctl")
    assert tool is not None
    result = subprocess.run(
        [tool, "-d", camera_path(device), f"--set-ctrl={name}={value}"],
        capture_output=True,
        text=True,
        timeout=5,
        check=False,
    )
    if result.returncode:
        raise CameraControlError(result.stderr.strip() or f"Could not apply camera control {name}={value}.")


def apply_stable_rate_preset(device: str, exposure_time: int = 250) -> None:
    """Request a 25 ms manual exposure with dynamic exposure FPS disabled."""
    controls = query_controls(device)
    unavailable = [
        name for name in ("auto_exposure", "exposure_dynamic_framerate")
        if name not in controls or not controls[name].supported
    ]
    if "exposure_time_absolute" not in controls:
        unavailable.append("exposure_time_absolute")
    if unavailable:
        raise CameraControlError("Stable-rate preset unavailable; unsupported controls: " + ", ".join(unavailable))
    exposure = controls["exposure_time_absolute"]
    if exposure.minimum is None or exposure.maximum is None or not exposure.minimum <= exposure_time <= exposure.maximum:
        raise CameraControlError("Stable-rate preset exposure is outside the camera's advertised range.")
    if 1 not in controls["auto_exposure"].menu:
        raise CameraControlError("Camera does not advertise manual exposure mode.")
    set_control(device, "auto_exposure", 1)
    set_control(device, "exposure_time_absolute", exposure_time)
    set_control(device, "exposure_dynamic_framerate", 0)
