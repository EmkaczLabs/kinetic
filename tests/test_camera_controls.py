from __future__ import annotations

import pytest

from kinetic.camera_controls import CameraControlError, apply_stable_rate_preset, parse_controls

CONTROLS = """\
  auto_exposure 0x009a0901 (menu)   : min=0 max=3 default=3 value=3 (Aperture Priority Mode)
                        1: Manual Mode
                        3: Aperture Priority Mode
  exposure_time_absolute 0x009a0902 (int) : min=3 max=2047 step=1 default=250 value=400 flags=inactive
  exposure_dynamic_framerate 0x009a0903 (bool) : default=0 value=1
  white_balance_temperature 0x0098091a (int) : min=2000 max=6500 step=1 default=4000 value=4500 flags=inactive
"""


def test_parse_controls_includes_menu_and_inactive_state() -> None:
    controls = parse_controls(CONTROLS)
    assert controls["auto_exposure"].menu == {1: "Manual Mode", 3: "Aperture Priority Mode"}
    assert controls["exposure_time_absolute"].minimum == 3
    assert controls["exposure_time_absolute"].inactive
    assert controls["white_balance_temperature"].inactive


def test_stable_rate_preset_validates_then_applies_in_dependency_order(monkeypatch: pytest.MonkeyPatch) -> None:
    from kinetic import camera_controls

    monkeypatch.setattr(camera_controls, "query_controls", lambda _device: parse_controls(CONTROLS))
    applied: list[tuple[str, int]] = []
    monkeypatch.setattr(camera_controls, "set_control", lambda _device, name, value: applied.append((name, value)))
    apply_stable_rate_preset("camera")
    assert applied == [
        ("auto_exposure", 1),
        ("exposure_time_absolute", 250),
        ("exposure_dynamic_framerate", 0),
    ]


def test_stable_rate_preset_refuses_unsupported_controls(monkeypatch: pytest.MonkeyPatch) -> None:
    from kinetic import camera_controls

    monkeypatch.setattr(camera_controls, "query_controls", lambda _device: {})
    with pytest.raises(CameraControlError, match="unsupported controls"):
        apply_stable_rate_preset("camera")


def test_camera_control_query_on_c920_discovers_both_formats() -> None:
    from kinetic.camera_controls import query_modes

    try:
        modes = query_modes("auto")
    except CameraControlError as exc:
        pytest.skip(str(exc))
    formats = {mode.pixel_format for mode in modes}
    assert {"mjpg", "yuyv"}.issubset(formats)
