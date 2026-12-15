from __future__ import annotations

from kinetic.auxiliary import FaceSignals
from kinetic.expression_engine import ExpressionEngine, ExpressionThreshold, LaughterMode


def face(laughter: float) -> FaceSignals:
    return FaceSignals(
        eye_openness=0.8,
        mouth_openness=0.8,
        smile_blendshape=0.9,
        left_wink=False,
        right_wink=False,
        eyebrow_raise=0.2,
        head_pitch=0.0,
        head_yaw=0.0,
        head_nod=False,
        head_shake=False,
        experimental_laughter_score=laughter,
    )


def test_camera_only_ignores_audio_and_emits_temporal_camera_event() -> None:
    engine = ExpressionEngine({"laughter": ExpressionThreshold(0.7, 0.4, 0.1, 0.5)})
    engine.set_laughter_mode(LaughterMode.CAMERA_ONLY)
    assert engine.update_camera(face(0.9), 1.0) == []
    events = engine.update_camera(face(0.9), 1.12)
    laughter = next(event for event in events if event.name == "laughter")
    assert laughter.active and laughter.activation_latency_ms >= 100
    assert engine.update_audio(1.0, 1.2) == []


def test_audio_only_does_not_use_camera_laughter() -> None:
    engine = ExpressionEngine({"laughter": ExpressionThreshold(0.7, 0.4, 0.0, 0.5)})
    engine.set_laughter_mode(LaughterMode.AUDIO_ONLY)
    assert engine.update_camera(face(1.0), 1.0) == []
    events = engine.update_audio(0.85, 1.1)
    assert len(events) == 1 and events[0].source == "audio"


def test_combined_mode_does_not_wait_for_audio_result() -> None:
    engine = ExpressionEngine({"laughter": ExpressionThreshold(0.7, 0.4, 0.0, 0.5)})
    engine.set_laughter_mode(LaughterMode.CAMERA_AND_AUDIO)
    events = engine.update_camera(face(0.9), 1.0)
    assert events and events[0].name == "laughter"
    engine.update_audio(0.9, 1.5)
    assert engine.scores["laughter_audio"] == 0.9


def test_expression_thresholds_reject_invalid_hysteresis() -> None:
    try:
        ExpressionThreshold(0.4, 0.4)
    except ValueError:
        pass
    else:
        raise AssertionError("equal activation/release scores must be rejected")
