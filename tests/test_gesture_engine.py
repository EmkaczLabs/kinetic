import numpy as np

from kinetic.gesture_engine import (
    GestureEngine,
    GestureRecognizer,
    GestureRule,
    gesture_confidences,
)
from kinetic.gestures import Config, Pose


def make_pose(x, y, up, pinch_index=1.0, pinch_middle=1.0):
    points = np.zeros((21, 2))
    points[[0, 5, 9, 13, 17]] = (x, y)
    return Pose(points, up, pinch_index, pinch_middle)


OPEN = {"index": True, "middle": True, "ring": True, "pinky": True}
FIST = dict.fromkeys(OPEN, False)


def test_gesture_engine_emits_start_update_end_and_trigger_with_hold():
    engine = GestureEngine((GestureRule("pinch", min_hold=0.1, release_below=0.4),))
    assert engine.update("left", {"pinch": 0.9}, 1.0) == []
    events = engine.update("left", {"pinch": 0.9}, 1.11)
    assert [event.kind for event in events] == ["start", "trigger"]
    assert engine.update("left", {"pinch": 0.6}, 1.2)[0].kind == "update"
    assert engine.update("left", {"pinch": 0.2}, 1.3)[0].kind == "end"


def test_gesture_engine_conflict_resolution_and_two_hands_are_independent():
    engine = GestureEngine((
        GestureRule("open", priority=1),
        GestureRule("pinch", priority=2),
    ))
    assert [event.gesture for event in engine.update("left", {"open": 0.9}, 0.0)] == ["open"] * 2
    events = engine.update("left", {"open": 0.9, "pinch": 0.9}, 0.1)
    assert [(event.gesture, event.kind) for event in events] == [
        ("open", "end"), ("pinch", "start"), ("pinch", "trigger")
    ]
    other = engine.update("right", {"open": 0.9}, 0.1)
    assert {event.hand_id for event in other} == {"right"}
    assert engine.lose_hand("left", 0.2)[0].gesture == "pinch"


def test_gesture_rule_rejects_invalid_hysteresis_thresholds():
    try:
        GestureRule("bad", activate_at=0.4, release_below=0.5)
    except ValueError as exc:
        assert "thresholds" in str(exc)
    else:
        raise AssertionError("invalid rule should fail")


def test_cooldown_suppresses_repeat_trigger_but_keeps_lifecycle_events():
    engine = GestureEngine((GestureRule("pinch", cooldown=1.0),))
    first = engine.update("left", {"pinch": 1.0}, 0.0)
    assert [event.kind for event in first] == ["start", "trigger"]
    engine.lose_hand("left", 0.1)
    second = engine.update("left", {"pinch": 1.0}, 0.2)
    assert [event.kind for event in second] == ["start"]
    engine.lose_hand("left", 0.3)
    third = engine.update("left", {"pinch": 1.0}, 1.1)
    assert [event.kind for event in third] == ["start", "trigger"]


def test_pose_classifier_recognizes_fist_open_palm_peace_and_pinches():
    config = Config()
    assert gesture_confidences(make_pose(0.5, 0.5, OPEN), config)["open_palm"] == 1.0
    assert gesture_confidences(make_pose(0.5, 0.5, FIST), config)["fist"] == 1.0
    peace = {"index": True, "middle": True, "ring": False, "pinky": False}
    assert gesture_confidences(make_pose(0.5, 0.5, peace), config)["peace_sign"] == 1.0
    assert gesture_confidences(make_pose(0.5, 0.5, OPEN, pinch_index=config.pinch_on), config)["pinch_index"] == 1.0


def test_pose_classifier_recognizes_pointing_and_middle_finger():
    pointing = {"index": True, "middle": False, "ring": False, "pinky": False}
    middle = {"index": False, "middle": True, "ring": False, "pinky": False}
    assert gesture_confidences(make_pose(0.5, 0.5, pointing))["pointing"] == 1.0
    assert gesture_confidences(make_pose(0.5, 0.5, middle))["middle_finger"] == 1.0


def test_pose_classifier_recognizes_thumb_direction():
    points = np.zeros((21, 2))
    points[[0, 5, 9, 13, 17]] = (0.5, 0.5)
    points[2] = (0.52, 0.5)
    points[4] = (0.5, 0.25)
    up = gesture_confidences(Pose(points, FIST, 1.0, 1.0))
    points[4] = (0.5, 0.75)
    down = gesture_confidences(Pose(points, FIST, 1.0, 1.0))
    assert up["thumbs_up"] == 1.0
    assert down["thumbs_down"] == 1.0


def test_swipe_is_a_directional_trigger_and_loss_ends_active_gestures():
    recognizer = GestureRecognizer()
    events = []
    for i, x in enumerate((0.3, 0.38, 0.48, 0.6)):
        events.extend(recognizer.update("left", make_pose(x, 0.5, OPEN), i * 0.1))
    assert any(event.gesture == "swipe_right" and event.kind == "trigger" for event in events)
    ends = recognizer.lose_hand("left", 0.5)
    assert any(event.kind == "end" for event in ends)
