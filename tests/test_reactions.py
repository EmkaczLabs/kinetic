import numpy as np

from kinetic.camera import CapturedFrame
from kinetic.reactions import (
    ActiveOverlay,
    FaceAnchor,
    OverlayAsset,
    ReactionEvent,
    ReactionInput,
    ReactionRule,
)


def test_reaction_contract_describes_assets_gestures_anchors_zoom_and_sound(tmp_path):
    asset = OverlayAsset(tmp_path / "heart.gif", "gif", face_anchor="nose")
    rule = ReactionRule("heart", asset, zoom=1.2, sound=tmp_path / "pop.ogg")
    frame = CapturedFrame(np.zeros((2, 2, 3), dtype=np.uint8), 1.0, 1)
    item = ReactionInput(frame, ("heart",), (FaceAnchor("nose", 0.5, 0.4),))
    active = ActiveOverlay(rule.asset, item.face_anchors[0], rule.zoom)

    assert item.frame is frame
    assert item.gestures == (rule.gesture,)
    assert active.anchor == item.face_anchors[0]
    assert rule.sound == tmp_path / "pop.ogg"


def test_typed_reaction_event_validates_confidence_and_source() -> None:
    event = ReactionEvent("laughter", "expression", "start", 1.5, 0.9)
    assert event.source == "expression"
    assert event.confidence == 0.9
