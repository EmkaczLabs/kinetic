from __future__ import annotations

import numpy as np

from kinetic.asset_manager import DecodedAsset
from kinetic.compositor import EffectCompositor
from kinetic.reaction_rules import EffectCommand, EffectSpec
from kinetic.reactions import FaceAnchor


def command(*effects: EffectSpec, timestamp: float = 1.0, duration: float = 2.0, **kwargs) -> EffectCommand:
    return EffectCommand("start", "rule", timestamp, duration=duration, effects=effects, **kwargs)


def test_alpha_overlay_and_trigger_latency_are_reported_separately() -> None:
    compositor = EffectCompositor()
    base = np.zeros((40, 40, 3), dtype=np.uint8)
    red_rgba = np.zeros((12, 12, 4), dtype=np.uint8)
    red_rgba[:] = (255, 0, 0, 128)
    asset = DecodedAsset("sticker", (red_rgba,), (100,), False, 12, 12)
    effect = EffectSpec("overlay", asset_id="sticker", x=0.5, y=0.5)
    compositor.apply_command(command(effect), {"sticker": asset}, timestamp=1.0)
    result = compositor.compose(base, timestamp=1.02)
    assert result.frame[20, 20].tolist() == [0, 0, 128]
    assert 19 <= result.trigger_to_visible_ms[0] <= 21
    assert result.compositing_ms >= 0


def test_anchored_effect_smooths_landmark_motion() -> None:
    compositor = EffectCompositor()
    frame = np.zeros((100, 100, 3), dtype=np.uint8)
    pixels = np.zeros((10, 10, 4), dtype=np.uint8)
    pixels[:] = (0, 255, 0, 255)
    asset = DecodedAsset("glasses", (pixels,), (100,), False, 10, 10)
    compositor.apply_command(command(EffectSpec("overlay", "glasses", anchor="nose")), {"glasses": asset})
    compositor.compose(frame, (FaceAnchor("nose", 0.4, 0.4),), timestamp=1.0)
    compositor.compose(frame, (FaceAnchor("nose", 0.8, 0.8),), timestamp=1.1)
    assert compositor._anchors["nose"] == (0.5800000000000001, 0.5800000000000001)


def test_effect_expires_and_returns_unmodified_frame() -> None:
    compositor = EffectCompositor()
    frame = np.zeros((32, 32, 3), dtype=np.uint8)
    compositor.apply_command(command(EffectSpec("zoom", duration=0.2)), timestamp=1.0)
    active = compositor.compose(frame, timestamp=1.1)
    assert active.active_effect_ids
    clean = compositor.compose(frame, timestamp=1.21)
    assert not clean.active_effect_ids
    assert clean.frame is frame


def test_emergency_clears_effects_and_rejects_stale_queued_start() -> None:
    compositor = EffectCompositor()
    frame = np.zeros((24, 24, 3), dtype=np.uint8)
    compositor.apply_command(command(EffectSpec("zoom")), timestamp=1.0)
    compositor.apply_command(EffectCommand("cancel_all", "emergency", 1.1, generation=4), timestamp=1.1)
    compositor.apply_command(command(EffectSpec("zoom"), timestamp=1.05), timestamp=1.2)
    result = compositor.compose(frame, timestamp=1.2)
    assert not result.active_effect_ids
    assert result.frame is frame


def test_layer_replace_and_priority_limit_active_effects() -> None:
    compositor = EffectCompositor()
    base = np.zeros((16, 16, 3), dtype=np.uint8)
    compositor.apply_command(command(EffectSpec("zoom", layer="camera")), timestamp=1.0)
    compositor.apply_command(EffectCommand(
        "start", "higher", 1.1, priority=10, effects=(EffectSpec("blur", layer="camera"),), retrigger="replace"
    ), timestamp=1.1)
    assert len(compositor.active) == 1 and compositor.active[0].rule_id == "higher"
    compositor.compose(base, timestamp=1.2)
    assert compositor.active[0].priority == 10


def test_missing_overlay_asset_is_reported_as_skipped_layer() -> None:
    compositor = EffectCompositor()
    compositor.apply_command(EffectCommand(
        "start", "missing-asset", 1.0, duration=2.0,
        effects=(EffectSpec("overlay", asset_id="missing"),), asset_id="missing",
    ))

    result = compositor.compose(np.zeros((40, 60, 3), dtype=np.uint8), timestamp=1.1)

    assert not result.rendered_effect_ids
    assert result.skipped_effects[0][1] == "overlay_asset_not_decoded"
