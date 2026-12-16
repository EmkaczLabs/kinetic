from __future__ import annotations

import time
from pathlib import Path

import numpy as np
import pytest

from kinetic.asset_manager import AssetManager
from kinetic.reaction_rules import EffectSpec, ReactionRuleDefinition, ReactionRuleStore
from kinetic.reaction_runtime import ReactionRuntime
from kinetic.reactions import ReactionEvent


def test_virtual_camera_start_failure_is_retained_as_error(tmp_path: Path, monkeypatch) -> None:
    runtime = ReactionRuntime(
        assets=AssetManager(tmp_path / "assets"),
        rule_store=ReactionRuleStore(tmp_path / "config" / "rules.json"),
    )

    class BrokenOutput:
        def __init__(self, *_args, **_kwargs) -> None:
            pass

        def start(self) -> None:
            raise RuntimeError("device rejected YU12")

    monkeypatch.setattr("kinetic.reaction_runtime.VirtualCameraOutput", BrokenOutput)
    with pytest.raises(RuntimeError, match="device rejected YU12"):
        runtime.set_virtual_camera("/dev/video10")

    stats = runtime.stats()
    assert stats["virtual_camera"]["state"] == "ERROR"
    assert "device rejected YU12" in stats["error"]
    runtime.close()


def test_laughter_random_asset_composes_then_expires_to_clean_output(tmp_path: Path) -> None:
    frames: list[tuple[float, np.ndarray]] = []
    rule = ReactionRuleDefinition(
        id="laughter-e2e", name="Laughter", enabled=True, trigger="laughter",
        source="expression", cooldown=0, playback_duration=0.25, collection_id="demo-memes",
        effects=(EffectSpec(kind="overlay", duration=0.25, scale=0.45),),
    )
    assets = AssetManager(tmp_path / "assets")
    runtime = ReactionRuntime(
        lambda frame, timestamp: frames.append((timestamp, frame.copy())),
        assets=assets,
        rules=[rule],
        rule_store=ReactionRuleStore(tmp_path / "config" / "rules.json"),
    )
    runtime.start()
    deadline = time.monotonic() + 4
    while "demo-memes" not in assets.collections and time.monotonic() < deadline:
        time.sleep(0.02)
    assert assets.collections["demo-memes"].asset_ids

    clean = np.zeros((180, 320, 3), dtype=np.uint8)
    runtime.submit_frame(clean, time.monotonic())
    time.sleep(0.10)
    trigger_at = time.monotonic()
    runtime.publish(ReactionEvent("laughter", "expression", "start", trigger_at, 0.95))
    time.sleep(0.40)
    runtime.submit_frame(clean, time.monotonic())
    time.sleep(0.30)
    runtime.close()

    assert len(frames) >= 15
    assert any(np.any(frame != 0) for _at, frame in frames)
    assert np.array_equal(frames[-1][1], clean)
    latencies = runtime.stats()["trigger_to_visible_ms"]
    assert latencies and 0 <= latencies[0] < 500
    assert runtime.stats()["command_queue_depth"] == 0
    assert runtime.stats()["event_queue_depth"] >= 0
    assert runtime.stats()["pending_asset_loads"] >= 0


def test_manual_rule_test_runs_through_command_decode_and_render_stages(tmp_path: Path) -> None:
    rule = ReactionRuleDefinition(
        id="manual-text", name="Manual text", enabled=False, trigger="unused", cooldown=0,
        effects=(EffectSpec(kind="text", text="TEST", x=0.5, y=0.5, duration=1.0),),
    )
    outputs: list[np.ndarray] = []
    runtime = ReactionRuntime(
        lambda frame, _timestamp: outputs.append(frame.copy()),
        assets=AssetManager(tmp_path / "assets"), rules=[rule],
        rule_store=ReactionRuleStore(tmp_path / "config" / "rules.json"),
    )
    runtime.start()
    clean = np.zeros((120, 200, 3), dtype=np.uint8)
    runtime.submit_frame(clean, time.monotonic())
    runtime.test_rule(rule.id)
    deadline = time.monotonic() + 2
    while time.monotonic() < deadline and not any(np.any(frame != 0) for frame in outputs):
        time.sleep(0.01)

    stats = runtime.stats()
    diagnostics = stats["diagnostics"]
    engine_counts = diagnostics["engine"]["counts"]
    pipeline_counts = diagnostics["counts"]
    assert any(np.any(frame != 0) for frame in outputs)
    assert engine_counts["manual_test"] == 1
    assert pipeline_counts["command:queued"] == 1
    assert pipeline_counts["compositor:command_applied"] == 1
    assert diagnostics["rendered_layers"]
    runtime.close()


def test_emergency_stop_rejects_late_reaction_commands(tmp_path: Path) -> None:
    rule = ReactionRuleDefinition(
        id="test-effect", name="Test", enabled=False, trigger="wave", source="gesture",
        playback_duration=1.0, effects=(EffectSpec(kind="text", text="wave"),),
    )
    runtime = ReactionRuntime(
        assets=AssetManager(tmp_path / "assets"), rules=[rule],
        rule_store=ReactionRuleStore(tmp_path / "config" / "rules.json"),
    )
    runtime.start()
    runtime.set_enabled(False)
    runtime.test_rule("test-effect")
    runtime.publish(ReactionEvent("wave", "gesture", "start", time.monotonic()))
    time.sleep(0.1)
    assert runtime.compositor.active == []
    assert runtime.stats()["reactions_enabled"] is False
    runtime.close()
