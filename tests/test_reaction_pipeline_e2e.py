from __future__ import annotations

import os
import time
from argparse import Namespace
from pathlib import Path

import numpy as np
from PIL import Image
from PySide6.QtCore import QMetaObject
from PySide6.QtQml import QQmlApplicationEngine
from PySide6.QtWidgets import QApplication

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from kinetic.asset_manager import AssetManager
from kinetic.gui import FrameProvider, GuiBackend
from kinetic.reaction_rules import EffectSpec, ReactionRuleDefinition, ReactionRuleStore
from kinetic.reactions import ReactionEvent


def test_gui_gesture_bus_updates_activate_rules_decode_assets_and_change_preview_pixels(
    tmp_path: Path, monkeypatch,
) -> None:
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "config"))
    monkeypatch.setenv("XDG_DATA_HOME", str(tmp_path / "data"))

    source = tmp_path / "peace-reaction.png"
    Image.new("RGBA", (96, 96), (25, 190, 245, 255)).save(source)
    asset_manager = AssetManager()
    metadata = asset_manager.import_paths_async([source]).result(timeout=3)[0]
    collection = asset_manager.create_collection("integration-reactions", [metadata.id])
    asset_manager.close()

    overlay = EffectSpec("overlay", duration=5.0, scale=0.7)
    rules = [
        ReactionRuleDefinition(
            "peace-e2e", "Peace sign", False, "peace_sign", source="gesture",
            threshold=0.7, minimum_duration=0.05, cooldown=0, playback_duration=5.0,
            collection_id=collection.id, effects=(overlay,),
        ),
        ReactionRuleDefinition(
            "mouth-e2e", "Open mouth", True, "mouth_open", source="expression",
            threshold=0.7, cooldown=0, playback_duration=5.0,
            collection_id=collection.id, effects=(overlay,),
        ),
        ReactionRuleDefinition(
            "manual-e2e", "Manual test", True, "laughter", source="expression",
            threshold=0.7, cooldown=0, playback_duration=5.0,
            collection_id=collection.id, effects=(overlay,),
        ),
    ]
    ReactionRuleStore().save(rules)

    app = QApplication.instance() or QApplication([])
    provider = FrameProvider()
    engine = QQmlApplicationEngine()
    engine.addImageProvider("kinetic", provider)
    backend = GuiBackend(
        provider,
        Namespace(profile="Combined", camera="auto", width=640, height=360, fps=30),
        autostart=False,
    )
    backend.setParent(engine)
    engine.rootContext().setContextProperty("backend", backend)
    engine.load(str(Path(__file__).parents[1] / "src" / "kinetic" / "ui" / "Main.qml"))
    assert engine.rootObjects()
    root = engine.rootObjects()[0]
    root.setProperty("page", 6)
    backend.setProcessedPreview(True)

    runtime = backend._reaction_runtime
    assert runtime.enabled
    assert runtime.engine.rules is runtime.rules
    assert runtime.stats()["rules_in_sync"] is True

    base = np.zeros((360, 640, 3), dtype=np.uint8)
    backend._reaction_input_mailbox.publish((base, time.monotonic(), ()))

    def wait_for(predicate, timeout: float = 3.0) -> bool:
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            app.processEvents()
            if predicate():
                return True
            time.sleep(0.005)
        return bool(predicate())

    def emit(event: ReactionEvent) -> None:
        # Exercise the same Qt signal used by TrackingWorker gesture/expression
        # detections instead of calling ReactionRuntime.publish directly.
        backend._worker.reaction_event_ready.emit(event)
        app.processEvents()

    def event_count(key: str) -> int:
        value = runtime.engine.diagnostics["counts"].get(key, 0)
        return int(value) if isinstance(value, (int, float)) else 0

    try:
        # Reproduce a rule being enabled after the gesture START was already
        # observed and rejected. Sustained UPDATEs must recover and activate it.
        emit(ReactionEvent("peace_sign", "gesture", "start", time.monotonic(), 1.0))
        assert wait_for(lambda: event_count("event_rejected:rule_disabled") >= 1)
        backend.setReactionRuleEnabled("peace-e2e", True)
        assert runtime.engine.rules["peace-e2e"].enabled
        emit(ReactionEvent("peace_sign", "gesture", "update", time.monotonic(), 1.0))
        time.sleep(0.06)
        emit(ReactionEvent("peace_sign", "gesture", "update", time.monotonic(), 1.0))

        def peace_rendered() -> bool:
            diagnostics = runtime.stats()["diagnostics"]
            return any(item.get("rule_id") == "peace-e2e" for item in diagnostics["rendered_layers"])

        assert wait_for(peace_rendered)
        assert wait_for(lambda: backend._processed_published_frames > 0)
        preview_version, preview_value = backend._processed_preview_mailbox.snapshot()
        assert preview_version > 0 and isinstance(preview_value, tuple)
        preview = preview_value[0]
        assert preview.pixelColor(preview.width() // 2, preview.height() // 2).getRgb()[:3] != (0, 0, 0)
        peace_records = runtime.engine.diagnostics["recent"]
        assert any(
            item.get("stage") == "trigger_resumed"
            and item.get("rule_id") == "peace-e2e"
            for item in peace_records
        )
        assert any(
            item.get("stage") == "command_emitted"
            and item.get("rule_id") == "peace-e2e"
            and item.get("reason") == "automatic"
            for item in peace_records
        )
        assert backend.reactionRuleStatus("peace-e2e").startswith("Effect active · asset decoded")
        assert runtime.stats()["diagnostics"]["active_effects"][0]["asset_decoded"] is True

        # Emergency stop is visible, drops active output, and a user re-arm
        # permits a sustained UPDATE to start a fresh reaction immediately.
        backend.emergencyStopReactions()
        assert not runtime.enabled
        assert not runtime.compositor.active
        emit(ReactionEvent("peace_sign", "gesture", "update", time.monotonic(), 1.0))
        assert wait_for(lambda: runtime.stats()["diagnostics"]["counts"].get("event:rejected", 0) >= 1)
        assert backend.reactionRuleStatus("peace-e2e").startswith("DISARMED: emergency stop")
        backend.setReactionsEnabled(True)
        assert runtime.enabled
        emit(ReactionEvent("peace_sign", "gesture", "update", time.monotonic(), 1.0))
        assert wait_for(lambda: any(
            item.get("stage") == "command_emitted"
            and item.get("rule_id") == "peace-e2e"
            and item.get("reason") == "automatic"
            for item in runtime.engine.diagnostics["recent"]
        ))

        # Expression events use the production bus and exercise jawOpen aliasing.
        emit(ReactionEvent("jawOpen", "expression", "start", time.monotonic(), 0.95))
        assert wait_for(lambda: any(
            item.get("stage") == "command_emitted"
            and item.get("rule_id") == "mouth-e2e"
            and item.get("reason") == "automatic"
            for item in runtime.engine.diagnostics["recent"]
        ))

        # Exercise the QML Test button and confirm its signal reaches the same
        # runtime and compositor pipeline.
        def visual_items(item):
            yield item
            for child in item.childItems():
                yield from visual_items(child)

        test_button = next(
            (item for item in visual_items(root.contentItem()) if item.objectName() == "reactionTest_manual-e2e"),
            None,
        )
        assert test_button is not None
        assert QMetaObject.invokeMethod(test_button, "click")
        assert wait_for(lambda: any(
            item.get("stage") == "command_emitted"
            and item.get("rule_id") == "manual-e2e"
            and item.get("reason") == "manual"
            for item in runtime.engine.diagnostics["recent"]
        ))
        pipeline_counts = runtime.stats()["diagnostics"]["counts"]
        assert pipeline_counts.get("asset:decoded", 0) >= 1
        assert pipeline_counts.get("render:layers_rendered", 0) >= 1
    finally:
        backend.closeWorker()
        engine.deleteLater()
        app.processEvents()
