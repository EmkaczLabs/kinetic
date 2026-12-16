from __future__ import annotations

import os
import time
from argparse import Namespace
from pathlib import Path
from types import SimpleNamespace

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from PySide6.QtCore import QMetaObject, QObject
from PySide6.QtQml import QQmlApplicationEngine
from PySide6.QtWidgets import QApplication

from kinetic.gui import FrameProvider, GuiBackend, LatestMailbox, _face_anchor_points
from kinetic.reactions import ReactionEvent


def test_face_anchor_mapper_uses_full_landmark_sequence() -> None:
    landmarks = [SimpleNamespace(x=index / 478, y=index / 1000) for index in range(478)]

    anchors = _face_anchor_points(landmarks)

    assert [anchor.name for anchor in anchors] == ["eyes", "forehead", "nose"]
    assert anchors[0].x == (landmarks[33].x + landmarks[263].x) / 2
    assert anchors[1].y == landmarks[10].y


def test_latest_mailbox_replaces_stale_pending_frames() -> None:
    mailbox = LatestMailbox()
    mailbox.publish("frame-1")
    mailbox.publish("frame-2")

    version, latest = mailbox.snapshot()

    assert version == 2
    assert latest == "frame-2"


def test_qt_quick_application_loads_offscreen(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "config"))
    monkeypatch.setenv("XDG_DATA_HOME", str(tmp_path / "data"))
    app = QApplication.instance() or QApplication([])
    provider = FrameProvider()
    engine = QQmlApplicationEngine()
    engine.addImageProvider("kinetic", provider)
    args = Namespace(profile=None, camera="auto", width=1280, height=720, fps=30)
    backend = GuiBackend(provider, args, autostart=False)
    backend.setParent(engine)
    engine.rootContext().setContextProperty("backend", backend)
    ui_path = Path(__file__).parents[1] / "src" / "kinetic" / "ui" / "Main.qml"
    engine.load(str(ui_path))
    assert engine.rootObjects()
    assert backend.inputEnabled is False
    assert backend.profileName == "Desktop"
    assert backend.profileNames == ["Desktop", "Gaming", "Media", "Discord", "Custom", "Camera Only", "Combined"]
    assert len(backend.reactionRules) == 8
    assert backend.laughterMode == "camera_only"
    backend._on_reaction_event(ReactionEvent("smile", "expression", "start", 1.0, 0.8))
    assert backend.reactionTimeline[-1]["name"] == "smile"
    backend.setEffectLayerOrder(4)
    assert backend.selectedEffect["z_order"] == 4
    backend._on_overlays({"expression_scores": {"smile": 0.75}})
    assert backend.expressionScores["smile"] == 0.75
    backend.closeWorker()
    engine.deleteLater()
    app.processEvents()


def test_virtual_camera_qml_slot_publishes_starting_and_error(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "config"))
    monkeypatch.setenv("XDG_DATA_HOME", str(tmp_path / "data"))
    app = QApplication.instance() or QApplication([])
    provider = FrameProvider()
    args = Namespace(profile=None, camera="auto", width=1280, height=720, fps=30)
    backend = GuiBackend(provider, args, autostart=False)
    backend._virtual_camera_devices = [{"path": "/dev/video10", "name": "Kinetic Virtual Camera", "driver": "v4l2loopback"}]
    engine = QQmlApplicationEngine()
    engine.addImageProvider("kinetic", provider)
    backend.setParent(engine)
    engine.rootContext().setContextProperty("backend", backend)
    ui_path = Path(__file__).parents[1] / "src" / "kinetic" / "ui" / "Main.qml"
    engine.load(str(ui_path))
    assert engine.rootObjects()

    class BrokenOutput:
        def __init__(self, *_args, **_kwargs) -> None:
            pass

        def start(self) -> None:
            raise RuntimeError("device rejected YU12 1280x720 at 30 FPS")

    monkeypatch.setattr("kinetic.reaction_runtime.VirtualCameraOutput", BrokenOutput)
    root = engine.rootObjects()[0]
    root.setProperty("page", 6)
    app.processEvents()
    start_button = root.findChild(QObject, "virtualCameraStartButton")
    assert start_button is not None
    assert QMetaObject.invokeMethod(start_button, "click")
    assert backend.virtualCameraState == "STARTING"
    app.processEvents()

    assert backend.virtualCameraState == "ERROR"
    assert "device rejected YU12" in backend.reactionError
    assert "Could not start virtual camera" in backend.error
    backend.closeWorker()
    engine.deleteLater()
    app.processEvents()


def test_reaction_rule_qml_enablement_persists_and_test_button_delivers(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "config"))
    monkeypatch.setenv("XDG_DATA_HOME", str(tmp_path / "data"))
    app = QApplication.instance() or QApplication([])
    provider = FrameProvider()
    args = Namespace(profile="Combined", camera="auto", width=1280, height=720, fps=30)
    backend = GuiBackend(provider, args, autostart=False)
    engine = QQmlApplicationEngine()
    engine.addImageProvider("kinetic", provider)
    backend.setParent(engine)
    engine.rootContext().setContextProperty("backend", backend)
    ui_path = Path(__file__).parents[1] / "src" / "kinetic" / "ui" / "Main.qml"
    engine.load(str(ui_path))
    assert engine.rootObjects()
    root = engine.rootObjects()[0]
    root.setProperty("page", 6)
    backend.setReactionRuleEnabled("laughter-meme", True)
    assert backend.enabledReactionRuleCount == 1
    assert backend.reactionRules[0]["enabled"] is True
    stored = backend._reaction_runtime.rule_store.load()
    assert next(rule for rule in stored if rule.id == "laughter-meme").enabled is True

    def visual_items(item):
        yield item
        for child in item.childItems():
            yield from visual_items(child)

    test_button = next(
        (item for item in visual_items(root.contentItem()) if item.objectName() == "reactionTest_laughter-meme"),
        None,
    )
    assert test_button is not None
    assert QMetaObject.invokeMethod(test_button, "click")

    deadline = time.monotonic() + 2.0
    while time.monotonic() < deadline:
        app.processEvents()
        if backend._reaction_runtime.engine.diagnostics["counts"].get("manual_test"):
            break
        time.sleep(0.01)
    engine_counts = backend._reaction_runtime.engine.diagnostics["counts"]
    assert engine_counts.get("manual_test") == 1
    assert backend.reactionPipelineSummary.startswith("ARMED · scheduler rules synced")
    backend.closeWorker()
    engine.deleteLater()
    app.processEvents()
