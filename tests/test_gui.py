from __future__ import annotations

import os
from argparse import Namespace
from pathlib import Path
from types import SimpleNamespace

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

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
