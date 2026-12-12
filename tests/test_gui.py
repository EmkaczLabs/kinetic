from __future__ import annotations

import os
from argparse import Namespace
from pathlib import Path

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from PySide6.QtQml import QQmlApplicationEngine
from PySide6.QtWidgets import QApplication

from kinetic.gui import FrameProvider, GuiBackend


def test_qt_quick_application_loads_offscreen(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "config"))
    app = QApplication.instance() or QApplication([])
    provider = FrameProvider()
    engine = QQmlApplicationEngine()
    engine.addImageProvider("kinetic", provider)
    args = Namespace(profile=None, camera="auto", width=1280, height=720, fps=30)
    backend = GuiBackend(provider, args, autostart=False)
    engine.rootContext().setContextProperty("backend", backend)
    ui_path = Path(__file__).parents[1] / "src" / "kinetic" / "ui" / "Main.qml"
    engine.load(str(ui_path))
    assert engine.rootObjects()
    assert backend.inputEnabled is False
    assert backend.profileName == "Desktop"
    assert backend.profileNames == ["Desktop", "Gaming", "Media", "Discord", "Custom"]
    backend.closeWorker()
    engine.deleteLater()
    app.processEvents()
