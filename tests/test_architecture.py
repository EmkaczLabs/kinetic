from pathlib import Path

import pytest

from kinetic.actions import ActionRegistry
from kinetic.events import EventBus
from kinetic.lifecycle import ShutdownRegistry
from kinetic.profiles import ProfileManager, ProfileStore, config_directory


def test_event_bus_delivers_matching_types_and_unsubscribe():
    class BaseEvent:
        pass

    class ChildEvent(BaseEvent):
        pass

    bus = EventBus()
    received = []
    unsubscribe = bus.subscribe(BaseEvent, received.append)
    bus.publish(ChildEvent())
    unsubscribe()
    bus.publish(ChildEvent())
    assert len(received) == 1


def test_action_registry_only_executes_explicitly_registered_actions():
    actions = ActionRegistry()
    actions.register("media.pause", lambda player: f"paused {player}")
    assert actions.execute("media.pause", "vlc") == "paused vlc"
    assert actions.names == ("media.pause",)
    with pytest.raises(KeyError, match="Unregistered action"):
        actions.execute("arbitrary.command")


def test_shutdown_runs_in_reverse_order_and_continues_after_failure():
    shutdown = ShutdownRegistry()
    calls = []

    def broken():
        calls.append("broken")
        raise RuntimeError("failed close")

    shutdown.register("first", lambda: calls.append("first"))
    shutdown.register("broken", broken)
    shutdown.register("last", lambda: calls.append("last"))
    assert shutdown.close() == ["broken: failed close"]
    assert calls == ["last", "broken", "first"]


def test_xdg_config_path_and_profiles_round_trip_without_enabling_gui_input(monkeypatch, tmp_path):
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "xdg"))
    assert config_directory() == tmp_path / "xdg" / "kinetic"
    store = ProfileStore(config_directory() / "config.json")
    manager = ProfileManager(store)
    assert manager.active.name == "Desktop"
    discord = next(profile for profile in manager.config.profiles if profile.name == "Discord")
    assert not discord.desktop_input_enabled
    assert discord.tracking.face is False
    manager.select("Discord")
    loaded = ProfileManager(store)
    assert loaded.active.name == "Discord"
    assert loaded.active.mode == "desk"
    assert not loaded.active.desktop_input_enabled
    assert loaded.store.path.is_file()


def test_profile_store_rejects_unknown_active_profile(tmp_path: Path):
    store = ProfileStore(tmp_path / "config.json")
    store.path.parent.mkdir(parents=True, exist_ok=True)
    store.path.write_text('{"active_profile": "missing", "profiles": []}', encoding="utf-8")
    with pytest.raises(ValueError, match="Unknown active profile"):
        store.load()
