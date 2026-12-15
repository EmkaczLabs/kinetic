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


def test_action_registry_dry_run_records_without_executing(capsys):
    calls = []
    actions = ActionRegistry(dry_run=True)
    actions.register("unsafe.action", lambda: calls.append("called"))
    assert actions.execute("unsafe.action") is None
    assert calls == []
    assert actions.calls == [("unsafe.action", (), {})]
    assert "[dry-run action] unsafe.action" in capsys.readouterr().out


def test_custom_command_requires_authorization_and_never_uses_a_shell(monkeypatch, tmp_path):
    from kinetic.actions import AuthorizedCommand

    executable = tmp_path / "approved-tool"
    executable.write_text("#!/bin/sh\nexit 0\n", encoding="utf-8")
    executable.chmod(0o700)
    actions = ActionRegistry()
    with pytest.raises(PermissionError, match="explicitly authorized"):
        actions.register_custom_command(AuthorizedCommand("custom.test", executable))
    calls = []
    monkeypatch.setattr("kinetic.actions.subprocess.Popen", lambda argv, **kwargs: calls.append((argv, kwargs)))
    actions.register_custom_command(AuthorizedCommand("custom.test", executable, ("fixed;arg",), True))
    actions.execute("custom.test", "extra arg")
    assert calls[0][0] == [str(executable), "fixed;arg", "extra arg"]
    assert "shell" not in calls[0][1]


def test_dbus_actions_require_explicit_authorization_and_use_argv(monkeypatch):
    actions = ActionRegistry()
    with pytest.raises(PermissionError, match="explicitly authorized"):
        actions.register_dbus_action("kde.launch", "org.kde.Service", "/Action", "org.kde.Action", "Run")
    calls = []
    monkeypatch.setattr("kinetic.actions.subprocess.Popen", lambda argv, **kwargs: calls.append(argv))
    actions.register_dbus_action(
        "kde.launch", "org.kde.Service", "/Action", "org.kde.Action", "Run",
        ("parameter",), authorized=True, executable="/usr/bin/gdbus",
    )
    actions.execute("kde.launch")
    assert calls == [["/usr/bin/gdbus", "call", "--session", "--dest", "org.kde.Service",
                      "--object-path", "/Action", "--method", "org.kde.Action.Run", "parameter"]]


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


def test_existing_profile_config_migrates_new_camera_profiles_without_changing_user_profile(tmp_path: Path):
    store = ProfileStore(tmp_path / "config.json")
    store.path.parent.mkdir(parents=True, exist_ok=True)
    store.path.write_text(
        '{"active_profile":"Studio","profiles":[{"name":"Studio","mode":"couch",'
        '"cursor_preset":"balanced","tracking":{"hands":false},"desktop_input_enabled":false}]}',
        encoding="utf-8",
    )

    loaded = store.load()

    studio = next(profile for profile in loaded.profiles if profile.name == "Studio")
    camera = next(profile for profile in loaded.profiles if profile.name == "Camera Only")
    combined = next(profile for profile in loaded.profiles if profile.name == "Combined")
    assert loaded.active_profile == "Studio"
    assert studio.mode == "couch" and not studio.tracking.hands
    assert camera.tracking.face and camera.tracking.reactions and camera.tracking.virtual_camera
    assert not camera.tracking.body and not camera.desktop_input_enabled
    assert combined.tracking.body and combined.tracking.face and combined.tracking.reactions
    assert not combined.desktop_input_enabled
