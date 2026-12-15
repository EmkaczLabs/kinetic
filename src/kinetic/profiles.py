"""Persistent XDG profile definitions for desktop control and tracking modules."""

from __future__ import annotations

import json
import os
import tempfile
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Literal

from .gestures import PRESETS

ProfileMode = Literal["auto", "desk", "couch"]


@dataclass
class TrackingModules:
    hands: bool = True
    body: bool = True
    face: bool = False
    reactions: bool = False
    virtual_camera: bool = False


@dataclass
class Profile:
    name: str
    mode: ProfileMode = "desk"
    cursor_preset: str = "balanced"
    tracking: TrackingModules = field(default_factory=TrackingModules)
    desktop_input_enabled: bool = False


BUILTIN_PROFILES = (
    Profile("Desktop", "auto", "balanced", TrackingModules(True, True, False), False),
    Profile("Gaming", "desk", "responsive", TrackingModules(True, False, False), False),
    Profile("Media", "couch", "balanced", TrackingModules(True, True, False), False),
    Profile("Discord", "desk", "precision", TrackingModules(True, False, False), False),
    Profile("Custom", "desk", "balanced", TrackingModules(), False),
    Profile("Camera Only", "auto", "balanced", TrackingModules(True, False, True, True, True), False),
    Profile("Combined", "auto", "balanced", TrackingModules(True, True, True, True, True), False),
)


@dataclass
class UserConfig:
    active_profile: str = "Desktop"
    profiles: list[Profile] = field(default_factory=lambda: [
        Profile(profile.name, profile.mode, profile.cursor_preset,
                TrackingModules(**asdict(profile.tracking)), profile.desktop_input_enabled)
        for profile in BUILTIN_PROFILES
    ])


def config_directory() -> Path:
    base = Path(os.environ["XDG_CONFIG_HOME"]).expanduser() if os.environ.get("XDG_CONFIG_HOME") else Path.home() / ".config"
    return base / "kinetic"


def data_directory() -> Path:
    base = Path(os.environ["XDG_DATA_HOME"]).expanduser() if os.environ.get("XDG_DATA_HOME") else Path.home() / ".local" / "share"
    return base / "kinetic"


def _profile_from_dict(raw: dict) -> Profile:
    tracking = TrackingModules(**raw.get("tracking", {}))
    return Profile(
        name=raw["name"],
        mode=raw.get("mode", "desk"),
        cursor_preset=raw.get("cursor_preset", "balanced"),
        tracking=tracking,
        desktop_input_enabled=bool(raw.get("desktop_input_enabled", False)),
    )


class ProfileStore:
    def __init__(self, path: Path | None = None):
        self.path = path or config_directory() / "config.json"

    def load(self) -> UserConfig:
        if not self.path.exists():
            return UserConfig()
        raw = json.loads(self.path.read_text(encoding="utf-8"))
        profiles = [_profile_from_dict(item) for item in raw.get("profiles", [])]
        if not profiles:
            profiles = [_profile_from_dict(asdict(profile)) for profile in BUILTIN_PROFILES]
        present = {profile.name for profile in profiles}
        profiles.extend(
            _profile_from_dict(asdict(profile)) for profile in BUILTIN_PROFILES if profile.name not in present
        )
        config = UserConfig(raw.get("active_profile", "Desktop"), profiles)
        if config.active_profile not in {profile.name for profile in profiles}:
            raise ValueError(f"Unknown active profile in {self.path}: {config.active_profile}")
        for profile in profiles:
            if profile.cursor_preset not in (*PRESETS, "custom"):
                raise ValueError(f"Unknown cursor preset for profile {profile.name}: {profile.cursor_preset}")
        return config

    def save(self, config: UserConfig) -> None:
        if config.active_profile not in {profile.name for profile in config.profiles}:
            raise ValueError("active_profile must name a saved profile")
        self.path.parent.mkdir(parents=True, exist_ok=True)
        content = json.dumps(asdict(config), indent=2) + "\n"
        fd, tmp_name = tempfile.mkstemp(prefix="kinetic-", suffix=".json", dir=self.path.parent)
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as tmp:
                tmp.write(content)
                tmp.flush()
                os.fsync(tmp.fileno())
            os.replace(tmp_name, self.path)
        finally:
            if os.path.exists(tmp_name):
                os.unlink(tmp_name)


class ProfileManager:
    def __init__(self, store: ProfileStore | None = None):
        self.store = store or ProfileStore()
        self.config = self.store.load()

    @property
    def active(self) -> Profile:
        return next(profile for profile in self.config.profiles if profile.name == self.config.active_profile)

    def select(self, name: str) -> Profile:
        if name not in {profile.name for profile in self.config.profiles}:
            raise KeyError(f"Unknown profile: {name}")
        self.config.active_profile = name
        self.store.save(self.config)
        return self.active
