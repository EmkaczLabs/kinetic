"""Explicit in-process action registry; only registered actions can execute."""

from __future__ import annotations

import os
import re
import subprocess
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any


@dataclass(frozen=True)
class AuthorizedCommand:
    name: str
    executable: Path
    arguments: tuple[str, ...] = ()
    authorized: bool = False


class ActionRegistry:
    def __init__(self, dry_run: bool = False) -> None:
        self._actions: dict[str, Callable[..., Any]] = {}
        self.dry_run = dry_run
        self.calls: list[tuple[str, tuple[Any, ...], dict[str, Any]]] = []

    @property
    def names(self) -> tuple[str, ...]:
        return tuple(sorted(self._actions))

    def register(self, name: str, action: Callable[..., Any]) -> None:
        if not name or name in self._actions:
            raise ValueError(f"Action name is empty or already registered: {name!r}")
        self._actions[name] = action

    def execute(self, name: str, *args: Any, **kwargs: Any) -> Any:
        try:
            action = self._actions[name]
        except KeyError as exc:
            raise KeyError(f"Unregistered action: {name}") from exc
        self.calls.append((name, args, kwargs))
        if self.dry_run:
            print(f"[dry-run action] {name}", flush=True)
            return None
        return action(*args, **kwargs)

    def register_custom_command(self, command: AuthorizedCommand) -> None:
        if not command.authorized:
            raise PermissionError("custom commands must be explicitly authorized by the user")
        executable = command.executable.expanduser()
        if not executable.is_absolute() or not executable.is_file() or not os.access(executable, os.X_OK):
            raise ValueError(f"custom command executable must be an absolute executable file: {executable}")
        if any("\x00" in arg for arg in command.arguments):
            raise ValueError("custom command arguments cannot contain NUL bytes")
        self.register(
            command.name,
            lambda *extra: subprocess.Popen(
                [str(executable), *command.arguments, *(str(value) for value in extra)],
                stdin=subprocess.DEVNULL,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                close_fds=True,
                start_new_session=True,
            ),
        )

    def register_dbus_action(
        self,
        name: str,
        service: str,
        object_path: str,
        interface: str,
        method: str,
        arguments: tuple[str, ...] = (),
        *,
        authorized: bool = False,
        executable: str = "gdbus",
    ) -> None:
        if not authorized:
            raise PermissionError("D-Bus actions must be explicitly authorized by the user")
        if not re.fullmatch(r"[A-Za-z0-9_.-]+", service):
            raise ValueError("invalid D-Bus service name")
        if not object_path.startswith("/") or "\x00" in object_path:
            raise ValueError("D-Bus object path must be absolute")
        if not re.fullmatch(r"[A-Za-z0-9_.]+", interface) or not re.fullmatch(r"[A-Za-z0-9_]+", method):
            raise ValueError("invalid D-Bus interface or method")
        if any("\x00" in arg for arg in arguments):
            raise ValueError("D-Bus arguments cannot contain NUL bytes")

        def invoke(*extra: str) -> subprocess.Popen[bytes]:
            return subprocess.Popen(
                [executable, "call", "--session", "--dest", service, "--object-path", object_path,
                 "--method", f"{interface}.{method}", *arguments, *extra],
                stdin=subprocess.DEVNULL,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                close_fds=True,
                start_new_session=True,
            )

        self.register(name, invoke)
