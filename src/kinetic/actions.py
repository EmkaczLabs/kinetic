"""Explicit in-process action registry; only registered actions can execute."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any


class ActionRegistry:
    def __init__(self) -> None:
        self._actions: dict[str, Callable[..., Any]] = {}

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
        return action(*args, **kwargs)
