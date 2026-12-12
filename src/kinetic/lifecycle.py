"""Best-effort resource shutdown that runs every registered cleanup action."""

from __future__ import annotations

from collections.abc import Callable


class ShutdownRegistry:
    def __init__(self) -> None:
        self._cleanups: list[tuple[str, Callable[[], None]]] = []

    def register(self, name: str, cleanup: Callable[[], None]) -> None:
        self._cleanups.append((name, cleanup))

    def close(self) -> list[str]:
        errors: list[str] = []
        while self._cleanups:
            name, cleanup = self._cleanups.pop()
            try:
                cleanup()
            except Exception as exc:  # noqa: BLE001 - continue closing independent resources
                errors.append(f"{name}: {exc}")
        return errors
