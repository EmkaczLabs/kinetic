"""Safe virtual keyboard shortcuts with tracked key-release state."""

from __future__ import annotations

from collections.abc import Iterable, Sequence

from evdev import UInput
from evdev import ecodes as e


def _keymap() -> dict[str, int]:
    keys: dict[str, int] = {}
    for char in "abcdefghijklmnopqrstuvwxyz0123456789":
        keys[char] = getattr(e, f"KEY_{char.upper()}")
    for number in range(1, 13):
        keys[f"f{number}"] = getattr(e, f"KEY_F{number}")
    keys.update({
        "ctrl": e.KEY_LEFTCTRL, "control": e.KEY_LEFTCTRL,
        "alt": e.KEY_LEFTALT, "shift": e.KEY_LEFTSHIFT,
        "super": e.KEY_LEFTMETA, "meta": e.KEY_LEFTMETA, "win": e.KEY_LEFTMETA,
        "esc": e.KEY_ESC, "escape": e.KEY_ESC, "enter": e.KEY_ENTER,
        "return": e.KEY_ENTER, "space": e.KEY_SPACE, "tab": e.KEY_TAB,
        "backspace": e.KEY_BACKSPACE, "delete": e.KEY_DELETE,
        "up": e.KEY_UP, "down": e.KEY_DOWN, "left": e.KEY_LEFT, "right": e.KEY_RIGHT,
        "home": e.KEY_HOME, "end": e.KEY_END,
        "pageup": e.KEY_PAGEUP, "pagedown": e.KEY_PAGEDOWN,
    })
    return keys


KEYMAP = _keymap()


def parse_shortcut(shortcut: str | Iterable[str]) -> tuple[int, ...]:
    names = shortcut.split("+") if isinstance(shortcut, str) else list(shortcut)
    if not names or any(not name.strip() for name in names):
        raise ValueError("shortcut must contain one or more key names")
    try:
        codes = tuple(KEYMAP[name.strip().lower()] for name in names)
    except KeyError as exc:
        raise ValueError(f"Unsupported shortcut key: {exc.args[0]}") from exc
    if len(set(codes)) != len(codes):
        raise ValueError("shortcut cannot press the same key more than once")
    return codes


class VirtualKeyboard:
    """Inject allowlisted keycodes and release every held key on close."""

    def __init__(self, ui: UInput | None = None):
        self.ui = ui or UInput({e.EV_KEY: sorted(set(KEYMAP.values()))}, name="Kinetic Keyboard")
        self.held: set[int] = set()

    def key_down(self, key: str | int) -> None:
        code = KEYMAP[key.lower()] if isinstance(key, str) and key.lower() in KEYMAP else key
        if not isinstance(code, int) or code not in KEYMAP.values():
            raise ValueError(f"Unsupported key: {key}")
        if code not in self.held:
            self.ui.write(e.EV_KEY, code, 1)
            self.ui.syn()
            self.held.add(code)

    def key_up(self, key: str | int) -> None:
        code = KEYMAP[key.lower()] if isinstance(key, str) and key.lower() in KEYMAP else key
        if not isinstance(code, int) or code not in KEYMAP.values():
            raise ValueError(f"Unsupported key: {key}")
        if code in self.held:
            self.ui.write(e.EV_KEY, code, 0)
            self.ui.syn()
            self.held.remove(code)

    def shortcut(self, shortcut: str | Sequence[str]) -> None:
        codes = parse_shortcut(shortcut)
        try:
            for code in codes:
                self.ui.write(e.EV_KEY, code, 1)
                self.held.add(code)
            self.ui.syn()
            for code in reversed(codes):
                self.ui.write(e.EV_KEY, code, 0)
                self.held.remove(code)
            self.ui.syn()
        except Exception:
            self.release_all()
            raise

    def release_all(self) -> None:
        failures: list[OSError] = []
        for code in tuple(self.held):
            try:
                self.ui.write(e.EV_KEY, code, 0)
                self.held.remove(code)
            except OSError as exc:
                failures.append(exc)
        try:
            self.ui.syn()
        except OSError as exc:
            failures.append(exc)
        if failures:
            raise OSError(f"Failed to release {len(failures)} virtual key event(s)") from failures[0]

    def close(self) -> None:
        try:
            self.release_all()
        finally:
            self.ui.close()
