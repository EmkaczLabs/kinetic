import pytest
from evdev import ecodes as e

from kinetic.keyboard import KEYMAP, VirtualKeyboard, parse_shortcut


class FakeUInput:
    def __init__(self):
        self.events = []
        self.closed = False

    def write(self, event_type, code, value):
        self.events.append((event_type, code, value))

    def syn(self):
        pass

    def close(self):
        self.closed = True


def test_parse_shortcut_uses_allowlisted_keycodes():
    assert parse_shortcut("ctrl+alt+t") == (e.KEY_LEFTCTRL, e.KEY_LEFTALT, e.KEY_T)
    with pytest.raises(ValueError, match="Unsupported shortcut"):
        parse_shortcut("ctrl+run-command")
    with pytest.raises(ValueError, match="same key"):
        parse_shortcut("ctrl+control")


def test_shortcut_releases_modifiers_and_key_in_reverse_order():
    ui = FakeUInput()
    keyboard = VirtualKeyboard(ui)
    keyboard.shortcut("ctrl+shift+t")
    assert [(code, value) for _type, code, value in ui.events] == [
        (e.KEY_LEFTCTRL, 1), (e.KEY_LEFTSHIFT, 1), (e.KEY_T, 1),
        (e.KEY_T, 0), (e.KEY_LEFTSHIFT, 0), (e.KEY_LEFTCTRL, 0),
    ]
    assert keyboard.held == set()


def test_held_keys_are_released_on_close():
    ui = FakeUInput()
    keyboard = VirtualKeyboard(ui)
    keyboard.key_down("super")
    keyboard.key_down("a")
    keyboard.close()
    assert keyboard.held == set()
    assert [event[2] for event in ui.events] == [1, 1, 0, 0]
    assert ui.closed


def test_release_all_continues_after_one_key_write_fails():
    class FailingUInput(FakeUInput):
        def write(self, event_type, code, value):
            if code == e.KEY_LEFTCTRL and value == 0:
                raise OSError("device disconnected")
            super().write(event_type, code, value)

    ui = FailingUInput()
    keyboard = VirtualKeyboard(ui)
    keyboard.key_down("ctrl")
    keyboard.key_down("a")
    with pytest.raises(OSError, match="release"):
        keyboard.release_all()
    assert (e.EV_KEY, e.KEY_A, 0) in ui.events


def test_keyboard_key_aliases_are_limited_to_uinput_capabilities():
    assert KEYMAP["super"] == e.KEY_LEFTMETA
