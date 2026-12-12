"""Virtual mouse through /dev/uinput. Works on Wayland and X11."""

from collections.abc import Sequence

from evdev import UInput
from evdev import ecodes as e

WHEEL_NOTCH = 120  # REL_WHEEL_HI_RES units per classic wheel notch


class VirtualMouse:
    def __init__(self, name: str = "Kinetic"):
        caps: dict[int, Sequence[int]] = {
            e.EV_KEY: [e.BTN_LEFT, e.BTN_RIGHT, e.BTN_MIDDLE],
            e.EV_REL: [e.REL_X, e.REL_Y, e.REL_WHEEL, e.REL_WHEEL_HI_RES],
        }
        self.ui = UInput(caps, name=name)
        self.held: set[int] = set()
        self._wheel_acc = 0  # hi-res units not yet reported as a full notch

    def move(self, dx: int, dy: int) -> None:
        if dx:
            self.ui.write(e.EV_REL, e.REL_X, dx)
        if dy:
            self.ui.write(e.EV_REL, e.REL_Y, dy)
        if dx or dy:
            self.ui.syn()

    def scroll(self, hires: int) -> None:
        """Positive scrolls up. Sends hi-res units plus classic notches for old clients."""
        if not hires:
            return
        self.ui.write(e.EV_REL, e.REL_WHEEL_HI_RES, hires)
        self._wheel_acc += hires
        notches = int(self._wheel_acc / WHEEL_NOTCH)
        if notches:
            self.ui.write(e.EV_REL, e.REL_WHEEL, notches)
            self._wheel_acc -= notches * WHEEL_NOTCH
        self.ui.syn()

    def button(self, btn: int, down: bool) -> None:
        if down == (btn in self.held):
            return
        self.ui.write(e.EV_KEY, btn, 1 if down else 0)
        self.ui.syn()
        (self.held.add if down else self.held.discard)(btn)

    def release_all(self) -> None:
        failures: list[OSError] = []
        for btn in tuple(self.held):
            try:
                self.button(btn, False)
            except OSError as exc:
                failures.append(exc)
        if failures:
            raise OSError(f"Failed to release {len(failures)} virtual mouse button(s)") from failures[0]

    def close(self) -> None:
        try:
            self.release_all()
        finally:
            self.ui.close()


class NullMouse:
    """Stand-in for --dry-run: same interface, sends nothing."""

    def move(self, dx: int, dy: int) -> None: ...
    def scroll(self, hires: int) -> None: ...
    def button(self, btn: int, down: bool) -> None: ...
    def release_all(self) -> None: ...
    def close(self) -> None: ...
