"""Desktop actions: media players (MPRIS via playerctl), screen lock, notifications."""

import subprocess


def _out(*args: str) -> str:
    try:
        return subprocess.run(args, check=False, capture_output=True, text=True, timeout=2).stdout.strip()
    except (OSError, subprocess.TimeoutExpired):
        return ""


def _fire(*args: str) -> None:
    try:
        subprocess.Popen(args, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    except OSError:
        pass


class Desktop:
    def __init__(self, dry_run: bool = False):
        self.dry_run = dry_run

    def _do(self, *args: str) -> None:
        print("[action]", " ".join(args), flush=True)
        if not self.dry_run:
            _fire(*args)

    def notify(self, msg: str) -> None:
        print(msg, flush=True)
        if not self.dry_run:
            _fire("notify-send", "-t", "1500", "Kinetic", msg)

    def playing_players(self) -> list[str]:
        players = _out("playerctl", "-l").splitlines()
        return [p for p in players if _out("playerctl", "-p", p, "status") == "Playing"]

    def pause(self, players: list[str]) -> None:
        for p in players:
            self._do("playerctl", "-p", p, "pause")

    def play(self, players: list[str]) -> None:
        for p in players:
            self._do("playerctl", "-p", p, "play")

    def play_pause(self) -> None:
        self._do("playerctl", "play-pause")

    def seek(self, seconds: int) -> None:
        self._do("playerctl", "position", f"{abs(seconds)}{'+' if seconds > 0 else '-'}")

    def lock(self) -> None:
        self._do("loginctl", "lock-session")

    def is_locked(self) -> bool:
        return _out("loginctl", "show-session", "auto", "-p", "LockedHint", "--value") == "yes"
