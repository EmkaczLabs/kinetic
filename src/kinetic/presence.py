"""Pause media when you walk away, lock the screen later, resume when you are back."""

from dataclasses import dataclass


@dataclass
class PresenceConfig:
    pause_after: float = 8.0   # seconds without a person before media pauses
    lock_after: float = 90.0   # seconds before the screen locks; 0 = never


class Presence:
    def __init__(self, desktop, cfg: PresenceConfig | None = None):
        self.desktop = desktop
        self.cfg = cfg or PresenceConfig()
        self.last_seen: float | None = None
        self.away = False
        self.locked_by_us = False
        self.paused: list[str] = []   # players we paused, resumed on return
        self.next_lock_check = 0.0

    @property
    def state(self) -> str:
        if self.locked_by_us:
            return "locked"
        return "away" if self.away else "present"

    def update(self, person: bool, t: float) -> None:
        if self.last_seen is None:
            self.last_seen = t
        if person:
            self.last_seen = t
            if self.away:
                self.away = False
            if self.paused and t >= self.next_lock_check:
                # resume only once the screen is unlocked, so nothing plays behind the lock screen
                self.next_lock_check = t + 1.0
                if not self.locked_by_us or not self.desktop.is_locked():
                    self.desktop.play(self.paused)
                    self.paused = []
                    self.locked_by_us = False
            elif not self.paused:
                self.locked_by_us = False
            return

        absent = t - self.last_seen
        if not self.away and absent >= self.cfg.pause_after:
            self.away = True
            self.paused = self.desktop.playing_players()
            self.desktop.pause(self.paused)
        if self.cfg.lock_after and not self.locked_by_us and absent >= self.cfg.lock_after:
            self.locked_by_us = True
            self.desktop.lock()
