"""Per-user Linux abstract-socket emergency stop, with no filesystem socket."""

from __future__ import annotations

import os
import socket
import threading
from collections.abc import Callable

SOCKET_NAME = f"\0kinetic-emergency-{os.getuid()}"


def request_emergency_stop(timeout: float = 1.0) -> bool:
    with socket.socket(socket.AF_UNIX, socket.SOCK_DGRAM) as client:
        client.settimeout(timeout)
        try:
            client.sendto(b"STOP", SOCKET_NAME)
        except OSError:
            return False
        return True


class EmergencyStopServer:
    def __init__(self, on_stop: Callable[[], None]):
        self._on_stop = on_stop
        self._socket = socket.socket(socket.AF_UNIX, socket.SOCK_DGRAM)
        self._socket.bind(SOCKET_NAME)
        self._socket.settimeout(0.2)
        self._stopping = threading.Event()
        self._thread = threading.Thread(target=self._run, name="kinetic-emergency-stop", daemon=True)
        self._thread.start()

    def _run(self) -> None:
        while not self._stopping.is_set():
            try:
                message, _address = self._socket.recvfrom(32)
            except TimeoutError:
                continue
            except OSError:
                return
            if message == b"STOP":
                self._on_stop()

    def close(self) -> None:
        self._stopping.set()
        self._socket.close()
        self._thread.join(timeout=1.0)
