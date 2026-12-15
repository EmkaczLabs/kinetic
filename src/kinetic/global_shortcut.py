"""User-approved emergency shortcut through the XDG desktop portal."""

from __future__ import annotations

import uuid

from PySide6 import QtDBus
from PySide6.QtCore import SLOT, QObject, Signal, Slot

PORTAL_SERVICE = "org.freedesktop.portal.Desktop"
PORTAL_PATH = "/org/freedesktop/portal/desktop"
SHORTCUTS_IFACE = "org.freedesktop.portal.GlobalShortcuts"
REQUEST_IFACE = "org.freedesktop.portal.Request"
SESSION_IFACE = "org.freedesktop.portal.Session"


class GlobalEmergencyShortcut(QObject):
    """Registers Ctrl+Alt+Shift+K after launch using the desktop consent portal."""

    status_changed = Signal(str)

    def __init__(self, activated, parent: QObject | None = None):
        super().__init__(parent)
        self._activated = activated
        self._bus = QtDBus.QDBusConnection.sessionBus()
        self._interface = QtDBus.QDBusInterface(
            PORTAL_SERVICE, PORTAL_PATH, SHORTCUTS_IFACE, self._bus,
        )
        self._session = ""
        self._status = "Not registered"
        self._prefix = "_".join(self._bus.baseService().lstrip(":").split("."))
        self._token = "kinetic_" + uuid.uuid4().hex
        self._bus.connect(
            PORTAL_SERVICE, PORTAL_PATH, SHORTCUTS_IFACE, "Activated", "osta{sv}", self,
            SLOT("on_activated(QDBusObjectPath,QString,qulonglong,QVariantMap)").encode(),
        )

    @property
    def status(self) -> str:
        return self._status

    def _set_status(self, value: str) -> None:
        self._status = value
        self.status_changed.emit(value)

    def register(self) -> None:
        if not self._bus.isConnected() or not self._interface.isValid():
            self._set_status("Global shortcut portal is unavailable")
            return
        self._set_status("Waiting for desktop shortcut approval")
        request = f"/org/freedesktop/portal/desktop/request/{self._prefix}/{self._token}"
        self._bus.connect(
            PORTAL_SERVICE, request, REQUEST_IFACE, "Response", "ua{sv}", self,
            SLOT("on_session_response(uint,QVariantMap)").encode(),
        )
        self._interface.asyncCallWithArgumentList("CreateSession", [{
            "handle_token": self._token,
            "session_handle_token": self._token + "_session",
        }])

    @Slot(int, "QVariantMap")
    def on_session_response(self, response: int, results: dict) -> None:
        if response != 0:
            self._set_status("Global shortcut session was not approved")
            return
        self._session = str(results.get("session_handle", ""))
        if not self._session:
            self._set_status("Desktop did not return a shortcut session")
            return
        bind_token = self._token + "_bind"
        request = f"/org/freedesktop/portal/desktop/request/{self._prefix}/{bind_token}"
        self._bus.connect(
            PORTAL_SERVICE, request, REQUEST_IFACE, "Response", "ua{sv}", self,
            SLOT("on_bind_response(uint,QVariantMap)").encode(),
        )
        shortcuts = [(
            "emergency-stop",
            {
                "description": "Immediately disable all reactions and return the virtual camera to clean output.",
                "preferred_trigger": "CTRL+ALT+SHIFT+K",
            },
        )]
        self._interface.asyncCallWithArgumentList(
            "BindShortcuts",
            [QtDBus.QDBusObjectPath(self._session), shortcuts, "", {"handle_token": bind_token}],
        )

    @Slot(int, "QVariantMap")
    def on_bind_response(self, response: int, results: dict) -> None:
        if response != 0:
            self._set_status("Global emergency shortcut was not approved")
            return
        bound = results.get("shortcuts", [])
        trigger = "Ctrl+Alt+Shift+K"
        if bound:
            properties = bound[0][1]
            trigger = str(properties.get("trigger_description", trigger))
        self._set_status(f"Emergency shortcut active: {trigger}")

    @Slot(QtDBus.QDBusObjectPath, str, "qulonglong", "QVariantMap")
    def on_activated(self, session: QtDBus.QDBusObjectPath, shortcut_id: str, _timestamp: int, _options: dict) -> None:
        if str(session) == self._session and shortcut_id == "emergency-stop":
            self._activated()

    def close(self) -> None:
        if self._session:
            interface = QtDBus.QDBusInterface(
                PORTAL_SERVICE, self._session, SESSION_IFACE, self._bus,
            )
            interface.asyncCall("Close")
            self._session = ""
