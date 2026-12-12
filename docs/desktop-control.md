# Desktop input and action safety

Kinetic uses `/dev/uinput` for relative mouse and keyboard events. It does not
run as root. As before, Linux access to `/dev/uinput` is required for control;
the application does not change udev rules or permissions.

## Emergency stop

While a session is running, open another terminal and run:

```sh
uv run kinetic --stop
```

The command sends a stop message over a Linux per-user abstract UNIX socket.
It has no filesystem socket to remove and the app releases held mouse buttons
and keys before closing devices. `Ctrl+C` remains available from the launch
terminal. The stop server runs for each active session; if no session is
listening, `--stop` reports that.

## Safe input and actions

`--dry-run` prevents mouse and keyboard uinput, MPRIS, lock, and notification
side effects. It still runs camera and tracking. A selected profile with
desktop input disabled also avoids creating the uinput mouse or keyboard. The
built-in profiles all start with desktop input disabled; CLI users can opt in
with `--enable-desktop-control`. GUI sessions must keep input disabled until
the user turns it on.

The action registry only calls registered action names. Keyboard shortcuts use
a fixed key allowlist and release keys after each shortcut. MPRIS and KDE/D-Bus
actions use argv-based subprocess calls rather than a shell. D-Bus actions and
custom commands require explicit authorization; custom executables must be
absolute, executable files. Arbitrary command strings are never evaluated by a
shell. The application does not register unreviewed user commands by default.

Tracking loss, mode changes, emergency stop, exceptions, and shutdown call the
input release path. Keyboard actions are lazy: a virtual keyboard is opened
only after an enabled action requests it.
