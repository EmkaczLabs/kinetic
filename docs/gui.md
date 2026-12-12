# Desktop GUI

Start the Qt Quick application with:

```sh
uv run kinetic --gui
```

The GUI provides Overview, Tracking Lab, Performance Lab, Gestures, Profiles
and Settings screens. It creates one physical camera session and passes its
latest frame between hand inference, optional face/body analysis, and preview.
Camera/model work runs in a worker thread; the Qt event loop only receives
copied frames and periodic metrics. Tracking Lab draws normalized landmarks
from the shared stream.

Desktop input is disabled when the GUI starts and remains off after changing
profiles. Enable it with the Desktop control switch when you are ready. The
GUI creates the virtual input device only after that explicit toggle. The tray
menu can show the window, stop tracking, or quit the application. When a system
tray is available, closing the last window keeps the application running;
choose Quit Kinetic from the tray to release all resources. Without a tray,
closing the last window exits the application.

Profiles are saved in `~/.config/kinetic/config.json` or
`$XDG_CONFIG_HOME/kinetic/config.json`. The built-in Desktop, Gaming, Media,
Discord and Custom profiles all keep desktop control disabled by default.
Tracking module choices are saved with the active profile. Camera settings are
requested values; the GUI displays negotiated settings once the camera opens.

The default inference backend is CPU. GPU is an explicit option and requires a
compatible EGL/OpenGL runtime; see [performance measurements](performance-baseline.md#mediapipe-backend-comparison)
for current limitations. Face tracking downloads the optional local model when
enabled. Face-derived values are visual signals, not emotion labels.

## Hardware acceptance

1. Run `uv run kinetic --gui` on the target KDE/Wayland desktop and confirm the
   tray icon can show, stop and quit the application.
2. Confirm the preview updates and the Tracking Lab overlays hand/body/face
   landmarks when those modules are enabled.
3. Switch profiles and confirm the selected name persists after relaunch.
4. Confirm desktop input is off after startup and profile changes. Enable it
   only after checking `/dev/uinput` access, then verify pointer, pinch click,
   release on hand loss, and the emergency stop command in
   [desktop control](desktop-control.md).
5. Compare reported capture/tracking FPS with the camera's negotiated mode.
   Physical pointer feel and hand-to-screen latency require manual measurement;
   GUI software metrics do not measure sensor or compositor delay.
6. Try CPU/GPU backend selection and optional body/face tracking on the target
   hardware. GPU support and facial heuristics are hardware/model dependent.
