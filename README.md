# Kinetic

Real-time gesture control, computer vision and reactive virtual camera for Linux.

**Control your Linux desktop with your hands and a plain webcam, on Wayland.**

Move the cursor with your palm, click with a pinch, scroll with two fingers.
Walk away and your video pauses; come back and it plays again. Sit back on the
couch and raise a hand to pause the movie.

No special hardware: any webcam works. The default uses local CPU inference
with Google's MediaPipe models; experimental GPU inference is optional.

The Qt Quick desktop app includes live tracking, performance, gesture,
profile and settings screens. Reactive virtual-camera output remains planned
work and is not available yet.

Optional face tracking runs locally with MediaPipe and reports landmarks,
blendshape measurements, head pose and simple temporal gesture heuristics. It
does not infer emotion. Experimental visual-laughter scoring is only a local
heuristic and has not been validated; no microphone input is used.

## Why this one

Most webcam gesture projects move the mouse with `pyautogui` or `xdotool`.
Those only work on X11, so on a modern Wayland desktop (KDE Plasma, GNOME)
the cursor does not move at all.

kinetic creates a **real virtual mouse through `/dev/uinput`**, the same
kernel interface a USB mouse uses. The compositor cannot tell it apart from
hardware, so it works on Wayland and X11 alike, with any app.

Beyond that:

- **Smooth, steady cursor.** A One Euro filter removes jitter when your hand is
  still and keeps lag low when it moves. The cursor follows your palm centre,
  not a fingertip, so it does not jump when you pinch to click.
- **Knows when you leave.** A body model watches whether you are at the
  computer. Media pauses when you go, the screen locks later, and only what
  was playing resumes when you are back. If the screen locked, nothing plays
  until you unlock it.
- **Tells you from a pillow.** Far-away detections only count as a person if
  a face is visible.
- **Desk and couch modes.** It measures how far you are from the camera and
  switches between them on its own.
- **Tested.** The gesture, presence and mode logic has unit tests.

## Modes

### Desk: hand mouse

| Gesture | Action |
|---|---|
| Open hand, move it | Move the cursor |
| Thumb + index pinch | Left button (hold the pinch to drag) |
| Thumb + middle pinch | Right button |
| Index + middle up, move up/down | Scroll |
| Fist | Clutch: cursor stops, move your hand back to the centre |
| Fist held for 2 s | Turn the hand mouse on/off |

### Couch: media control

The cursor is off. From across the room a hand is too small to tell open from
closed, so these gestures use only the body model.

| Gesture | Action |
|---|---|
| Raise one hand high above your head, hold still ~0.7 s | Play / pause |
| Swipe a raised hand right | Seek +10 s |
| Swipe a raised hand left | Seek -10 s |

Lower your hand before the next play/pause. Both hands up counts as a
stretch and does nothing.

### Presence (always on)

| You | What happens |
|---|---|
| Out of view for 8 s | Playing media pauses |
| Out of view for 90 s | Screen locks |
| Back in view | Media you were playing resumes (after unlock) |

Media control uses MPRIS through `playerctl`, so it works with browsers, mpv,
VLC, Spotify and other players.

## Requirements

- Linux with a webcam
- [uv](https://docs.astral.sh/uv/) (it installs Python 3.12 for you; MediaPipe
  does not support newer Python versions yet)
- Write access to `/dev/uinput`. Many desktops grant it to the logged-in
  user already. If not, add a udev rule:

  ```sh
  echo 'KERNEL=="uinput", TAG+="uaccess"' | sudo tee /etc/udev/rules.d/70-uinput.rules
  sudo udevadm control --reload && sudo udevadm trigger
  ```

- `playerctl` for media control, `loginctl` (systemd) for the screen lock,
  `notify-send` for notifications

## Run

```sh
git clone https://github.com/EmkaczLabs/kinetic.git && cd kinetic
uv run kinetic --preview
```

The first start downloads the MediaPipe models (~14 MB) to `models/`.

| Command | What it does |
|---|---|
| `uv run kinetic` | Run without a window |
| `uv run kinetic --gui` | Open the desktop app (desktop input starts disabled) |
| `uv run kinetic --preview` | Show the camera with a debug overlay |
| `uv run kinetic --dry-run --preview` | Detect only: no mouse events, no media actions |
| `uv run kinetic --mode desk` | Force a mode: `auto` (default), `desk` or `couch` |
| `uv run kinetic --no-presence` | Do not pause media or lock when you leave |
| `uv run kinetic --mode desk --no-presence --metrics` | Print capture, inference and processing metrics |
| `uv run kinetic --list-camera-modes` | Show supported V4L2 formats, sizes and rates |
| `uv run kinetic --face-tracking` | Enable local face landmarks and blendshape metrics |
| `uv run kinetic --list-profiles` | List saved profile and module settings |
| `uv run kinetic --profile Discord --dry-run` | Use a profile; built-in profiles keep mouse injection disabled until enabled explicitly |
| `uv run kinetic --stop` | Emergency-stop the active session from another terminal |

For benchmarking, compare `--inference-mode video` and `--inference-mode live`
with `--hand-delegate cpu`. The GPU delegate requires a working EGL/OpenGL
environment and is experimental: this runtime emitted an unresolved
TensorFlow Lite synchronization warning during inference, so CPU remains the
recommended default. See the [backend measurements and caveats](docs/performance-baseline.md#mediapipe-backend-comparison).

Press `q` or `Esc` in the preview window, or `Ctrl+C` in the terminal, to quit.
The legacy `uv run wayhand ...` command remains available for compatibility.

Profiles are stored in `~/.config/kinetic/config.json` (or
`$XDG_CONFIG_HOME/kinetic/config.json`). Cursor tuning can be overridden on the
command line. See [profile settings](docs/profiles.md).

See the [desktop GUI guide](docs/gui.md) for screen details, worker behavior,
safe input setup and the hardware acceptance checklist.
The shared frame, reaction and virtual-camera contracts are described in the
[next-phase architecture note](docs/reactions-architecture.md); reaction
overlays and virtual-camera output are still unimplemented.

Desktop and keyboard input safety, authorized actions, dry-run behavior, and
the emergency stop are described in [desktop-control.md](docs/desktop-control.md).

Metrics include application queue residence since `VideoCapture.read()` returns,
process CPU as a percentage of one core, and NVIDIA GPU utilization for the whole
device. Enabled input mode reports `read_to_uinput_ms`; dry-run or a profile
with desktop input disabled reports `read_to_mouse_call_ms` because it does
not submit events to uinput. Neither
includes camera sensor/driver buffering or measures physical hand-to-screen
latency. See the [measured baseline](docs/performance-baseline.md) for hardware
results and limits.

## Choosing a camera

By default Kinetic requests 1280×720 at 30 FPS and prefers MJPEG when the
camera supports it. The negotiated size, rate and pixel format are reported.
Choose `--pixel-format yuyv` to try uncompressed YUYV; unsupported formats are
reported and the camera's actual mode is retained. `--fps` is a request, so use
`--metrics` to see the observed capture rate. By default Kinetic uses the first
real webcam and skips virtual ones
(OBS Virtual Camera, DroidCam and other v4l2loopback devices). To see what
you have:

```sh
uv run kinetic --list-cameras
```

```
/dev/video0    virtual  Loopback video device
/dev/video1    webcam   Insta360 Link 2C Pro: Insta360

Stable names (survive replugging):
  /dev/v4l/by-id/usb-Insta360_Insta360_Link_2C_Pro-video-index0
```

Then pick one with `--camera`:

```sh
uv run kinetic --camera /dev/video1
uv run kinetic --camera /dev/v4l/by-id/usb-Insta360_Insta360_Link_2C_Pro-video-index0
```

The `/dev/v4l/by-id/...` path is best: `/dev/videoN` numbers can change when
you replug the camera.

## Reaction Studio and virtual camera

Launch the native studio with:

```sh
uv run kinetic --gui
```

Open **Reaction Studio** for raw or composed preview, local reaction rules,
the asset library, laughter detection mode, and virtual-camera controls.
Reaction presets start disabled. Camera processing and bundled demo assets are
local; microphone analysis starts disabled and must be explicitly enabled. To
install the optional audio capture dependency, run `uv sync --extra audio`.

Virtual-camera output is paced separately at 1280×720 and 30 FPS using the
system FFmpeg V4L2 muxer and YU12 output. Install `ffmpeg` if needed. When the
physical camera supplies fewer frames, Kinetic repeats its latest frame. On Arch
or CachyOS, install `v4l2loopback-dkms` and headers for the running kernel if
the module is missing. To create `/dev/video10` for one session:

```sh
sudo modprobe v4l2loopback devices=1 video_nr=10 card_label="Kinetic Virtual Camera" exclusive_caps=1
```

Then choose `/dev/video10` in Reaction Studio. Kinetic does not load the module
or change system configuration itself. The GUI reports STARTING, RUNNING,
STOPPED or ERROR and shows actionable startup failures. See the [Phase 3 guide](docs/phase3.md) for troubleshooting and the remaining manual consumer acceptance checks.

A camera serves one program at a time. To use the camera in OBS at the same
time, start the OBS Virtual Camera and run with `--camera /dev/video9` (or
whatever number `--list-cameras` shows for it).

## Tuning

`--preview` shows the numbers the options below compare against.

| Option | Default | What it does |
|---|---|---|
| `--pinch-on` / `--pinch-off` | 0.28 / 0.40 | Pinch distance (`pinchI`, `pinchM` in the preview) that presses / releases a button |
| `--sensitivity` | 1800 | Cursor speed |
| `--accel` | 1.5 | Cursor acceleration on fast moves |
| `--min-cutoff` / `--beta` | 1.5 / 5.0 | Smoothing: lower `--min-cutoff` = less jitter at rest, higher `--beta` = less lag on fast moves |
| `--cursor-preset` | balanced | `precision`, `balanced`, `responsive`, `raw` diagnostics, or `custom` |
| `--smoothing` | preset | `raw`, `one-euro`, `ema`, or `kalman`; overrides the preset |
| `--control-region` | full frame | Normalized `LEFT TOP RIGHT BOTTOM`, e.g. `0.2 0.1 0.8 0.9` |
| `--deadzone` | 0 | Ignore very small filtered movements, in frame-height units |
| `--max-hand-speed` | 3.0 | Bound landmark outliers, in frame-height units per second |
| `--prediction-ms` | 0 | Optional motion lead, capped by `--prediction-max-displacement` (default 0.04 frame units) |
| `--prediction-max-displacement` | 0.04 | Maximum added displacement when prediction is enabled |
| `--scroll-speed` | 2400 | Scroll speed |
| `--couch-below` / `--desk-above` | 0.48 / 0.55 | Your size in the frame (`body` in the preview) that switches to couch / back to desk |
| `--min-face` | 0.8 | Face visibility (`face`) a far-away body needs to count as a person |
| `--min-body` | 0.15 | Smaller detections are always ignored |
| `--pause-after` / `--lock-after` | 8 / 90 | Seconds away before media pauses / the screen locks (`0` = never lock) |

Cameras differ in field of view, so check `body` at your desk
and on your couch and set `--couch-below` / `--desk-above` between the two.

Cursor filters and movement bounds are configurable, but cursor feel still
needs acceptance with the user's hand and display setup. The benchmark report
includes a deterministic jitter-versus-step comparison; it does not claim to
measure physical interaction quality. Relative uinput movement remains the
default because it lets the Wayland compositor apply its own multi-monitor
pointer mapping without Kinetic guessing desktop coordinates.

## How it works

```
webcam ─► MediaPipe Hand Landmarker ─► gesture state machine ─► /dev/uinput mouse
      └─► MediaPipe Pose Landmarker ─► presence + desk/couch mode ─► playerctl, loginctl
```

| File | Role |
|---|---|
| `src/kinetic/__init__.py` | Main loop and command line |
| `src/kinetic/gestures.py` | Hand pose → mouse state machine |
| `src/kinetic/couch.py` | Body pose, desk/couch switching, couch gestures |
| `src/kinetic/presence.py` | Pause, lock and resume |
| `src/kinetic/vmouse.py` | Virtual mouse on `/dev/uinput` |
| `src/kinetic/filters.py` | One Euro filter |
| `src/kinetic/camera.py` | Finding and opening webcams |
| `src/kinetic/tracking.py` | Bounded MediaPipe hand-tracking backend |
| `src/kinetic/gesture_engine.py` | Per-hand gesture events and conflict resolution |
| `docs/gesture-engine.md` | Gesture lifecycle and current action limits |
| `src/kinetic/metrics.py` | Latency, process CPU and GPU device metrics |
| `src/kinetic/profiles.py` | XDG-persisted profile and module settings |
| `src/kinetic/events.py` | In-process event bus |
| `src/kinetic/actions.py` | Explicit allowlist of registered actions |
| `src/kinetic/lifecycle.py` | Best-effort ordered shutdown |
| `src/kinetic/app.py` | CLI orchestration and application lifecycle |
| `src/kinetic/media.py` | `playerctl`, `loginctl`, notifications |

## Tests

```sh
uv run pytest
```

## License

MIT
