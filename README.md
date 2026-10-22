# gesture-mouse

**Control your Linux desktop with your hands and a plain webcam, on Wayland.**

Move the cursor with your palm, click with a pinch, scroll with two fingers.
Walk away and your video pauses; come back and it plays again. Sit back on the
couch and raise a hand to pause the movie.

No special hardware: any webcam works. Everything runs locally on the CPU with
Google's MediaPipe models.

## Why this one

Most webcam gesture projects move the mouse with `pyautogui` or `xdotool`.
Those only work on X11, so on a modern Wayland desktop (KDE Plasma, GNOME)
the cursor does not move at all.

gesture-mouse creates a **real virtual mouse through `/dev/uinput`**, the same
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
git clone <this repo> && cd gesture-mouse
uv run gesture-mouse --preview
```

The first start downloads the MediaPipe models (~14 MB) to `models/`.

| Command | What it does |
|---|---|
| `uv run gesture-mouse` | Run without a window |
| `uv run gesture-mouse --preview` | Show the camera with a debug overlay |
| `uv run gesture-mouse --dry-run --preview` | Detect only: no mouse events, no media actions |
| `uv run gesture-mouse --mode desk` | Force a mode: `auto` (default), `desk` or `couch` |
| `uv run gesture-mouse --no-presence` | Do not pause media or lock when you leave |

Press `q` or `Esc` in the preview window, or `Ctrl+C` in the terminal, to quit.

## Choosing a camera

By default gesture-mouse uses the first real webcam and skips virtual ones
(OBS Virtual Camera, DroidCam and other v4l2loopback devices). To see what
you have:

```sh
uv run gesture-mouse --list-cameras
```

```
/dev/video0    virtual  Loopback video device
/dev/video1    webcam   Insta360 Link 2C Pro: Insta360

Stable names (survive replugging):
  /dev/v4l/by-id/usb-Insta360_Insta360_Link_2C_Pro-video-index0
```

Then pick one with `--camera`:

```sh
uv run gesture-mouse --camera /dev/video1
uv run gesture-mouse --camera /dev/v4l/by-id/usb-Insta360_Insta360_Link_2C_Pro-video-index0
```

The `/dev/v4l/by-id/...` path is best: `/dev/videoN` numbers can change when
you replug the camera.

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
| `--scroll-speed` | 2400 | Scroll speed |
| `--couch-below` / `--desk-above` | 0.48 / 0.55 | Your size in the frame (`body` in the preview) that switches to couch / back to desk |
| `--min-face` | 0.8 | Face visibility (`face`) a far-away body needs to count as a person |
| `--min-body` | 0.15 | Smaller detections are always ignored |
| `--pause-after` / `--lock-after` | 8 / 90 | Seconds away before media pauses / the screen locks (`0` = never lock) |

Cameras differ in field of view, so check `body` at your desk
and on your couch and set `--couch-below` / `--desk-above` between the two.

## How it works

```
webcam ─► MediaPipe Hand Landmarker ─► gesture state machine ─► /dev/uinput mouse
      └─► MediaPipe Pose Landmarker ─► presence + desk/couch mode ─► playerctl, loginctl
```

| File | Role |
|---|---|
| `src/gesture_mouse/__init__.py` | Main loop and command line |
| `src/gesture_mouse/gestures.py` | Hand pose → mouse state machine |
| `src/gesture_mouse/couch.py` | Body pose, desk/couch switching, couch gestures |
| `src/gesture_mouse/presence.py` | Pause, lock and resume |
| `src/gesture_mouse/vmouse.py` | Virtual mouse on `/dev/uinput` |
| `src/gesture_mouse/filters.py` | One Euro filter |
| `src/gesture_mouse/camera.py` | Finding and opening webcams |
| `src/gesture_mouse/media.py` | `playerctl`, `loginctl`, notifications |

## Tests

```sh
uv run pytest
```

## License

MIT
