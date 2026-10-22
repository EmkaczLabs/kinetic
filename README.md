# gesture-mouse

Control the computer with hand gestures from a webcam. MediaPipe finds your
hand and body, and a virtual mouse on `/dev/uinput` sends the events, so it
works on Wayland (KDE Plasma) as well as X11.

It has two modes and switches between them by your distance from the camera:

- **desk**: hand gestures drive the mouse.
- **couch**: the cursor is off; big gestures control media.

**Presence** runs in both modes. Leave the camera view and playing media
pauses after 8 s; after 90 s the screen locks. Come back and the media you
were playing resumes (after you unlock, if it locked).

## Desk gestures

| Gesture | Action |
|---|---|
| Open hand, move it | Move the cursor (palm centre drives it) |
| Thumb + index pinch | Left button (hold the pinch to drag) |
| Thumb + middle pinch | Right button |
| Index + middle up, move up/down | Scroll |
| Fist | Clutch: cursor stops, move the hand back to the centre |
| Fist held for 2 s | Toggle gesture control on/off |

## Couch gestures

| Gesture | Action |
|---|---|
| Raise one hand high above your head, hold still ~0.7 s | Play / pause |
| Swipe a raised hand right | Seek +10 s |
| Swipe a raised hand left | Seek -10 s |

From across the room a hand is too small to tell open from closed, so couch
gestures use only the body model. Lower the hand before the next play/pause.
Media control uses `playerctl`, so it works with any MPRIS player (browsers,
mpv, VLC, Spotify).

## Run

```sh
uv run gesture-mouse --preview   # with a debug window
uv run gesture-mouse             # headless
uv run gesture-mouse --dry-run --preview   # detect only, no mouse events or actions
uv run gesture-mouse --mode desk # force a mode (auto, desk, couch)
uv run gesture-mouse --no-presence
```

The models (~14 MB) download to `models/` on first start.

The camera serves one program at a time. Close OBS first, or start the OBS
Virtual Camera and run with `--camera /dev/video9`.

Default camera is the Insta360 Link 2C Pro by its stable `/dev/v4l/by-id` path.
Use `--camera /dev/videoN` (or an index) for another camera.

## Tuning

The `--preview` window shows the pinch ratios and which fingers are up
(`index middle ring pinky`). Use it to tune:

- `--pinch-on` / `--pinch-off`: pinch ratio that presses / releases a button.
- `--sensitivity`, `--accel`: cursor speed and acceleration.
- `--min-cutoff`, `--beta`: One Euro filter. Lower `--min-cutoff` = less
  jitter at rest; higher `--beta` = less lag on fast moves.
- `--scroll-speed`.
- `--couch-below` / `--desk-above`: the `body` value in the preview is your
  size in the frame. Under `--couch-below` switches to couch, over
  `--desk-above` back to desk. Bodies smaller than `--desk-above` count
  as a person only with a visible face (`face` in the preview at least
  `--min-face`), which filters out pillows and furniture. Anything under
  `--min-body` is always ignored.
- `--pause-after`, `--lock-after` (seconds; `--lock-after 0` never locks).

## Tests

```sh
uv run pytest
```
