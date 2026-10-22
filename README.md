# gesture-mouse

Control the mouse with hand gestures from a webcam. MediaPipe Hand Landmarker
finds the hand, and a virtual mouse on `/dev/uinput` sends the events, so it
works on Wayland (KDE Plasma) as well as X11.

## Gestures

| Gesture | Action |
|---|---|
| Open hand, move it | Move the cursor (palm centre drives it) |
| Thumb + index pinch | Left button (hold the pinch to drag) |
| Thumb + middle pinch | Right button |
| Index + middle up, move up/down | Scroll |
| Fist | Clutch: cursor stops, move the hand back to the centre |
| Fist held for 2 s | Toggle gesture control on/off |

## Run

```sh
uv run gesture-mouse --preview   # with a debug window
uv run gesture-mouse             # headless
uv run gesture-mouse --dry-run --preview   # detect only, no mouse events
```

The hand model (~8 MB) downloads to `models/` on first start.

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

## Tests

```sh
uv run pytest
```
