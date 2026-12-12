# Gesture recognition engine

`kinetic.gesture_engine` converts per-hand confidence measurements into a
bounded lifecycle: `start`, `update`, `end`, and `trigger`. Rules set their own
activation and release thresholds, minimum stable hold, cooldown, and priority.
Only the highest priority active gesture wins for a hand; hands have independent
state keyed by handedness.

The built-in pose classifier recognizes open palm, fist, index and middle
pinches, peace sign, pointing, middle finger, and thumbs up/down. Directional
swipes use a short per-hand palm history and require minimum displacement and
speed. Tracking loss emits `end` for any active gesture and clears temporal
state. The existing controller still maps open-hand movement, pinch buttons,
two-finger scroll, and fist clutch to desktop input. The new generic gesture
events are the extension point for later action bindings; the additional
gesture names do not yet execute desktop actions.

`MediaPipeHandBackend` requests up to two hands and carries both landmark sets
and handedness in each result. The application currently uses the primary hand
for cursor control and feeds each detected hand independently through the
recognizer. Pinch activation requires a stable 50 ms hold, release uses the
existing hysteresis threshold, and an activation cooldown prevents rapid
repeated presses. Tracking loss and application shutdown release held mouse
buttons.

Run the deterministic lifecycle, conflict, dual-hand, swipe, pinch-safety, and
release tests with:

```sh
uv run pytest tests/test_gesture_engine.py tests/test_gestures.py tests/test_tracking.py
```
