# Optional face and body tracking

Face Landmarker and Pose Landmarker run in the auxiliary worker on copied
latest frames. Their rates are independent (`--face-fps` and `--body-fps`);
the worker replaces queued frames rather than building a backlog. Hand
inference remains on its own backend. Pose remains enabled when presence or
automatic desk/couch mode needs it. In forced desk mode with presence disabled,
pose inference stays off unless another option explicitly requires it.

Enable face tracking with:

```sh
uv run kinetic --mode desk --no-presence --face-tracking --dry-run --metrics --preview
```

The first run downloads Google's Face Landmarker task model into the ignored
local `models/` directory. The model outputs landmarks, blendshape values, and
a facial transformation matrix. Kinetic derives eye openness, mouth openness,
smile blendshape strength, wink flags, eyebrow raise, head pitch/yaw, and
temporal nod/shake heuristics. Smile and other blendshape values are observable
facial measurements, not reliable emotional inference.

The experimental laughter score combines jaw-open and smile blendshape values
with temporal nose movement and expression change. It is an unvalidated signal
for future reaction rules, not a claim that a person is laughing. Microphone
input is not implemented; a later local audio interface can contribute
independent evidence without being required by face tracking.

Pose and face inference run on a background latest-frame worker. With both
enabled in an 8-second C920 dry-run (`--mode auto --no-presence --dry-run
--face-tracking --body-fps 3 --face-fps 3`), the camera and hand tracker stayed
at about 15 FPS with no dropped camera frames or unreturned hand callbacks.
That sample's hand inference p95 ranged from 9.4 to 13.6 ms, pose p95 from 9.2
to 12.4 ms, face p95 from 1.4 to 1.9 ms, and process CPU from 31.5 to 33.9% of
one core. This is a short measurement in current lighting, not a sustained
performance guarantee. No emotional or expression classifier has been
validated on a human acceptance set.
