# Shared frames, reactions and virtual camera

## Phase 1 architecture

The physical webcam remains owned by `LatestFrameCamera`. The app publishes
its immutable, monotonically sequenced `CapturedFrame` snapshots to
`FrameStream`. Each consumer obtains an independent `FrameSubscription` cursor;
slow consumers receive the newest snapshot and can count replaced frames rather
than building a backlog. Subscriptions do not own a camera and cannot reopen
one. The CLI currently routes its main processing loop through this stream;
future consumers can subscribe to the same stream.

The `kinetic.reactions` module defines contracts for gesture rules, transparent
PNG and animated GIF/video assets, face anchors, zoom, optional sound,
compositing and a virtual-camera sink. A reaction consumer receives a
`ReactionInput` containing the already captured frame and signals. A compositor
can produce an output frame for an optional v4l2loopback writer. The writer
interface owns only the virtual output device.

These are architecture contracts, not shipped reaction features. This Phase 1
build does not decode overlay media, composite effects, play reaction sounds,
open v4l2loopback, or provide a virtual camera. Those modules remain disabled
in profile configuration until implemented and verified.

## Next phase flow

```text
LatestFrameCamera → FrameStream → hand/face/body tracking
                             ├→ preview
                             └→ reaction consumer → compositor → optional sound
                                                                  └→ v4l2loopback sink
```

A future implementation should add asset validation and timing, face-anchor
coordinate transforms, trigger cooldowns, output format negotiation, clean
sink shutdown, and integration tests that assert exactly one physical camera
open while preview, tracking and reactions consume frames.
