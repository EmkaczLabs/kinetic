# Phase 3: Reaction Studio and virtual camera

## Current local workflow

Run the app with `uv run kinetic --gui`, then open **Reaction Studio**. Presets
are disabled on first use. Select a laughter mode, enable only the rules you
want, and use **Test** before relying on a trigger. The emergency button clears
active compositor layers and makes the runtime send the clean camera frame.
The app requests a global shortcut through the XDG GlobalShortcuts portal when
it starts; the desktop may ask to bind `Ctrl+Alt+Shift+K`. The portal status is
shown in Reaction Studio. A denied or missing portal leaves the in-app emergency
button available.

The laughter choices are:

- **Camera Only** uses the local face model and temporal facial signals.
- **Audio Only** uses the optional local MediaPipe/YAMNet classifier.
- **Camera + Audio** emits a camera-qualified visual reaction immediately;
  it does not wait for microphone inference.

The microphone checkbox is off by default. Audio is handled through a shared
PipeWire/PulseAudio PortAudio input stream and is not saved. Install the optional
capture dependency with `uv sync --extra audio`. Selecting a microphone mode
does not download the classifier until microphone analysis is enabled. The first
opt-in downloads the versioned model into `$XDG_DATA_HOME/kinetic/models/` (or
`~/.local/share/kinetic/models/`). Laughter classification is experimental and
has not been validated against a human evaluation set.

Assets are copied under `$XDG_DATA_HOME/kinetic/assets/`; rules are persisted
under `$XDG_CONFIG_HOME/kinetic/reactions.json`. Profiles include Desktop,
Camera Only, and Combined modes; migration adds new built-ins without replacing
custom profile settings. Reactions start disabled. The bundled reaction cards are
original and generated locally. Decoded animation/image RAM is capped at 256 MiB;
the GPU resource cache has a separate 128 MiB cap. Decodes run on a bounded
worker queue, and both caches use byte-counted LRU eviction. The current studio
supports folder import, thumbnail display, favorites, deletion, rule enablement,
manual test and activation-threshold adjustment. The effect inspector edits the
anchor, scale, opacity, rotation and duration. Enable placement editing to drag
the selected effect on the preview and use its corner handle to resize it. The
studio also shows a bounded event timeline, live facial blendshape/expression
scores for calibration, and a layer-order control. Scores are signals and are
not emotion labels.

## Arch and CachyOS virtual-camera setup

Check that the kernel module matches the running kernel. Arch provides
`v4l2loopback-dkms`; install the header package for the kernel you booted. For
the standard CachyOS kernel, that is commonly:

```sh
sudo pacman -S v4l2loopback-dkms linux-cachyos-headers
```

Other kernel flavors need their corresponding `*-headers` package. This machine
already has `v4l2loopback-dkms 0.15.4-2` installed for kernel
`7.3.7-2-cachyos`; no package installation is needed here.

To create a temporary Kinetic device at `/dev/video10`:

```sh
sudo modprobe v4l2loopback devices=1 video_nr=10 card_label="Kinetic Virtual Camera" exclusive_caps=1
```

Check that `/dev/video10` is unused first. Select that node in Reaction Studio.
Kinetic requires the system `ffmpeg` executable and writes 1280×720 YU12
(FFmpeg `yuv420p`) at 30 FPS independently of physical capture. The FFmpeg
V4L2 muxer is used because OpenCV's V4L2 backend supports camera capture but
does not provide a V4L2 `VideoWriter` in the packaged build. Kinetic reports
STARTING, RUNNING, STOPPED or ERROR, along with output writes,
unique/repeated frames, frame age and dropped writes. At a slower camera rate it
repeats the newest captured image. Device discovery filters the virtual output
from the physical-camera auto-selection list. Kinetic does not install/load
kernel modules or write system configuration.

Startup errors appear in Reaction Studio and include actionable device,
permission or format guidance. Detailed FFmpeg and thread failures are logged to
the terminal. The selected device node must be writable by the user. On Arch
and CachyOS, membership in the `video` group normally provides access, followed
by a new login session.

Useful diagnostics:

```sh
lsmod | rg v4l2loopback
v4l2-ctl --list-devices
v4l2-ctl -d /dev/video10 --all
```

## Verification snapshot

Automated checks currently cover expression modes and timing, bounded audio
capture/classification queues, rule scheduling, asset decoding/cache budgets,
compositor layers and emergency cancellation, the independent output writer,
and the laughter → random demo asset → composite → automatic expiry path. The
CPU compositor microbenchmark on an Intel i7-11700KF / RTX 3070 measured 720p
raw compose p95 below the timer resolution, one static 320×220 overlay p95
0.95 ms, and six simultaneous overlays p95 4.48 ms over 120 iterations. An
OpenCL `addWeighted` plus GPU-to-CPU download microbenchmark measured p95
0.84 ms. These are isolated component timings, not end-to-end loopback output
measurements, so CPU remains the selected compositor for now.

The actual KDE Plasma Wayland GUI launched on the C920 and negotiated
1280×720 MJPEG at 30 FPS. I reviewed actual application screenshots at 1280×820
and 960×640, then refined the minimum-width layout, reaction control styling,
and effect inspector sizing. The final reviewed captures are
`/tmp/kinetic-reaction-studio-phase3-final.png` (1280×820) and
`/tmp/kinetic-reaction-studio-phase3-final-small.png` (960×640). The preview
and controls fit horizontally at minimum width; the sidebar scrolls vertically.
A v4l2loopback node was unavailable during that GUI screenshot review. OBS,
Discord and Chromium consumer compatibility were not established by that run.
Do not treat automated output-writer tests as hardware acceptance.

On 2026-12-16, the actual CachyOS host had `v4l2loopback` loaded and
`/dev/video10` advertised YU12 1280×720 at 30 FPS with `exclusive_caps=1`.
Kinetic's FFmpeg-backed writer then delivered a live stream that a separate
FFmpeg V4L2 capture read successfully for 8 frames. This verifies Kinetic's
device frame delivery and clean shutdown. The user's prior Discord check used
an FFmpeg test pattern. Discord discovery and rendering of Kinetic's own output
remain open until the user verifies them manually.

The Performance Lab reports command/event/asset-load queue depths alongside
event-loop delay, preview age, CPU/GPU, RAM/VRAM, inference and virtual-camera
output. The Combined profile runs hands, body, face, reaction and virtual-camera
modules while keeping desktop input disabled until the user explicitly enables it.

A live two-minute KDE Wayland Combined-profile retest after the latest-frame
mailbox and hidden-preview fixes measured, after the first ten seconds of startup:
capture 14.98–15.04 FPS, tracking 14.84–15.22 FPS, compositor 30 FPS, Qt event
loop p95 0.49–0.60 ms and p99 0.76–0.86 ms, preview-age p95 13.0–15.9 ms, RSS
610.8–618.0 MiB, VRAM 789–799 MiB, command/event queue depth 0. The first three
seconds had a startup p99 peak of 153.9 ms. Telemetry is in
`/tmp/kinetic-sustain-2m-final.csv`. The prior run reproduced an unbounded Qt
queued-frame backlog (RSS exceeded 5 GiB); current raw, processed and tracking
input frames use one-slot mailboxes, and inactive preview pages no longer reload
or repaint images.

The 15-minute KDE Plasma Wayland run completed with the C920, Combined profile,
hands/body/face/reaction modules, and preview enabled. Across 901 one-second
samples, capture/tracking averaged 15.03 FPS (14.98–15.10 / 14.83–15.35), the
compositor held 30 FPS, event-loop p95 was 0.47–0.63 ms and p99 0.73–0.91 ms
after the first ten seconds, preview-age p95 was 13.0–16.3 ms, RSS was
609.6–623.3 MiB, VRAM 731–795 MiB, CPU 43.0–47.0% of one logical core, GPU
utilization 13–39%, and command/event/asset queues remained at zero. The first
three seconds included a startup event-loop p99 spike to 128.4 ms. Full telemetry
is `/tmp/kinetic-sustain-15m-final.csv`. The v4l2loopback device was not active,
so these measurements cover tracking, preview and compositor cadence, not real
virtual-camera output.

## Still-open acceptance

- Approve and run the module command above, then measure actual 1280×720/30
  output and clean-output behavior through the v4l2loopback node.
- Run the end-to-end laugh → random meme → visible effect → virtual-camera
  consumer → automatic expiry scenario on the desktop.
- Test OBS Studio, Discord desktop, and a Chromium browser camera consumer.
- Manually verify drag/resize editor behavior and typography/spacing on the
  user's full desktop layout after the screenshot-based visual refinement.
- Repeat the sustained run with v4l2loopback output enabled and measure device
  delivery and latency drift; the tracking/preview/reaction 15-minute run above
  completed without a virtual-camera device.
- Exercise the portal shortcut and microphone capture while Discord is using
  audio; record whether the portal grants the shortcut and PipeWire shares the
  microphone without exclusive access.
- Keep physical cursor feel, multi-monitor desktop usability, laughter accuracy,
  and all other hardware-dependent acceptance open until a person verifies
  them.
