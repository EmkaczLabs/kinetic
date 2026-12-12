# Tracking performance baseline

## Hardware and supported camera modes

Measurements were collected on the available Logitech HD Pro Webcam C920 at
`/dev/video0`. `v4l2-ctl --list-formats-ext` reports MJPEG at 640×480/30 and
1280×720/30; it does not advertise 60 FPS. YUYV is advertised at 640×480/30 and
1280×720/10. No unsupported 60 FPS mode was requested.

The camera was in auto exposure with dynamic frame rate enabled. The reported
exposure was 666 (about 66.6 ms), and the observed capture rate in this room was
about 15 FPS even when the driver reported the requested 30 FPS mode. These
results describe the current lighting and camera settings; they do not establish
the camera's maximum rate under brighter conditions.

## Original synchronous loop

The baseline used the original application at commit `3d8e57c`, forced desk
mode, presence disabled, dry-run mouse, requested 1280×720/30, with 3 seconds
warm-up and a 21 second sample (317 frames). It retained the original behavior
of running hand inference every frame and pose inference every fifth frame.

| Metric | Baseline |
|---|---:|
| Hand inference rate | 14.80 FPS |
| Pose inference rate | 2.94 FPS |
| Capture wait p50 / p95 / p99 | 56.59 / 59.65 / 60.06 ms |
| Combined inference p50 / p95 / p99 | 8.35 / 17.77 / 18.71 ms |
| Full loop p50 / p95 / p99 | 67.40 / 76.21 / 76.91 ms |
| Failed reads | 0 |

The original program initialized and ran pose inference even in forced desk mode
with presence disabled. Frame age and dropped-frame counts were not available
from that synchronous OpenCV loop. Physical motion-to-screen latency was not
measured.

## Latest-frame capture build

The current build was run for 25 seconds at 1280×720/30 in forced desk mode,
presence disabled, and dry-run. Pose inference was skipped. After warm-up, it
reported about 15.0 capture FPS and 15.0 hand inferences/s, with no dropped
frames in this run. Across its two-second reporting windows, p95 application
queue residence ranged from 0.1 to 0.4 ms; p95 inference ranged from 8.3 to
16.2 ms; p95 processing ranged from 10.1 to 17.0 ms. The dry-run
`read_to_mouse_call_ms_p95` ranged from 10.2 to 17.1 ms. That last value ends at
a no-op `NullMouse` method call; it is not a measurement of uinput submission.

The capture worker keeps the newest frame and does not build an application
queue, but the camera itself delivered only about 15 FPS in this lighting. The
current run therefore does not demonstrate a 30 FPS hand-tracking result. The
queue-residence metric starts when `VideoCapture.read()` returns; sensor and
driver buffering are not visible through this timestamp. It is not physical
frame age.

MediaPipe logged its CPU XNNPACK delegate. A short resource sample showed
process CPU around 15–17% of one logical core. `nvidia-smi` reported 26–29%
device-wide GPU utilization during that sample, which cannot be attributed to
Kinetic. Physical motion-to-screen and actual uinput timing have not been
measured.

## MediaPipe backend comparison

The installed MediaPipe 1.1.1 Hand Landmarker runtime accepted CPU and GPU
delegates and VIDEO and LIVE_STREAM modes. The GPU delegate initialized EGL
1.5 / OpenGL ES 3.2 on the RTX 3070. A live benchmark captured 24 camera frames
before testing 120 VIDEO calls and 60 paced LIVE_STREAM submissions at the
camera's observed 15 FPS. These are short local comparisons, not a sustained
benchmark or a physical cursor-latency measurement.

| Backend | Calls / callbacks | Throughput | Inference or submit-to-callback p50 / p95 / p99 |
|---|---:|---:|---:|
| CPU VIDEO | 120 | 94.9 calls/s | 8.08 / 10.20 / 10.47 ms |
| CPU LIVE_STREAM | 60 / 60 | 14.7 callbacks/s | 8.20 / 9.39 / 9.59 ms |
| GPU VIDEO | 120 | 205.8 calls/s | 3.01 / 4.05 / 4.52 ms |
| GPU LIVE_STREAM | 60 / 60 | 14.1 callbacks/s | 3.74 / 9.68 / 10.08 ms |

The VIDEO throughput numbers are isolated model-call rates on this captured
frame set; the real camera remained the end-to-end limit at about 15 FPS. In
paced LIVE_STREAM testing each submission returned a callback and no results
were dropped. An 8-second integrated dry-run showed the application processing
at the camera rate with zero unreturned requests. CPU and GPU LIVE_STREAM
callback p95 varied between reporting windows, so the isolated table should not
be read as a full-app latency guarantee.

GPU initialization and inference succeeded, but TensorFlow Lite emitted the
warning “Tensors are designed for single writes. Multiple writes to a Tensor
instance are not supported and may lead to undefined behavior due to lack of
synchronization.” This warning remains unexplained. GPU is explicitly opt-in;
CPU is the default and recommended choice until the warning can be resolved or
shown to be benign for this installed runtime. Device-wide GPU utilization does
not identify Kinetic's share. Forced desk mode with presence disabled skips pose
model initialization and inference.

## V4L2 capture-only trials

## V4L2 capture-only trials

These runs streamed to `/dev/null` without MediaPipe inference:

| Mode | Frames | `v4l2-ctl` reported rate | Notes |
|---|---:|---:|---|
| MJPEG 640×480, requested 30 | 300 | varied about 9–15 FPS while warming | One capture-only run |
| MJPEG 1280×720, requested 30 | 90 | reached about 15.5 FPS | One capture-only run |
| YUYV 640×480, requested 30 | 60 | about 15.0 FPS | One capture-only run |
| YUYV 1280×720, requested 10 | 30 | reached about 9.1 FPS | Advertised maximum is 10 |

The reported frame rate changed while the camera adjusted exposure. Repeat these
trials with stable lighting before making a format or resolution choice.

## Cursor-filter synthetic comparison

To compare filters without claiming hand hardware quality, a deterministic
single-coordinate sequence was sampled at 60 Hz. The stationary segment used
alternating ±0.002 frame-height noise around 0.5 for 120 samples. The step
segment held 0.5 for 30 samples, then moved to 0.7; response time is the first
sample reaching 0.68 (90% of the step). Results use each filter's default
parameters except EMA, which uses the `responsive` preset's 8 Hz cutoff.

| Filter | Stationary jitter RMS | Time to 90% step |
|---|---:|---:|
| Raw | 0.002000 | 0 ms |
| One Euro (1.5 Hz, beta 5) | 0.000344 | 50 ms |
| EMA (8 Hz) | 0.000617 | 50 ms |
| Adaptive Kalman (q=1, r=0.01) | 0.001105 | 16.7 ms |

This synthetic comparison shows the expected tradeoff: One Euro suppresses the
chosen stationary jitter most, while the Kalman configuration responds fastest
and leaves more jitter. It does not evaluate landmark noise distributions,
cursor acceleration on a Wayland compositor, user preference, or physical
motion-to-screen latency. The raw preset is intended for diagnostics.

Movement stays relative through the existing uinput mouse. Absolute mapping
would require an explicit virtual-device coordinate range and a reliable
desktop multi-monitor layout; Kinetic does not have that display integration.
Keeping relative events avoids guessing those coordinates and lets Wayland
handle monitor mapping. The normalized control region clamps the hand input
range while retaining this relative output. Fist clutch and reanchor-on-loss
remain available. Prediction is disabled by default and bounded when enabled.

## Reproducing the checks

List advertised modes:

```sh
uv run kinetic --camera /dev/video0 --list-camera-modes
```

Run the application with visible diagnostics but no desktop input:

```sh
uv run kinetic --camera /dev/video0 --mode desk --no-presence --dry-run \
  --width 1280 --height 720 --fps 30 --metrics
```

Compare hand backends using the same camera and lighting:

```sh
uv run kinetic --camera /dev/video0 --mode desk --no-presence --dry-run --metrics \
  --inference-mode video --hand-delegate cpu
uv run kinetic --camera /dev/video0 --mode desk --no-presence --dry-run --metrics \
  --inference-mode live --hand-delegate cpu
```

To repeat the experimental GPU comparison, append `--hand-delegate gpu` to
those commands and watch for the unresolved TensorFlow Lite synchronization
warning above.

Stop it with `Ctrl+C`. `--metrics` reports measured capture/inference rates,
queue residence, inference and processing percentiles, skipped frames, process
CPU and device-wide NVIDIA GPU utilization when available.

Capture-only mode trials (choose only modes shown by `--list-camera-modes`):

```sh
v4l2-ctl -d /dev/video0 --set-fmt-video=width=640,height=480,pixelformat=MJPG \
  --set-parm=30 --stream-mmap --stream-count=300 --stream-to=/dev/null
v4l2-ctl -d /dev/video0 --set-fmt-video=width=1280,height=720,pixelformat=MJPG \
  --set-parm=30 --stream-mmap --stream-count=300 --stream-to=/dev/null
v4l2-ctl -d /dev/video0 --set-fmt-video=width=640,height=480,pixelformat=YUYV \
  --set-parm=30 --stream-mmap --stream-count=300 --stream-to=/dev/null
```

Do not treat the requested FPS or `VideoCapture.get()` value as the measured
capture rate. Compare actual negotiated settings with the `capture_fps` metric.
