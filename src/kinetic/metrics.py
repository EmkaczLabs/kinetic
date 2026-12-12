"""Lightweight process and device resource measurements."""

from __future__ import annotations

import math
import os
import shutil
import subprocess
import threading


def process_cpu_ticks(stat_path: str = "/proc/self/stat") -> int | None:
    """Return process user+system CPU ticks, including its worker threads."""
    try:
        with open(stat_path) as stat_file:
            stat = stat_file.read()
        fields = stat[stat.rfind(")") + 2 :].split()
        return int(fields[11]) + int(fields[12])
    except (OSError, ValueError, IndexError):
        return None


def process_cpu_percent(previous: int | None, current: int | None, elapsed: float) -> float | None:
    """Return process CPU use as a percentage of one logical CPU core."""
    if previous is None or current is None or elapsed <= 0:
        return None
    return max(0.0, (current - previous) / elapsed / os.sysconf("SC_CLK_TCK") * 100)


def percentile(values: list[float], quantile: float) -> float:
    """Return the nearest-rank percentile, with the highest rank at p99 for small samples."""
    if not values:
        return 0.0
    if not 0 <= quantile <= 1:
        raise ValueError("quantile must be between 0 and 1")
    ordered = sorted(values)
    rank = max(1, math.ceil(quantile * len(ordered)))
    return ordered[min(rank - 1, len(ordered) - 1)]


def parse_nvidia_smi_utilization(output: str, returncode: int = 0) -> float | None:
    """Parse the first device's GPU-utilization percentage from nvidia-smi output."""
    if returncode != 0:
        return None
    for line in output.splitlines():
        value = line.strip()
        if value.isdigit():
            return float(value)
    return None


class GpuUtilizationSampler:
    """Poll nvidia-smi off the application thread; values are device-wide."""

    def __init__(self):
        self._command = shutil.which("nvidia-smi")
        self._stop = threading.Event()
        self._lock = threading.Lock()
        self._value: float | None = None
        self._thread: threading.Thread | None = None
        if self._command:
            self._thread = threading.Thread(target=self._run, name="kinetic-gpu-metrics", daemon=True)
            self._thread.start()

    @property
    def utilization_percent(self) -> float | None:
        with self._lock:
            return self._value

    def _run(self) -> None:
        assert self._command is not None
        while not self._stop.is_set():
            value = None
            try:
                result = subprocess.run(
                    [self._command, "--query-gpu=utilization.gpu", "--format=csv,noheader,nounits"],
                    capture_output=True,
                    text=True,
                    timeout=1.0,
                    check=False,
                )
                value = parse_nvidia_smi_utilization(result.stdout, result.returncode)
            except (OSError, subprocess.TimeoutExpired, IndexError):
                pass
            with self._lock:
                self._value = value
            self._stop.wait(1.0)

    def close(self) -> None:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=1.5)
