"""One Euro filter: low jitter when the hand is still, low lag when it moves.

Casiez, Roussel, Vogel 2012. https://gery.casiez.net/1euro/
"""

import math
from collections.abc import Callable


def _alpha(cutoff: float, dt: float) -> float:
    tau = 1.0 / (2 * math.pi * cutoff)
    return 1.0 / (1.0 + tau / dt)


class OneEuro:
    def __init__(self, min_cutoff: float = 1.5, beta: float = 5.0, d_cutoff: float = 1.0):
        self.min_cutoff = min_cutoff
        self.beta = beta
        self.d_cutoff = d_cutoff
        self.reset()

    def reset(self) -> None:
        self.x_prev: float | None = None
        self.dx_prev = 0.0
        self.t_prev = 0.0

    def __call__(self, x: float, t: float) -> float:
        if self.x_prev is None:
            self.x_prev, self.t_prev = x, t
            return x
        dt = max(t - self.t_prev, 1e-3)
        dx = (x - self.x_prev) / dt
        dx_hat = self.dx_prev + _alpha(self.d_cutoff, dt) * (dx - self.dx_prev)
        cutoff = self.min_cutoff + self.beta * abs(dx_hat)
        x_hat = self.x_prev + _alpha(cutoff, dt) * (x - self.x_prev)
        self.x_prev, self.dx_prev, self.t_prev = x_hat, dx_hat, t
        return x_hat


class ExponentialMovingAverage:
    """Time-aware EMA whose cutoff is expressed in Hz."""

    def __init__(self, cutoff: float = 2.0):
        if cutoff <= 0:
            raise ValueError("cutoff must be positive")
        self.cutoff = cutoff
        self.reset()

    def reset(self) -> None:
        self.value: float | None = None
        self.t_prev: float | None = None

    def __call__(self, value: float, t: float) -> float:
        if self.value is None or self.t_prev is None:
            self.value, self.t_prev = value, t
            return value
        dt = max(0.0, t - self.t_prev)
        self.value += _alpha(self.cutoff, max(dt, 1e-3)) * (value - self.value)
        self.t_prev = t
        return self.value


class AdaptiveKalman:
    """Scalar random-walk Kalman filter with time-scaled process noise."""

    def __init__(self, process_noise: float = 1.0, measurement_noise: float = 0.01):
        if process_noise <= 0 or measurement_noise <= 0:
            raise ValueError("Kalman noise values must be positive")
        self.process_noise = process_noise
        self.measurement_noise = measurement_noise
        self.reset()

    def reset(self) -> None:
        self.value: float | None = None
        self.variance = 1.0
        self.t_prev: float | None = None

    def __call__(self, measurement: float, t: float) -> float:
        if self.value is None or self.t_prev is None:
            self.value, self.t_prev = measurement, t
            return measurement
        dt = max(1e-3, t - self.t_prev)
        self.variance += self.process_noise * dt
        gain = self.variance / (self.variance + self.measurement_noise)
        self.value += gain * (measurement - self.value)
        self.variance *= 1.0 - gain
        self.t_prev = t
        return self.value


FilterFactory = Callable[[], Callable[[float, float], float]]


def make_filter(algorithm: str, min_cutoff: float, beta: float) -> Callable[[float, float], float]:
    """Create one scalar coordinate filter for the selected diagnostic mode."""
    factories: dict[str, FilterFactory] = {
        "raw": lambda: _Identity(),
        "one-euro": lambda: OneEuro(min_cutoff, beta),
        "ema": lambda: ExponentialMovingAverage(max(min_cutoff, 0.1)),
        "kalman": AdaptiveKalman,
    }
    try:
        return factories[algorithm]()
    except KeyError as exc:
        raise ValueError(f"Unknown smoothing algorithm: {algorithm}") from exc


class _Identity:
    def reset(self) -> None:
        pass

    def __call__(self, value: float, _t: float) -> float:
        return value


class BoundedPredictor:
    """Constant-velocity position estimate capped by time and displacement."""

    def __init__(self, horizon_seconds: float = 0.0, max_displacement: float = 0.04):
        if horizon_seconds < 0 or max_displacement < 0:
            raise ValueError("prediction bounds must be non-negative")
        self.horizon_seconds = horizon_seconds
        self.max_displacement = max_displacement
        self.reset()

    def reset(self) -> None:
        self.previous: tuple[float, float, float] | None = None

    def __call__(self, x: float, y: float, t: float) -> tuple[float, float]:
        prior = self.previous
        self.previous = (x, y, t)
        if prior is None or self.horizon_seconds == 0:
            return x, y
        px, py, pt = prior
        dt = max(1e-3, t - pt)
        prediction_t = min(self.horizon_seconds, 0.05)
        dx = (x - px) / dt * prediction_t
        dy = (y - py) / dt * prediction_t
        distance = math.hypot(dx, dy)
        if distance > self.max_displacement > 0:
            scale = self.max_displacement / distance
            dx, dy = dx * scale, dy * scale
        elif self.max_displacement == 0:
            dx = dy = 0.0
        return x + dx, y + dy
