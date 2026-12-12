"""Latest-only frame fan-out for consumers of one physical camera stream."""

from __future__ import annotations

import threading
import time
from typing import Self

from .camera import CapturedFrame


class FrameStream:
    """Distribute immutable captured frames without owning or opening a camera."""

    def __init__(self) -> None:
        self._condition = threading.Condition()
        self._latest: CapturedFrame | None = None
        self._closed = False
        self._subscriptions: set[FrameSubscription] = set()

    @property
    def subscriber_count(self) -> int:
        with self._condition:
            return len(self._subscriptions)

    def publish(self, frame: CapturedFrame) -> None:
        with self._condition:
            if self._closed:
                raise RuntimeError("Frame stream is closed")
            if self._latest is not None and frame.sequence <= self._latest.sequence:
                raise ValueError("Frame sequence must increase monotonically")
            if frame.image.flags.writeable:
                frame.image.setflags(write=False)
            self._latest = frame
            self._condition.notify_all()

    def subscribe(self) -> FrameSubscription:
        with self._condition:
            if self._closed:
                raise RuntimeError("Frame stream is closed")
            subscription = FrameSubscription(self)
            if self._latest is not None:
                subscription._sequence = self._latest.sequence - 1
            self._subscriptions.add(subscription)
            return subscription

    def _read(self, subscription: FrameSubscription, timeout: float) -> CapturedFrame:
        deadline = time.monotonic() + timeout
        with self._condition:
            while not subscription._closed and not self._closed:
                if self._latest is not None and self._latest.sequence > subscription._sequence:
                    subscription.replaced_frames += max(
                        0, self._latest.sequence - subscription._sequence - 1
                    )
                    subscription._sequence = self._latest.sequence
                    return self._latest
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    raise TimeoutError("Timed out waiting for a shared frame")
                self._condition.wait(remaining)
        raise RuntimeError("Frame subscription is closed")

    def _unsubscribe(self, subscription: FrameSubscription) -> None:
        with self._condition:
            subscription._closed = True
            self._subscriptions.discard(subscription)
            self._condition.notify_all()

    def close(self) -> None:
        with self._condition:
            self._closed = True
            for subscription in self._subscriptions:
                subscription._closed = True
            self._subscriptions.clear()
            self._condition.notify_all()


class FrameSubscription:
    """Independent latest-frame cursor with explicit close and drop accounting."""

    def __init__(self, stream: FrameStream) -> None:
        self._stream = stream
        self._sequence = 0
        self._closed = False
        self.replaced_frames = 0

    def read(self, timeout: float = 2.0) -> CapturedFrame:
        if timeout < 0:
            raise ValueError("timeout must be non-negative")
        return self._stream._read(self, timeout)

    def close(self) -> None:
        self._stream._unsubscribe(self)

    def __enter__(self) -> Self:
        return self

    def __exit__(self, *_exc: object) -> None:
        self.close()
