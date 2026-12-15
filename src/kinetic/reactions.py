"""Contracts for future shared-stream reactions and virtual camera output.

This module defines extension points only. It does not decode overlay media,
compose frames, play sounds or open a v4l2loopback device.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Literal, Protocol

import numpy as np

from .camera import CapturedFrame

AssetKind = Literal["png", "gif", "webp", "video"]
ReactionSource = Literal["gesture", "expression", "body", "audio", "manual", "shortcut"]
ReactionPhase = Literal["start", "update", "end", "manual"]


@dataclass(frozen=True)
class ReactionEvent:
    """Immutable typed signal delivered from tracking to the reaction scheduler."""

    name: str
    source: ReactionSource
    phase: ReactionPhase
    timestamp: float
    confidence: float = 1.0
    metadata: tuple[tuple[str, str], ...] = ()

    def __post_init__(self) -> None:
        if not self.name:
            raise ValueError("reaction events require a name")
        if self.timestamp < 0:
            raise ValueError("reaction event timestamps cannot be negative")
        if not 0 <= self.confidence <= 1:
            raise ValueError("reaction confidence must be between 0 and 1")


@dataclass(frozen=True)
class OverlayAsset:
    path: Path
    kind: AssetKind
    face_anchor: str | None = None


@dataclass(frozen=True)
class ReactionRule:
    gesture: str
    asset: OverlayAsset
    zoom: float = 1.0
    sound: Path | None = None

    def __post_init__(self) -> None:
        if not self.gesture:
            raise ValueError("Reaction rules require a gesture name")
        if not 0.1 <= self.zoom <= 8.0:
            raise ValueError("Reaction zoom must be between 0.1 and 8.0")


@dataclass(frozen=True)
class FaceAnchor:
    name: str
    x: float
    y: float


@dataclass(frozen=True)
class ReactionInput:
    frame: CapturedFrame
    gestures: tuple[str, ...] = ()
    face_anchors: tuple[FaceAnchor, ...] = ()


@dataclass(frozen=True)
class ActiveOverlay:
    asset: OverlayAsset
    anchor: FaceAnchor | None = None
    zoom: float = 1.0


class Compositor(Protocol):
    def compose(
        self,
        frame: np.ndarray,
        overlays: Sequence[ActiveOverlay],
        zoom: float,
    ) -> np.ndarray: ...


class SoundOutput(Protocol):
    def play(self, sound: Path) -> None: ...


class VirtualCameraSink(Protocol):
    """Future v4l2loopback writer; implementations own only the virtual sink."""

    def write(self, frame: np.ndarray) -> None: ...

    def close(self) -> None: ...


class ReactionConsumer(Protocol):
    """Consumes already captured frames; implementations must not open webcams."""

    def consume(self, item: ReactionInput) -> np.ndarray: ...
