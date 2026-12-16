"""CPU fallback effects compositor for the shared physical camera stream."""

from __future__ import annotations

import math
import time
import uuid
from dataclasses import dataclass, replace

import cv2
import numpy as np

from .asset_manager import DecodedAsset
from .reaction_rules import EffectCommand, EffectSpec
from .reactions import FaceAnchor

MAX_ACTIVE_EFFECTS = 16


@dataclass
class ActiveEffect:
    id: str
    rule_id: str
    spec: EffectSpec
    asset: DecodedAsset | None
    started_at: float
    expires_at: float
    priority: int
    trigger_at: float
    loop: bool
    visible_recorded: bool = False


@dataclass(frozen=True)
class CompositionResult:
    frame: np.ndarray
    compositing_ms: float
    trigger_to_visible_ms: tuple[float, ...]
    active_effect_ids: tuple[str, ...]
    rendered_effect_ids: tuple[str, ...] = ()
    skipped_effects: tuple[tuple[str, str], ...] = ()


class EffectCompositor:
    """Compose effects without blocking capture or relying on a GPU backend."""

    def __init__(self) -> None:
        self.active: list[ActiveEffect] = []
        self._generation = 0
        self._anchors: dict[str, tuple[float, float]] = {}
        self.anchor_smoothing = 0.45

    def apply_command(
        self,
        command: EffectCommand,
        assets: dict[str, DecodedAsset] | None = None,
        timestamp: float | None = None,
    ) -> None:
        now = time.monotonic() if timestamp is None else timestamp
        if command.action == "cancel_all":
            self._generation = max(self._generation, command.generation)
            self.active.clear()
            self._anchors.clear()
            return
        if command.generation < self._generation:
            return
        self._generation = command.generation
        if command.action == "stop":
            self.active = [effect for effect in self.active if effect.rule_id != command.rule_id]
            return
        existing = [effect for effect in self.active if effect.rule_id == command.rule_id]
        if existing and command.retrigger == "ignore":
            return
        if command.retrigger == "restart":
            self.active = [effect for effect in self.active if effect.rule_id != command.rule_id]
        specs = command.effects
        if command.asset_id:
            index = next((i for i, spec in enumerate(specs) if spec.kind == "overlay"), None)
            if index is not None and specs[index].asset_id is None:
                mutable = list(specs)
                mutable[index] = replace(mutable[index], asset_id=command.asset_id)
                specs = tuple(mutable)
        if command.retrigger == "replace":
            layers = {spec.layer for spec in specs}
            self.active = [effect for effect in self.active if effect.spec.layer not in layers]
        for spec in specs:
            asset = (assets or {}).get(spec.asset_id or "")
            duration = min(command.duration, spec.duration) if command.duration > 0 and spec.duration > 0 else max(command.duration, spec.duration)
            self.active.append(ActiveEffect(
                uuid.uuid4().hex,
                command.rule_id,
                spec,
                asset,
                now,
                now + duration if duration > 0 else math.inf,
                command.priority,
                command.timestamp,
                command.loop,
            ))
        if len(self.active) > MAX_ACTIVE_EFFECTS:
            self.active.sort(key=lambda effect: (effect.priority, effect.started_at))
            del self.active[:len(self.active) - MAX_ACTIVE_EFFECTS]

    def compose(
        self,
        frame: np.ndarray,
        anchors: tuple[FaceAnchor, ...] = (),
        timestamp: float | None = None,
    ) -> CompositionResult:
        started = time.monotonic()
        now = started if timestamp is None else timestamp
        self.active = [effect for effect in self.active if now < effect.expires_at]
        smoothed = self._smooth_anchors(anchors)
        if not self.active:
            return CompositionResult(frame, (time.monotonic() - started) * 1000, (), ())
        output = frame.copy()
        visible_latencies = []
        rendered_effects: list[str] = []
        skipped_effects: list[tuple[str, str]] = []
        supported_kinds = {"overlay", "zoom", "shake", "blur", "color", "text", "particles", "sunglasses", "explosion"}
        for effect in sorted(self.active, key=lambda value: (value.priority, value.spec.z_order, value.started_at)):
            if effect.spec.kind not in supported_kinds:
                skipped_effects.append((effect.id, f"unsupported_effect_kind:{effect.spec.kind}"))
                continue
            if effect.asset is not None:
                if effect.asset.asset_id != effect.spec.asset_id and effect.spec.asset_id:
                    skipped_effects.append((effect.id, "asset_id_mismatch"))
                    continue
                image = effect.asset.frame_at(now - effect.started_at, repeat=effect.loop)
                output = self._overlay(output, image, effect.spec, smoothed)
            else:
                if effect.spec.kind == "overlay":
                    skipped_effects.append((effect.id, "overlay_asset_not_decoded"))
                    continue
                output = self._procedural(output, effect.spec, smoothed, now - effect.started_at)
            rendered_effects.append(effect.id)
            if not effect.visible_recorded:
                visible_latencies.append(max(0.0, now - effect.trigger_at) * 1000)
                effect.visible_recorded = True
        return CompositionResult(
            output,
            (time.monotonic() - started) * 1000,
            tuple(visible_latencies),
            tuple(effect.id for effect in self.active),
            tuple(rendered_effects),
            tuple(skipped_effects),
        )

    def _smooth_anchors(self, anchors: tuple[FaceAnchor, ...]) -> dict[str, tuple[float, float]]:
        current = {item.name: (float(item.x), float(item.y)) for item in anchors}
        for name, point in current.items():
            previous = self._anchors.get(name)
            if previous is not None:
                a = self.anchor_smoothing
                point = (previous[0] + (point[0] - previous[0]) * a, previous[1] + (point[1] - previous[1]) * a)
                current[name] = point
        self._anchors.update(current)
        return current

    def _overlay(
        self,
        frame: np.ndarray,
        rgba: np.ndarray,
        spec: EffectSpec,
        anchors: dict[str, tuple[float, float]],
    ) -> np.ndarray:
        height, width = frame.shape[:2]
        scale = max(0.02, min(8.0, spec.scale))
        target_width = max(1, min(width * 3, int(rgba.shape[1] * scale)))
        target_height = max(1, min(height * 3, int(rgba.shape[0] * scale)))
        image = cv2.resize(rgba, (target_width, target_height), interpolation=cv2.INTER_AREA if scale < 1 else cv2.INTER_LINEAR)
        if abs(spec.rotation) > 0.1:
            center = (target_width / 2, target_height / 2)
            matrix = np.asarray(cv2.getRotationMatrix2D(center, spec.rotation, 1), dtype=np.float64)
            image = cv2.warpAffine(image, matrix, (target_width, target_height), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT)
        point = anchors.get(spec.anchor, (spec.x, spec.y))
        center_x, center_y = int(point[0] * width), int(point[1] * height)
        x1, y1 = center_x - target_width // 2, center_y - target_height // 2
        x2, y2 = x1 + target_width, y1 + target_height
        left, top = max(0, x1), max(0, y1)
        right, bottom = min(width, x2), min(height, y2)
        if left >= right or top >= bottom:
            return frame
        src = image[top - y1:bottom - y1, left - x1:right - x1]
        alpha = (src[:, :, 3:4].astype(np.float32) / 255.0) * spec.opacity
        roi = frame[top:bottom, left:right].astype(np.float32)
        rgb = src[:, :, :3][:, :, ::-1].astype(np.float32)
        frame[top:bottom, left:right] = np.clip(rgb * alpha + roi * (1 - alpha), 0, 255).astype(np.uint8)
        return frame

    def _procedural(
        self,
        frame: np.ndarray,
        spec: EffectSpec,
        anchors: dict[str, tuple[float, float]],
        elapsed: float,
    ) -> np.ndarray:
        height, width = frame.shape[:2]
        params = dict(spec.parameters)
        if spec.kind == "zoom":
            zoom = max(1.0, min(4.0, float(params.get("zoom", "1.25"))))
            crop_width, crop_height = int(width / zoom), int(height / zoom)
            point = anchors.get(spec.anchor, (spec.x, spec.y))
            cx, cy = int(point[0] * width), int(point[1] * height)
            x1 = max(0, min(width - crop_width, cx - crop_width // 2))
            y1 = max(0, min(height - crop_height, cy - crop_height // 2))
            return cv2.resize(frame[y1:y1 + crop_height, x1:x1 + crop_width], (width, height), interpolation=cv2.INTER_LINEAR)
        if spec.kind == "shake":
            amplitude = max(0, min(32, int(float(params.get("amplitude", "8")))))
            dx = int(math.sin(elapsed * 55) * amplitude)
            dy = int(math.cos(elapsed * 47) * amplitude)
            matrix = np.asarray([[1, 0, dx], [0, 1, dy]], dtype=np.float64)
            return cv2.warpAffine(frame, matrix, (width, height), borderMode=cv2.BORDER_REFLECT)
        if spec.kind == "blur":
            strength = max(1, min(31, int(float(params.get("kernel", "17"))))) | 1
            return cv2.GaussianBlur(frame, (strength, strength), 0)
        if spec.kind == "color":
            mode = params.get("mode", "grayscale")
            if mode == "grayscale":
                gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
                return cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)
            if mode == "sepia":
                matrix = np.array([[0.272, 0.534, 0.131], [0.349, 0.686, 0.168], [0.393, 0.769, 0.189]])
                return cv2.transform(frame, matrix).clip(0, 255).astype(np.uint8)
            if mode == "invert":
                return cv2.bitwise_not(frame)
        if spec.kind == "text":
            point = anchors.get(spec.anchor, (spec.x, spec.y))
            x, y = int(point[0] * width), int(point[1] * height)
            cv2.putText(frame, spec.text, (x, y), cv2.FONT_HERSHEY_DUPLEX, max(0.4, spec.scale), (255, 255, 255), 2, cv2.LINE_AA)
            return frame
        if spec.kind == "particles":
            seed = int(elapsed * 18) % 2**31
            rng = np.random.default_rng(seed)
            for _ in range(24):
                x, y = int(rng.integers(0, width)), int(rng.integers(0, height))
                radius = int(rng.integers(2, 8))
                cv2.circle(frame, (x, y), radius, (210, 105, 255), -1, cv2.LINE_AA)
        if spec.kind == "sunglasses":
            point = anchors.get(spec.anchor, (spec.x, spec.y))
            cx, cy = int(point[0] * width), int(point[1] * height)
            lens_w = max(10, int(width * 0.045 * spec.scale))
            lens_h = max(7, int(height * 0.025 * spec.scale))
            gap = max(2, int(lens_w * 0.14))
            for center_x in (cx - lens_w - gap // 2, cx + lens_w + gap // 2):
                cv2.ellipse(frame, (center_x, cy), (lens_w, lens_h), spec.rotation, 0, 360, (24, 21, 30), -1, cv2.LINE_AA)
                cv2.ellipse(frame, (center_x, cy), (lens_w, lens_h), spec.rotation, 0, 360, (185, 125, 245), 2, cv2.LINE_AA)
                cv2.line(frame, (center_x - lens_w // 3, cy - lens_h // 3), (center_x + lens_w // 4, cy - lens_h // 3), (225, 185, 250), 1, cv2.LINE_AA)
            cv2.line(frame, (cx - gap, cy - 1), (cx + gap, cy - 1), (24, 21, 30), max(2, lens_h // 2), cv2.LINE_AA)
            return frame
        if spec.kind == "explosion":
            point = anchors.get(spec.anchor, (spec.x, spec.y))
            cx, cy = int(point[0] * width), int(point[1] * height)
            radius = max(18, int(min(width, height) * 0.13 * min(2.0, spec.scale)))
            pulse = 0.85 + 0.15 * math.sin(elapsed * 18)
            radius = int(radius * pulse)
            for index in range(16):
                angle = index * math.tau / 16
                inner = radius * (0.32 if index % 2 == 0 else 0.55)
                outer = radius * (1.0 if index % 2 == 0 else 0.78)
                start = (int(cx + math.cos(angle) * inner), int(cy + math.sin(angle) * inner))
                end = (int(cx + math.cos(angle) * outer), int(cy + math.sin(angle) * outer))
                cv2.line(frame, start, end, (35, 155, 255), max(2, radius // 18), cv2.LINE_AA)
            cv2.circle(frame, (cx, cy), max(5, radius // 3), (15, 195, 255), -1, cv2.LINE_AA)
            cv2.putText(frame, "BOOM!", (cx - radius, cy + radius + 24), cv2.FONT_HERSHEY_DUPLEX, 0.9 * spec.scale, (255, 255, 255), 2, cv2.LINE_AA)
        return frame
