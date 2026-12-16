"""Latest-frame reaction pipeline independent of camera capture and GUI cadence."""

from __future__ import annotations

import logging
import queue
import threading
import time
from collections import Counter, deque
from collections.abc import Callable
from concurrent.futures import Future
from dataclasses import asdict, replace
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from .asset_manager import AssetCollection, AssetManager, DecodedAsset
from .compositor import EffectCompositor
from .reaction_rules import (
    EffectCommand,
    ReactionEngine,
    ReactionRuleDefinition,
    ReactionRuleStore,
    builtin_reaction_rules,
)
from .reactions import FaceAnchor, ReactionEvent
from .virtual_camera import VirtualCameraOutput

logger = logging.getLogger(__name__)


class ReactionRuntime:
    """Composites the newest camera image at an independent 30 Hz cadence."""

    FPS = 30.0
    COMMAND_QUEUE_SIZE = 128

    def __init__(
        self,
        output_frame: Callable[[np.ndarray, float], None] | None = None,
        *,
        assets: AssetManager | None = None,
        rules: list[ReactionRuleDefinition] | None = None,
        rule_store: ReactionRuleStore | None = None,
        compositor: EffectCompositor | None = None,
    ) -> None:
        self.assets = assets or AssetManager()
        self.rule_store = rule_store or ReactionRuleStore()
        stored = self.rule_store.load()
        if not stored:
            stored = rules or builtin_reaction_rules()
            self.rule_store.save(stored)
        self.rules = {rule.id: rule for rule in stored}
        self.compositor = compositor or EffectCompositor()
        self.output_frame = output_frame or (lambda _frame, _timestamp: None)
        self._commands: queue.Queue[EffectCommand] = queue.Queue(self.COMMAND_QUEUE_SIZE)
        self.engine = ReactionEngine(
            list(self.rules.values()), self._enqueue_command, self.assets.collection_assets,
        )
        # GUI edits and scheduler evaluation must observe one authoritative map.
        self.engine.rules = self.rules
        self._lock = threading.Lock()
        self._latest_frame: np.ndarray | None = None
        self._latest_timestamp = 0.0
        self._latest_anchors: tuple[FaceAnchor, ...] = ()
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self._output: VirtualCameraOutput | None = None
        self._virtual_camera_state = "STOPPED"
        self._virtual_camera_error = ""
        self._enabled = True
        self._enable_reason = "enabled"
        self._pending_assets: list[tuple[EffectCommand, Future[DecodedAsset]]] = []
        self._last_compose_ms = 0.0
        self._trigger_latencies: list[float] = []
        self._compose_latencies: list[float] = []
        self._output_count = 0
        self._output_times: list[float] = []
        self._last_vcam_diagnostic_at = 0.0
        self._error = ""
        self._diagnostic_lock = threading.Lock()
        self._pipeline_counts: Counter[str] = Counter()
        self._pipeline_recent: deque[dict[str, object]] = deque(maxlen=64)
        self._compose_frames = 0
        self._last_rendered_layers: tuple[dict[str, object], ...] = ()
        self._last_skipped_layers: tuple[dict[str, object], ...] = ()
        self._last_render_signature: tuple[str, ...] = ()
        self._last_skip_signature: tuple[str, ...] = ()

    def _record_pipeline(
        self,
        stage: str,
        *,
        status: str = "ok",
        command: EffectCommand | None = None,
        event: ReactionEvent | None = None,
        asset_id: str | None = None,
        detail: str = "",
    ) -> None:
        record: dict[str, object] = {"time": time.strftime("%H:%M:%S"), "stage": stage, "status": status}
        if command is not None:
            record.update({"rule_id": command.rule_id, "action": command.action, "asset_id": command.asset_id or ""})
        if event is not None:
            record.update({
                "event": event.name, "source": event.source, "phase": event.phase,
                "confidence": round(event.confidence, 3),
            })
        if asset_id:
            record["asset_id"] = asset_id
        if detail:
            record["detail"] = detail
        with self._diagnostic_lock:
            self._pipeline_counts[f"{stage}:{status}"] += 1
            self._pipeline_recent.append(record)

    @property
    def enabled(self) -> bool:
        return self._enabled

    @property
    def error(self) -> str:
        return self._error

    def start(self) -> None:
        if self._thread and self._thread.is_alive():
            return
        self._stop.clear()
        threading.Thread(
            target=ensure_demo_assets, args=(self.assets,), name="kinetic-demo-assets", daemon=True,
        ).start()
        self._thread = threading.Thread(target=self._run, name="kinetic-reaction-compositor", daemon=True)
        self._thread.start()

    def set_virtual_camera(self, device: str, *, pixel_format: str = "YU12") -> None:
        self._virtual_camera_state = "STARTING"
        self._virtual_camera_error = ""
        try:
            previous, self._output = self._output, None
            if previous is not None:
                previous.close()
            output = VirtualCameraOutput(device, 1280, 720, self.FPS, pixel_format)
            output.start()
        except Exception as exc:
            self._virtual_camera_state = "ERROR"
            self._virtual_camera_error = str(exc)
            logger.exception("Could not start virtual camera output on %s", device)
            raise
        self._output = output
        self._virtual_camera_state = "RUNNING"
        logger.info("Virtual camera output started on %s (1280x720, 30 FPS, YU12)", device)

    def stop_virtual_camera(self) -> None:
        output, self._output = self._output, None
        if output is not None:
            output.close()
        self._virtual_camera_state = "STOPPED"
        self._virtual_camera_error = ""

    def submit_frame(
        self,
        frame: np.ndarray,
        captured_at: float | None = None,
        anchors: tuple[FaceAnchor, ...] = (),
    ) -> None:
        timestamp = time.monotonic() if captured_at is None else captured_at
        with self._lock:
            self._latest_frame = frame
            self._latest_timestamp = timestamp
            self._latest_anchors = anchors

    def publish(self, event: ReactionEvent) -> None:
        if self._enabled:
            self.engine.publish(event)
        else:
            self._record_pipeline(
                "event", status="rejected", event=event,
                detail=f"global reactions are disarmed ({self._enable_reason})",
            )

    def set_rule_enabled(self, rule_id: str, enabled: bool) -> None:
        rule = self.rules[rule_id]
        self.rules[rule_id] = replace(rule, enabled=enabled)
        self.engine.rules[rule_id] = self.rules[rule_id]
        self.rule_store.save(list(self.rules.values()))

    def set_rule_threshold(self, rule_id: str, threshold: float) -> None:
        rule = replace(self.rules[rule_id], threshold=threshold)
        self.rules[rule_id] = rule
        self.engine.rules[rule_id] = rule
        self.rule_store.save(list(self.rules.values()))

    def configure_effect(self, rule_id: str, **options: object) -> None:
        rule = self.rules[rule_id]
        if not rule.effects:
            raise ValueError(f"Reaction {rule.name} has no editable effect")
        effect = replace(rule.effects[0], **options)
        updated = replace(rule, effects=(effect, *rule.effects[1:]))
        self.rules[rule_id] = updated
        self.engine.rules[rule_id] = updated
        self.rule_store.save(list(self.rules.values()))

    def test_rule(self, rule_id: str) -> None:
        if self._enabled:
            self._record_pipeline("manual_test", status="requested", detail=f"rule_id={rule_id}")
            self.engine.manual_test(rule_id)
        else:
            self._record_pipeline("manual_test", status="rejected", detail="reactions are globally disabled")

    def set_enabled(self, enabled: bool, *, reason: str = "user setting") -> None:
        self._enabled = enabled
        self._enable_reason = reason if not enabled else "armed"
        if not enabled:
            self.engine.emergency_stop()
        self._record_pipeline("state", status="armed" if enabled else "disarmed", detail=self._enable_reason)

    def emergency_stop(self) -> None:
        self.set_enabled(False, reason="emergency stop")

    def _enqueue_command(self, command: EffectCommand) -> None:
        if command.action == "cancel_all":
            # Emergency cancellation cannot be delayed behind the bounded event queue.
            self.compositor.apply_command(command)
            self._record_pipeline("command", status="applied", command=command, detail="emergency cancellation applied immediately")
            return
        if not self._enabled:
            self._record_pipeline("command", status="rejected", command=command, detail="reactions are globally disabled")
            return
        try:
            self._commands.put_nowait(command)
            self._record_pipeline("command", status="queued", command=command)
        except queue.Full:
            self._error = "Reaction command queue full; the latest reaction was dropped."
            self._record_pipeline("command", status="rejected", command=command, detail="command queue full")

    def _resolve_assets(self) -> None:
        pending = []
        for command, future in self._pending_assets:
            if not future.done():
                pending.append((command, future))
                continue
            if not self._enabled:
                continue
            try:
                asset = future.result()
                self._apply(command, {asset.asset_id: asset})
                self._record_pipeline("asset", status="decoded", command=command, asset_id=asset.asset_id, detail=f"{asset.width}x{asset.height}, {len(asset.frames)} frames")
            except Exception as exc:
                self._error = f"Could not load reaction asset: {exc}"
                logger.exception("Could not load reaction asset %s", command.asset_id)
                self._record_pipeline("asset", status="failed", command=command, asset_id=command.asset_id, detail=str(exc))
        self._pending_assets = pending

    def _apply(self, command: EffectCommand, decoded: dict[str, DecodedAsset] | None = None) -> None:
        self.compositor.apply_command(command, decoded)
        self._record_pipeline("compositor", status="command_applied", command=command, detail=f"active_effects={len(self.compositor.active)}")

    def _drain_commands(self) -> None:
        while True:
            try:
                command = self._commands.get_nowait()
            except queue.Empty:
                return
            if not self._enabled:
                continue
            self._record_pipeline("command", status="delivered", command=command)
            if command.action == "start" and command.asset_id:
                try:
                    future = self.assets.load_async(command.asset_id)
                    if future.done():
                        asset = future.result()
                        self._apply(command, {command.asset_id: asset})
                        self._record_pipeline("asset", status="decoded", command=command, asset_id=command.asset_id, detail=f"{asset.width}x{asset.height}, {len(asset.frames)} frames")
                    else:
                        self._pending_assets.append((command, future))
                        self._record_pipeline("asset", status="loading", command=command, asset_id=command.asset_id)
                except Exception as exc:
                    self._error = f"Could not load reaction asset: {exc}"
                    logger.exception("Could not start reaction asset load for %s", command.asset_id)
                    self._record_pipeline("asset", status="failed", command=command, asset_id=command.asset_id, detail=str(exc))
            else:
                self._apply(command)

    def _run(self) -> None:
        period = 1.0 / self.FPS
        deadline = time.monotonic()
        while not self._stop.is_set():
            self._drain_commands()
            self._resolve_assets()
            with self._lock:
                frame, captured_at, anchors = self._latest_frame, self._latest_timestamp, self._latest_anchors
            if frame is not None:
                if self._enabled:
                    try:
                        result = self.compositor.compose(frame, anchors, timestamp=time.monotonic())
                        output = result.frame
                        self._last_compose_ms = result.compositing_ms
                        self._compose_latencies.append(result.compositing_ms)
                        self._compose_latencies = self._compose_latencies[-2048:]
                        self._trigger_latencies.extend(result.trigger_to_visible_ms)
                        self._trigger_latencies = self._trigger_latencies[-2048:]
                        self._compose_frames += 1
                        self._last_rendered_layers = tuple(
                            {"id": effect.id, "rule_id": effect.rule_id, "kind": effect.spec.kind, "layer": effect.spec.layer}
                            for effect in self.compositor.active if effect.id in result.rendered_effect_ids
                        )
                        self._last_skipped_layers = tuple(
                            {"id": effect_id, "reason": reason}
                            for effect_id, reason in result.skipped_effects
                        )
                        if result.rendered_effect_ids != self._last_render_signature:
                            self._last_render_signature = result.rendered_effect_ids
                            if result.rendered_effect_ids:
                                detail = ", ".join(f"{item['rule_id']}/{item['kind']}" for item in self._last_rendered_layers)
                                self._record_pipeline("render", status="layers_rendered", detail=detail)
                        if result.skipped_effects:
                            current_skips = tuple(f"{effect_id}:{reason}" for effect_id, reason in result.skipped_effects)
                            if current_skips != self._last_skip_signature:
                                self._last_skip_signature = current_skips
                                self._record_pipeline("render", status="layer_skipped", detail="; ".join(current_skips))
                        else:
                            self._last_skip_signature = ()
                    except Exception as exc:
                        self._error = f"Reaction compositor failed: {exc}"
                        logger.exception("Reaction compositor failed while composing a camera frame")
                        self._record_pipeline("render", status="failed", detail=str(exc))
                        output = frame
                        self._last_compose_ms = 0.0
                else:
                    output = frame
                    self._last_compose_ms = 0.0
                self.output_frame(output, captured_at)
                output_sink = self._output
                if output_sink is not None:
                    output_sink.submit(output, captured_at)
                    now = time.monotonic()
                    if now - self._last_vcam_diagnostic_at >= 1.0:
                        self._last_vcam_diagnostic_at = now
                        self._record_pipeline(
                            "virtual_camera", status="frame_submitted",
                            detail=f"device={output_sink.device}, writes={output_sink.stats().writes}",
                        )
                self._output_count += 1
                self._output_times.append(time.monotonic())
                self._output_times = self._output_times[-300:]
            deadline += period
            delay = deadline - time.monotonic()
            if delay > 0:
                self._stop.wait(delay)
            else:
                deadline = time.monotonic()

    def stats(self) -> dict[str, object]:
        sink = self._output.stats() if self._output else None
        duration = self._output_times[-1] - self._output_times[0] if len(self._output_times) > 1 else 0
        compositor_fps = (len(self._output_times) - 1) / duration if duration > 0 else 0.0
        with self._diagnostic_lock:
            pipeline = {"counts": dict(self._pipeline_counts), "recent": list(self._pipeline_recent)}
        return {
            "compositor_fps": compositor_fps,
            "compositing_ms": self._last_compose_ms,
            "trigger_to_visible_ms": tuple(self._trigger_latencies),
            "output_frames": self._output_count,
            "virtual_camera": asdict(sink) if sink else {"state": self._virtual_camera_state},
            "error": self._virtual_camera_error or self._error or (sink.error if sink else ""),
            "asset_cache": self.assets.cache.stats,
            "command_queue_depth": self._commands.qsize(),
            "event_queue_depth": self.engine._queue.qsize(),
            "pending_asset_loads": len(self._pending_assets),
            "reactions_enabled": self._enabled,
            "reaction_state_reason": self._enable_reason,
            "rules_in_sync": self.rules is self.engine.rules,
            "rule_states": {
                rule_id: {"enabled": rule.enabled, "trigger": rule.trigger, "threshold": rule.threshold}
                for rule_id, rule in self.rules.items()
            },
            "diagnostics": {
                **pipeline,
                "engine": self.engine.diagnostics,
                "compose_frames": self._compose_frames,
                "active_effects": [
                    {
                        "id": effect.id,
                        "rule_id": effect.rule_id,
                        "kind": effect.spec.kind,
                        "layer": effect.spec.layer,
                        "asset_id": effect.spec.asset_id or "",
                        "asset_decoded": effect.asset is not None,
                        "expires_in_ms": max(0.0, effect.expires_at - time.monotonic()) * 1000,
                    }
                    for effect in self.compositor.active
                ],
                "rendered_layers": list(self._last_rendered_layers),
                "skipped_layers": list(self._last_skipped_layers),
            },
        }

    def close(self) -> None:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=5.0)
            if self._thread.is_alive():
                raise TimeoutError("Reaction compositor did not stop in time")
            self._thread = None
        self.stop_virtual_camera()
        self.engine.close()
        self.assets.close()


def ensure_demo_assets(manager: AssetManager) -> None:
    """Install a few original, offline-safe reaction cards on first launch."""
    known = manager.collections.get("demo-memes")
    if known and known.asset_ids and all(asset_id in manager.assets for asset_id in known.asset_ids):
        return
    demo_dir = manager.directory / "demo-source"
    demo_dir.mkdir(parents=True, exist_ok=True)
    cards = (
        ("camera_laugh", "WHEN THE CAMERA\nCATCHES YOU", (109, 81, 179)),
        ("buffering_face", "THINKING OF\nA RESPONSE…", (50, 119, 142)),
        ("meeting_surprise", "THAT WAS\nSUPPOSED TO BE MUTED", (163, 91, 123)),
        ("gesture_energy", "PRESENTATION\nMODE: ON", (68, 133, 111)),
    )
    font = ImageFont.load_default(size=38)
    for stem, caption, color in cards:
        path = demo_dir / f"{stem}.png"
        if path.exists():
            continue
        image = Image.new("RGBA", (640, 360), (*color, 255))
        draw = ImageDraw.Draw(image)
        draw.rounded_rectangle((14, 14, 626, 346), radius=20, outline=(255, 255, 255, 90), width=3)
        draw.ellipse((260, 42, 380, 162), fill=(248, 238, 219, 255))
        draw.ellipse((292, 82, 306, 97), fill=(35, 32, 40, 255))
        draw.ellipse((334, 82, 348, 97), fill=(35, 32, 40, 255))
        draw.arc((292, 100, 348, 139), 0, 180, fill=(35, 32, 40, 255), width=4)
        draw.multiline_text((320, 220), caption, font=font, fill=(255, 255, 255, 255), anchor="mm", align="center", spacing=8, stroke_width=2, stroke_fill=(20, 19, 26, 170))
        image.save(path)
    existing = {Path(item.path).stem: item.id for item in manager.assets.values()}
    needed = [demo_dir / f"{stem}.png" for stem, _, _ in cards if stem not in existing]
    if needed:
        future = manager.import_paths_async(needed)

        def finish_import(done: Future) -> None:
            try:
                imported_assets = done.result()
                completed = dict(existing)
                completed.update({item.name: item.id for item in imported_assets})
                save_demo_collections(manager, cards, completed)
            except (OSError, RuntimeError, ValueError):
                return

        future.add_done_callback(finish_import)
    else:
        save_demo_collections(manager, cards, existing)


def save_demo_collections(manager: AssetManager, cards: tuple, existing: dict[str, str]) -> None:
    ids = tuple(existing[stem] for stem, _, _ in cards if stem in existing)
    with manager._lock:
        manager.collections["demo-memes"] = AssetCollection("demo-memes", "Original demo reactions", ids, True)
        manager.collections["demo-gestures"] = AssetCollection("demo-gestures", "Gesture demos", ids, True)
        manager._save_manifest()
