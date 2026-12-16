"""Latest-frame reaction pipeline independent of camera capture and GUI cadence."""

from __future__ import annotations

import logging
import queue
import threading
import time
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
        self._pending_assets: list[tuple[EffectCommand, Future[DecodedAsset]]] = []
        self._last_compose_ms = 0.0
        self._trigger_latencies: list[float] = []
        self._compose_latencies: list[float] = []
        self._output_count = 0
        self._output_times: list[float] = []
        self._error = ""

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
            self.engine.manual_test(rule_id)

    def set_enabled(self, enabled: bool) -> None:
        self._enabled = enabled
        if not enabled:
            self.engine.emergency_stop()

    def emergency_stop(self) -> None:
        self.set_enabled(False)

    def _enqueue_command(self, command: EffectCommand) -> None:
        if command.action == "cancel_all":
            # Emergency cancellation cannot be delayed behind the bounded event queue.
            self.compositor.apply_command(command)
            return
        if not self._enabled:
            return
        try:
            self._commands.put_nowait(command)
        except queue.Full:
            self._error = "Reaction command queue full; the latest reaction was dropped."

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
            except Exception as exc:  # noqa: BLE001 - async asset failures are surfaced to the GUI.
                self._error = f"Could not load reaction asset: {exc}"
        self._pending_assets = pending

    def _apply(self, command: EffectCommand, decoded: dict[str, DecodedAsset] | None = None) -> None:
        self.compositor.apply_command(command, decoded)

    def _drain_commands(self) -> None:
        while True:
            try:
                command = self._commands.get_nowait()
            except queue.Empty:
                return
            if not self._enabled:
                continue
            if command.action == "start" and command.asset_id:
                try:
                    future = self.assets.load_async(command.asset_id)
                    if future.done():
                        self._apply(command, {command.asset_id: future.result()})
                    else:
                        self._pending_assets.append((command, future))
                except Exception as exc:  # noqa: BLE001 - report invalid references without breaking frames.
                    self._error = f"Could not load reaction asset: {exc}"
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
                    result = self.compositor.compose(frame, anchors, timestamp=time.monotonic())
                    output = result.frame
                    self._last_compose_ms = result.compositing_ms
                    self._compose_latencies.append(result.compositing_ms)
                    self._compose_latencies = self._compose_latencies[-2048:]
                    self._trigger_latencies.extend(result.trigger_to_visible_ms)
                    self._trigger_latencies = self._trigger_latencies[-2048:]
                else:
                    output = frame
                    self._last_compose_ms = 0.0
                self.output_frame(output, captured_at)
                output_sink = self._output
                if output_sink is not None:
                    output_sink.submit(output, captured_at)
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
