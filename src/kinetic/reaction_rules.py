"""Versioned local reaction rules and bounded event-to-effect scheduling."""

from __future__ import annotations

import json
import logging
import os
import queue
import random
import re
import tempfile
import threading
import time
from collections import Counter, deque
from collections.abc import Callable, Sequence
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Literal

from .profiles import config_directory
from .reactions import ReactionEvent

logger = logging.getLogger(__name__)

ActivationMode = Literal[
    "on_detection", "while_active", "on_release", "toggle", "play_once", "loop", "random_selection"
]
RetriggerMode = Literal["ignore", "restart", "stack", "replace"]


def canonical_trigger_name(name: str) -> str:
    """Normalize expression aliases while preserving the original event for diagnostics."""
    normalized = re.sub(r"(?<!^)(?=[A-Z])", "_", name.strip())
    normalized = re.sub(r"[\s-]+", "_", normalized).casefold()
    return {"jaw_open": "mouth_open", "jawopen": "mouth_open", "mouthopen": "mouth_open"}.get(normalized, normalized)


@dataclass(frozen=True)
class EffectSpec:
    kind: str
    asset_id: str | None = None
    text: str = ""
    anchor: str = "center"
    x: float = 0.5
    y: float = 0.5
    scale: float = 1.0
    rotation: float = 0.0
    opacity: float = 1.0
    z_order: int = 0
    duration: float = 3.0
    layer: str = "main"
    parameters: tuple[tuple[str, str], ...] = ()

    def __post_init__(self) -> None:
        if not self.kind:
            raise ValueError("effects require a kind")
        if not 0 <= self.x <= 1 or not 0 <= self.y <= 1:
            raise ValueError("effect positions are normalized to [0, 1]")
        if not 0 <= self.opacity <= 1 or self.scale <= 0 or self.duration < 0:
            raise ValueError("effect opacity, scale or duration is invalid")


@dataclass(frozen=True)
class ReactionRuleDefinition:
    id: str
    name: str
    enabled: bool
    trigger: str
    source: str = "gesture"
    activation: ActivationMode = "on_detection"
    threshold: float = 0.7
    minimum_duration: float = 0.0
    cooldown: float = 0.5
    priority: int = 0
    playback_duration: float = 3.0
    random_asset_ids: tuple[str, ...] = ()
    collection_id: str | None = None
    effects: tuple[EffectSpec, ...] = ()
    conditions: tuple[tuple[str, float], ...] = ()
    retrigger: RetriggerMode = "restart"

    def __post_init__(self) -> None:
        if not self.id or not self.name or not self.trigger:
            raise ValueError("reaction rules require an id, name and trigger")
        if not 0 <= self.threshold <= 1:
            raise ValueError("reaction threshold must be between 0 and 1")
        if min(self.minimum_duration, self.cooldown, self.playback_duration) < 0:
            raise ValueError("reaction timing values cannot be negative")
        if not self.effects:
            raise ValueError("reaction rules require at least one effect")


@dataclass(frozen=True)
class EffectCommand:
    action: Literal["start", "stop", "toggle", "cancel_all"]
    rule_id: str
    timestamp: float
    priority: int = 0
    duration: float = 0.0
    effects: tuple[EffectSpec, ...] = ()
    asset_id: str | None = None
    loop: bool = False
    retrigger: RetriggerMode = "restart"
    generation: int = 0


def builtin_reaction_rules() -> list[ReactionRuleDefinition]:
    """Editable demonstration rules. All automatic triggers start disabled."""
    return [
        ReactionRuleDefinition(
            id="laughter-meme", name="Laughter", enabled=False, trigger="laughter",
            source="any", threshold=0.68, cooldown=2.0, playback_duration=4.0,
            collection_id="demo-memes", activation="play_once",
            effects=(EffectSpec(kind="overlay", duration=4.0, anchor="center", scale=0.8),),
        ),
        ReactionRuleDefinition(
            id="surprise-camera", name="Surprise", enabled=False, trigger="surprise",
            source="expression", threshold=0.7, cooldown=1.5,
            effects=(EffectSpec(kind="zoom", duration=0.7, parameters=(("zoom", "1.35"),)),
                     EffectSpec(kind="shake", duration=0.35, parameters=(("amplitude", "7"),))),
        ),
        ReactionRuleDefinition(
            id="raised-brows", name="Raised eyebrows", enabled=False, trigger="raised_eyebrows",
            source="expression", threshold=0.7, cooldown=1.0,
            effects=(EffectSpec(kind="text", text="?", anchor="forehead", scale=2.2, duration=2.0),),
        ),
        ReactionRuleDefinition(
            id="thumbs-up", name="Thumbs up", enabled=False, trigger="thumbs_up",
            source="gesture", cooldown=1.0, collection_id="demo-gestures", activation="random_selection",
            effects=(EffectSpec(kind="overlay", duration=2.5, anchor="hand", scale=0.55),),
        ),
        ReactionRuleDefinition(
            id="open-mouth", name="Open mouth", enabled=False, trigger="mouth_open",
            source="expression", threshold=0.72, cooldown=2.5,
            effects=(EffectSpec(kind="explosion", duration=1.3), EffectSpec(kind="shake", duration=0.25)),
        ),
        ReactionRuleDefinition(
            id="peace-sign", name="Peace sign", enabled=False, trigger="peace_sign",
            source="gesture", cooldown=1.0, collection_id="demo-gestures",
            effects=(EffectSpec(kind="overlay", duration=2.5, anchor="hand", scale=0.65),),
        ),
        ReactionRuleDefinition(
            id="face-sunglasses", name="Face-attached sunglasses", enabled=False,
            trigger="smile", source="expression", cooldown=2.0,
            effects=(EffectSpec(kind="sunglasses", duration=4.0, anchor="eyes", scale=0.8),),
        ),
        ReactionRuleDefinition(
            id="hand-energy", name="Hand-attached energy", enabled=False,
            trigger="open_palm", source="gesture", cooldown=1.0,
            effects=(EffectSpec(kind="particles", duration=1.2, anchor="hand"),),
        ),
    ]


class ReactionRuleStore:
    """Atomic persistence for user-editable reaction rules."""

    VERSION = 1

    def __init__(self, path: Path | None = None):
        self.path = path or config_directory() / "reactions.json"

    def load(self) -> list[ReactionRuleDefinition]:
        if not self.path.exists():
            return []
        raw = json.loads(self.path.read_text(encoding="utf-8"))
        if raw.get("version") != self.VERSION:
            raise ValueError(f"Unsupported reactions config version: {raw.get('version')!r}")
        return [self._parse_rule(value) for value in raw.get("rules", [])]

    def save(self, rules: Sequence[ReactionRuleDefinition]) -> None:
        content = json.dumps({"version": self.VERSION, "rules": [asdict(rule) for rule in rules]}, indent=2) + "\n"
        self.path.parent.mkdir(parents=True, exist_ok=True)
        fd, tmp_name = tempfile.mkstemp(prefix="kinetic-rules-", suffix=".json", dir=self.path.parent)
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as tmp:
                tmp.write(content)
                tmp.flush()
                os.fsync(tmp.fileno())
            os.replace(tmp_name, self.path)
        finally:
            Path(tmp_name).unlink(missing_ok=True)

    @staticmethod
    def _parse_rule(raw: dict[str, Any]) -> ReactionRuleDefinition:
        item = dict(raw)
        effects = []
        for raw_effect in item.get("effects", ()):
            effect = dict(raw_effect)
            effect["parameters"] = tuple(tuple(value) for value in effect.get("parameters", ()))
            effects.append(EffectSpec(**effect))
        item["effects"] = tuple(effects)
        item["random_asset_ids"] = tuple(item.get("random_asset_ids", ()))
        item["conditions"] = tuple(tuple(condition) for condition in item.get("conditions", ()))
        return ReactionRuleDefinition(**item)


class ReactionEngine:
    """Match immutable tracking events and enqueue effects without blocking producers."""

    QUEUE_LIMIT = 128

    def __init__(
        self,
        rules: Sequence[ReactionRuleDefinition],
        emit: Callable[[EffectCommand], None],
        collection_assets: Callable[[str], Sequence[str]] | None = None,
        *,
        rng: random.Random | None = None,
        queue_size: int = QUEUE_LIMIT,
    ) -> None:
        self.rules = {rule.id: rule for rule in rules}
        self.emit = emit
        self.collection_assets = collection_assets or (lambda _collection: ())
        self.rng = rng or random.Random()
        self._queue: queue.Queue[ReactionEvent] = queue.Queue(maxsize=queue_size)
        self._stop = threading.Event()
        self._last_fired: dict[str, float] = {}
        self._pending_since: dict[str, float] = {}
        self._fired_in_current: set[str] = set()
        self._active_toggles: set[str] = set()
        self._active_triggers: set[str] = set()
        self._generation = 0
        self.dropped_events = 0
        self._diagnostic_lock = threading.Lock()
        self._diagnostic_counts: Counter[str] = Counter()
        self._recent_diagnostics: deque[dict[str, object]] = deque(maxlen=64)
        self._thread = threading.Thread(target=self._run, name="kinetic-reaction-engine", daemon=True)
        self._thread.start()

    def _record_diagnostic(
        self,
        stage: str,
        *,
        event: ReactionEvent | None = None,
        rule: ReactionRuleDefinition | None = None,
        reason: str = "",
        detail: str = "",
    ) -> None:
        record: dict[str, object] = {"time": time.strftime("%H:%M:%S"), "stage": stage}
        if event is not None:
            record.update({"event": event.name, "source": event.source, "phase": event.phase, "confidence": round(event.confidence, 3)})
        if rule is not None:
            record.update({"rule_id": rule.id, "rule": rule.name, "trigger": rule.trigger})
        if reason:
            record["reason"] = reason
        if detail:
            record["detail"] = detail
        with self._diagnostic_lock:
            self._diagnostic_counts[f"{stage}:{reason}" if reason else stage] += 1
            self._recent_diagnostics.append(record)

    @property
    def diagnostics(self) -> dict[str, object]:
        with self._diagnostic_lock:
            return {
                "counts": dict(self._diagnostic_counts),
                "recent": list(self._recent_diagnostics),
                "queue_depth": self._queue.qsize(),
                "dropped_events": self.dropped_events,
            }

    def publish(self, event: ReactionEvent) -> None:
        try:
            self._queue.put_nowait(event)
            self._record_diagnostic("event_queued", event=event)
        except queue.Full:
            self.dropped_events += 1
            self._record_diagnostic("event_rejected", event=event, reason="event_queue_full")

    def manual_test(self, rule_id: str, timestamp: float | None = None) -> None:
        rule = self.rules.get(rule_id)
        if rule is not None:
            self._record_diagnostic("manual_test", rule=rule, detail="Manual test bypasses automatic trigger matching and cooldown.")
            self._fire(rule, timestamp if timestamp is not None else time.monotonic(), manual=True)
        else:
            self._record_diagnostic("manual_test_rejected", reason="unknown_rule", detail=rule_id)

    def emergency_stop(self, timestamp: float | None = None) -> None:
        """Immediately invalidate active layers and request raw camera passthrough."""
        self._generation += 1
        self._active_toggles.clear()
        self._active_triggers.clear()
        self._pending_since.clear()
        self._fired_in_current.clear()
        self._last_fired.clear()
        self._record_diagnostic("scheduler_reset", reason="emergency_stop")
        self.emit(EffectCommand(
            "cancel_all", "emergency", timestamp if timestamp is not None else time.monotonic(),
            generation=self._generation,
        ))

    def _run(self) -> None:
        while not self._stop.is_set():
            try:
                event = self._queue.get(timeout=0.1)
            except queue.Empty:
                continue
            for rule in tuple(self.rules.values()):
                try:
                    self._handle_event(rule, event)
                except Exception:
                    logger.exception("Reaction rule %s failed while handling %s", rule.id, event.name)
                    self._record_diagnostic("scheduler_error", event=event, rule=rule, reason="exception")

    def _rejection_reason(self, rule: ReactionRuleDefinition, event: ReactionEvent) -> str:
        if canonical_trigger_name(rule.trigger) != canonical_trigger_name(event.name):
            return "trigger_mismatch"
        if rule.source not in (event.source, "any"):
            return "source_mismatch"
        if event.phase not in ("start", "update", "end", "manual"):
            return "unsupported_phase"
        # End events must close hold/toggle state even when confidence has fallen
        # below threshold or the rule was disabled while the gesture was active.
        if event.phase == "end":
            return ""
        if not rule.enabled:
            return "rule_disabled"
        metadata = dict(event.metadata)
        if event.confidence < rule.threshold:
            return "confidence_below_threshold"
        try:
            if any(float(metadata.get(key, "-inf")) < threshold for key, threshold in rule.conditions):
                return "condition_not_met"
        except (TypeError, ValueError):
            return "condition_value_invalid"
        return ""

    def _handle_event(self, rule: ReactionRuleDefinition, event: ReactionEvent) -> None:
        reason = self._rejection_reason(rule, event)
        if reason:
            self._record_diagnostic("event_rejected", event=event, rule=rule, reason=reason)
            if event.phase == "end":
                self._pending_since.pop(rule.id, None)
            return
        self._record_diagnostic("event_matched", event=event, rule=rule)
        activation = rule.activation
        if event.phase == "manual":
            self._fire(rule, event.timestamp, manual=True)
            return
        if event.phase == "start":
            self._pending_since[rule.id] = event.timestamp
            if activation == "on_release":
                self._record_diagnostic("trigger_deferred", event=event, rule=rule, reason="waiting_for_release")
            elif rule.minimum_duration > 0:
                self._record_diagnostic("trigger_deferred", event=event, rule=rule, reason="minimum_duration")
            elif self._fire(rule, event.timestamp):
                self._fired_in_current.add(rule.id)
            return
        if event.phase == "update":
            since = self._pending_since.get(rule.id)
            if since is None:
                # The START may have arrived while this rule was disabled or
                # below threshold. A qualified sustained UPDATE becomes the
                # first eligible observation instead of being silently lost.
                since = event.timestamp
                self._pending_since[rule.id] = since
                self._record_diagnostic(
                    "trigger_resumed", event=event, rule=rule, reason="qualified_update_without_start",
                )
            if activation == "on_release":
                self._record_diagnostic("trigger_deferred", event=event, rule=rule, reason="waiting_for_release")
            elif rule.id not in self._fired_in_current:
                if event.timestamp - since < rule.minimum_duration:
                    self._record_diagnostic("trigger_deferred", event=event, rule=rule, reason="minimum_duration")
                elif self._fire(rule, event.timestamp):
                    self._fired_in_current.add(rule.id)
            return
        if event.phase == "end":
            since = self._pending_since.pop(rule.id, None)
            self._fired_in_current.discard(rule.id)
            if activation == "while_active":
                if rule.id in self._active_triggers:
                    self._active_triggers.remove(rule.id)
                    self.emit(EffectCommand(
                        "stop", rule.id, event.timestamp, priority=rule.priority,
                        generation=self._generation,
                    ))
            elif activation == "on_release":
                if since is None:
                    self._record_diagnostic("trigger_rejected", event=event, rule=rule, reason="release_without_active_event")
                elif event.timestamp - since >= rule.minimum_duration:
                    self._fire(rule, event.timestamp)
                else:
                    self._record_diagnostic("trigger_rejected", event=event, rule=rule, reason="minimum_duration")

    def _fire(self, rule: ReactionRuleDefinition, timestamp: float, *, manual: bool = False) -> bool:
        if (
            timestamp - self._last_fired.get(rule.id, -1e9) < rule.cooldown
            and not manual
            and rule.activation != "while_active"
        ):
            self._record_diagnostic("trigger_rejected", rule=rule, reason="cooldown")
            return False
        self._last_fired[rule.id] = timestamp
        if rule.activation == "on_release" and not manual:
            action = "start"
        elif rule.activation == "while_active" and not manual:
            self._active_triggers.add(rule.id)
            action = "start"
        elif rule.activation == "toggle" and not manual:
            if rule.id in self._active_toggles:
                self._active_toggles.remove(rule.id)
                action = "stop"
            else:
                self._active_toggles.add(rule.id)
                action = "start"
        else:
            action = "start"
        candidates = list(rule.random_asset_ids)
        if rule.collection_id:
            candidates.extend(self.collection_assets(rule.collection_id))
        asset_id = self.rng.choice(candidates) if candidates else None
        self.emit(EffectCommand(
            action,
            rule.id,
            timestamp,
            priority=rule.priority,
            duration=rule.playback_duration,
            effects=rule.effects,
            asset_id=asset_id,
            loop=rule.activation == "loop",
            retrigger=rule.retrigger,
            generation=self._generation,
        ))
        self._record_diagnostic("command_emitted", rule=rule, reason="manual" if manual else "automatic", detail=f"action={action}, asset_id={asset_id or 'none'}")
        return True

    def close(self) -> None:
        self._stop.set()
        self._thread.join(timeout=2.0)
        self.emergency_stop()
