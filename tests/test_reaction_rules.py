from __future__ import annotations

import random
import threading
import time

from kinetic.reaction_rules import (
    EffectCommand,
    EffectSpec,
    ReactionEngine,
    ReactionRuleDefinition,
    ReactionRuleStore,
)
from kinetic.reactions import ReactionEvent


def wait_for(commands: list[EffectCommand], count: int) -> None:
    deadline = time.monotonic() + 1
    while len(commands) < count and time.monotonic() < deadline:
        time.sleep(0.005)


def test_random_asset_rule_emits_effect_and_store_round_trips(tmp_path) -> None:
    rule = ReactionRuleDefinition(
        id="laugh",
        name="Laughter meme",
        enabled=True,
        trigger="laughter",
        source="expression",
        activation="random_selection",
        random_asset_ids=("meme-a", "meme-b"),
        effects=(EffectSpec("overlay", anchor="face"),),
    )
    store = ReactionRuleStore(tmp_path / "reactions.json")
    store.save([rule])
    assert store.load() == [rule]

    commands: list[EffectCommand] = []
    engine = ReactionEngine([rule], commands.append, rng=random.Random(2))
    try:
        engine.publish(ReactionEvent("laughter", "expression", "start", 1.0, 0.9))
        wait_for(commands, 1)
        assert len(commands) == 1
        assert commands[0].action == "start"
        assert commands[0].asset_id in rule.random_asset_ids
    finally:
        engine.close()


def test_while_active_stops_effect_without_waiting_for_cooldown() -> None:
    rule = ReactionRuleDefinition(
        "peace", "Peace overlay", True, "peace", activation="while_active", cooldown=20,
        effects=(EffectSpec("overlay"),),
    )
    commands: list[EffectCommand] = []
    engine = ReactionEngine([rule], commands.append)
    try:
        engine.publish(ReactionEvent("peace", "gesture", "start", 1.0))
        engine.publish(ReactionEvent("peace", "gesture", "end", 1.1))
        wait_for(commands, 2)
        assert [command.action for command in commands] == ["start", "stop"]
    finally:
        engine.close()


def test_minimum_duration_and_conditions_gate_rules() -> None:
    rule = ReactionRuleDefinition(
        "surprise", "Surprise zoom", True, "surprise", source="expression",
        minimum_duration=0.2, conditions=(("smile", 0.5),), effects=(EffectSpec("zoom"),),
    )
    commands: list[EffectCommand] = []
    engine = ReactionEngine([rule], commands.append)
    try:
        engine.publish(ReactionEvent("surprise", "expression", "start", 2.0, 0.9, (("smile", "0.7"),)))
        engine.publish(ReactionEvent("surprise", "expression", "update", 2.1, 0.9, (("smile", "0.7"),)))
        time.sleep(0.03)
        assert not commands
        engine.publish(ReactionEvent("surprise", "expression", "update", 2.25, 0.9, (("smile", "0.7"),)))
        wait_for(commands, 1)
        assert len(commands) == 1
    finally:
        engine.close()


def test_jaw_open_alias_matches_mouth_open_and_rejections_explain_why() -> None:
    rule = ReactionRuleDefinition(
        "mouth", "Open mouth", True, "mouth_open", source="expression", threshold=0.8,
        cooldown=0, effects=(EffectSpec("explosion"),),
    )
    commands: list[EffectCommand] = []
    engine = ReactionEngine([rule], commands.append)
    try:
        engine.publish(ReactionEvent("jawOpen", "expression", "start", 1.0, 0.9))
        engine.publish(ReactionEvent("mouth_open", "expression", "start", 2.0, 0.5))
        engine.publish(ReactionEvent("mouth_open", "gesture", "start", 3.0, 0.9))
        engine.publish(ReactionEvent("smile", "expression", "start", 4.0, 0.9))
        deadline = time.monotonic() + 1
        while time.monotonic() < deadline:
            diagnostics = engine.diagnostics
            counts = diagnostics["counts"]
            if (
                counts.get("event_rejected:confidence_below_threshold")
                and counts.get("event_rejected:source_mismatch")
                and counts.get("event_rejected:trigger_mismatch")
            ):
                break
            time.sleep(0.005)

        assert len(commands) == 1
        assert commands[0].rule_id == "mouth"
        counts = engine.diagnostics["counts"]
        assert counts["event_rejected:confidence_below_threshold"] == 1
        assert counts["event_rejected:source_mismatch"] == 1
        assert counts["event_rejected:trigger_mismatch"] == 1
        assert any(item.get("event") == "jawOpen" and item.get("stage") == "event_matched" for item in engine.diagnostics["recent"])
    finally:
        engine.close()


def test_emergency_stop_immediately_invalidates_all_effects() -> None:
    started = threading.Event()
    commands: list[EffectCommand] = []

    def emit(command: EffectCommand) -> None:
        commands.append(command)
        if command.action == "start":
            started.set()

    rule = ReactionRuleDefinition("x", "X", True, "x", effects=(EffectSpec("overlay"),))
    engine = ReactionEngine([rule], emit)
    try:
        engine.publish(ReactionEvent("x", "gesture", "start", 1.0))
        assert started.wait(1)
        engine.emergency_stop(1.05)
        assert commands[-1].action == "cancel_all"
        assert commands[-1].generation > commands[0].generation
    finally:
        engine.close()
