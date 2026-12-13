"""The opponent_carry start and reward: the settings load, reach the core, and are refused without an
opponent. Their behaviour is tested in Rust (`carry_starts`, `custom::library::opponent_carry`)."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from nitro import _core
from nitro.config.loader import ConfigError, parse_toml
from nitro.config.schema import NitroConfig
from nitro.config.state_setters import OpponentCarry
from nitro.envs import core_settings

ROOT = Path(__file__).parents[1]

CARRY = """
[[rewards]]
name = "opponent_carry"
weight = 10
under_weight = 0.5

[[state_setters]]
name = "opponent_carry"
weight = 1
roof_share = 0.6
max_speed = 500
"""


def parse(text: str) -> NitroConfig:
    return parse_toml(text, NitroConfig, file=Path("own.toml"), base_dir=ROOT)


def test_the_carry_start_and_reward_load_and_reach_the_core() -> None:
    config = parse(CARRY)
    (start,) = config.state_setters
    assert isinstance(start, OpponentCarry) and start.roof_share == 0.6 and start.max_speed == 500
    sent = json.loads(core_settings(config))
    expected = {"name": "opponent_carry", "roof_share": 0.6, "max_speed": 500.0}
    assert sent["state_setters"][0]["kind"] == expected
    assert _core.observation_layout(core_settings(config))[0] > 0, "the core made the start and the reward"


def test_the_carry_start_needs_an_opponent_and_sane_values() -> None:
    with pytest.raises(ConfigError) as info:
        parse(CARRY + "\n[env]\nopponents = false\n")
    assert {i.path: i.message for i in info.value.issues} == {
        "state_setters": "the opponent_carry start needs an opponent (env.opponents = true)"
    }
    with pytest.raises(ConfigError):
        parse(CARRY.replace("roof_share = 0.6", "roof_share = 1.5"))
