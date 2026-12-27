"""Runs reward classes written for RLGym as Python runs them, on NitroLearn's recorded games (`check.Games`):
stand-ins for the RLGym modules they import, and game states filled with the games' numbers. For the tests of
`nitro.reward_reader`, which must never need this."""

from __future__ import annotations

import importlib.util
import math
import sys
import types
from pathlib import Path
from typing import Any

import numpy as np

from nitro.reward_reader.check import STEPS, Games
from nitro.rlgym_reference import common_values
from nitro.rlgym_reference import math as rlgym_math
from nitro.rlgym_reference.game_state import GameState
from nitro.rlgym_reference.physics_object import PhysicsObject
from nitro.rlgym_reference.player_data import PlayerData

TURN = np.array([-1.0, -1.0, 1.0])


class Body2:
    """RLGym 2's PhysicsObject, as far as rewards read it."""

    def __init__(self, **values: Any) -> None:
        self.__dict__.update(values)

    def turned(self) -> Body2:
        return Body2(**{k: v * TURN for k, v in self.__dict__.items()})


class Base:
    def __init__(self) -> None:
        pass

    def __class_getitem__(cls, _: Any) -> type:
        return cls


def modules(second: bool) -> dict[str, types.ModuleType]:
    """The modules a project imports, by name."""
    out: dict[str, types.ModuleType] = {}

    def module(name: str, **names: Any) -> None:
        made = types.ModuleType(name)
        made.__dict__.update(names)
        made.__path__ = []
        out[name] = made

    constants = {k: v for k, v in vars(common_values).items() if k.isupper()}
    if second:
        constants |= {"BALL_RADIUS": 91.25, "TICKS_PER_SECOND": 120}
        module("rlgym")
        module("rlgym.api", RewardFunction=Base, AgentID=object, StateType=object, RewardType=object)
        module("rlgym.rocket_league")
        module("rlgym.rocket_league.common_values", **constants)
        module("rlgym.rocket_league.api", GameState=object, Car=object, PhysicsObject=object)
        module("rlgym.rocket_league.math", cosine_similarity=rlgym_math.cosine_similarity)
        out["rlgym.rocket_league"].common_values = out["rlgym.rocket_league.common_values"]  # type: ignore[attr-defined]
        return out
    for root in ("rlgym", "rlgym_sim"):
        module(root)
        module(f"{root}.utils", RewardFunction=Base, common_values=common_values, math=rlgym_math)
        module(f"{root}.utils.common_values", **constants)
        module(f"{root}.utils.math", **vars(rlgym_math))
        module(f"{root}.utils.gamestates", GameState=GameState, PlayerData=PlayerData)
        module(f"{root}.utils.reward_functions", RewardFunction=Base)
    return out


def load(file: Path, second: bool) -> dict[str, Any]:
    """Runs a project's file and gives its names."""
    before = dict(sys.modules)
    try:
        sys.modules.update(modules(second))
        sys.path.insert(0, str(file.parent))
        spec = importlib.util.spec_from_file_location(f"project_{file.stem}", file)
        assert spec is not None and spec.loader is not None
        made = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(made)
        return vars(made)
    finally:
        sys.path.remove(str(file.parent))
        for name in set(sys.modules) - set(before):
            del sys.modules[name]
        sys.modules.update(before)


class Tape:
    """The games' numbers as RLGym's game states."""

    def __init__(self, games: Games) -> None:
        self.games = games

    def number(self, word: str, step: int, arena: int, car: int, past: bool) -> float:
        name, dot, axis = word.partition("@")
        formula = (f"prev({name})" if past else name) + (f".{axis}" if dot else "")
        return float(self.games.value(formula)[step, arena, car])

    def vector(self, word: str, *at: Any) -> np.ndarray:
        return np.array([self.number(f"{word}@{axis}", *at) for axis in "xyz"])

    def first(self, step: int, arena: int, past: bool) -> GameState:
        """RLGym 1's; `past`: as the step before left it."""
        state = GameState()
        state.ball, state.inverted_ball = self.body1("ball", step, arena, 0, past)
        for car in range(self.games.cars):
            at = (step, arena, car, past)
            player = PlayerData()
            player.car_id = car + 1
            player.team_num = 0 if self.number("me.team", *at) > 0 else 1
            player.car_data, player.inverted_car_data = self.body1("me", *at)
            player.boost_amount = self.number("me.boost", *at) / 100
            player.on_ground = bool(self.number("me.on_ground", *at))
            player.is_demoed = bool(self.number("me.demoed", *at))
            player.has_flip = bool(self.number("me.has_flip", *at))
            player.has_jump = not self.number("me.jumped", *at)
            player.ball_touched = not past and bool(self.number("me.touch", *at))
            if not past and self.number("me.last_touch", *at):
                state.last_touch = player.car_id
            state.players.append(player)
        return state

    def body1(self, who: str, *at: Any) -> tuple[PhysicsObject, PhysicsObject]:
        speeds = [self.vector(f"{who}.{name}", *at) for name in ("pos", "vel", "angvel")]
        turns = [self.vector(f"me.{n}", *at) for n in ("forward", "right", "up")] if who == "me" else []
        out = []
        for turn in (np.ones(3), TURN):
            body = PhysicsObject(*(s * turn for s in speeds[:1]))
            body.linear_velocity, body.angular_velocity = speeds[1] * turn, speeds[2] * turn
            if turns:
                body._rotation_mtx = np.stack([t * turn for t in turns], axis=1)
                body._has_computed_rot_mtx = True
            out.append(body)
        return out[0], out[1]

    def second(self, step: int, arena: int, past: bool) -> Any:
        """RLGym 2's; the cars are called "car 0" and on."""
        cars = {}
        for car in range(self.games.cars):
            at = (step, arena, car, past)
            body = Body2(**{long: self.vector(f"me.{short}", *at) for long, short in BODY.items()})
            blue = self.number("me.team", *at) > 0
            cars[f"car {car}"] = types.SimpleNamespace(
                physics=body,
                inverted_physics=body.turned(),
                team_num=0 if blue else 1,
                is_blue=blue,
                is_orange=not blue,
                ball_touches=0 if past else int(self.number("me.touch", *at)),
                boost_amount=self.number("me.boost", *at),
                **{long: bool(self.number(f"me.{short}", *at)) for long, short in FLAGS.items()},
            )
        ball = Body2(**{k: self.vector(f"ball.{v}", step, arena, 0, past) for k, v in list(BODY.items())[:3]})
        goals = [0.0] * 2 if past else [self.number(w, step, arena, 0, False) for w in ("goal", "concede")]
        scoring = None if not any(goals) else 0 if goals[0] else 1  # car 0 is Blue
        return types.SimpleNamespace(
            cars=cars,
            ball=ball,
            inverted_ball=ball.turned(),
            goal_scored=any(goals),
            scoring_team=scoring,
            tick_count=(step + (0 if past else 1)) * self.games.tick_skip,
        )


BODY = {
    "position": "pos",
    "linear_velocity": "vel",
    "angular_velocity": "angvel",
    "forward": "forward",
    "right": "right",
    "up": "up",
}
FLAGS = {
    "on_ground": "on_ground",
    "has_flip": "has_flip",
    "has_jumped": "jumped",
    "has_flipped": "flipped",
    "has_double_jumped": "double_jumped",
    "is_flipping": "flipping",
    "is_boosting": "boosting",
    "is_supersonic": "supersonic",
    "is_demoed": "demoed",
}


def run(games: Games, made: type, second: bool, arenas: list[int]) -> np.ndarray:
    """What objects of class `made` pay in those games when Python runs them, nan elsewhere."""
    tape = Tape(games)
    out = np.full((STEPS, games.ended.shape[1], games.cars), math.nan)
    for arena in arenas:
        reward: Any = None
        for step in range(STEPS):
            if step == 0 or games.ended[step - 1, arena]:
                reward = made()
                start = tape.second(step, arena, True) if second else tape.first(step, arena, True)
                reward.reset(list(start.cars), start, {}) if second else reward.reset(start)
            if second:
                state = tape.second(step, arena, False)
                none = dict.fromkeys(state.cars, False)
                paid = reward.get_rewards(list(state.cars), state, none, none, {})
                out[step, arena] = [paid[f"car {car}"] for car in range(games.cars)]
            else:
                now = tape.first(step, arena, False)
                out[step, arena] = [reward.get_reward(p, now, np.zeros(8)) for p in now.players]
    return out
