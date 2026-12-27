"""Whether a turned reward pays what the original does: real games are played, the original code is worked
through with their numbers (the reader again, but as Python itself would go), and the finished formula is
paid by the core on the same steps. The project's code is not run here either."""

from __future__ import annotations

import dataclasses
import math
import os
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np

from nitro.reward_reader import formula as fo
from nitro.reward_reader.formula import VECTORS, Node, num
from nitro.reward_reader.reader import Flow, leaves, place
from nitro.reward_reader.translate import Project, Turned
from nitro.reward_reader.values import (
    Agents,
    Body,
    Car,
    CarId,
    CarTable,
    Class,
    NotRead,
    State,
    Ticks,
    Unread,
    Who,
)

if TYPE_CHECKING:
    from nitro.envs import EnvPool

ARENAS = 48  # games played, of which the busiest are compared
LOOKED_AT = 10
STEPS = 120
HOLD = 4  # decisions an action is held, so that cars get somewhere
CLOSE = 2e-3  # of what the reward pays: the core counts in 32-bit numbers

GAMES = """
[env]
team_size = {size}
num_arenas = {arenas}
groups = 1
threads = {threads}
tick_skip = {skip}
action_delay = 0
observation = "native"

[[state_setters]]
name = "kickoff"
weight = 1

[[state_setters]]
name = "random"
weight = 1

[[state_setters]]
name = "ball_touch"
weight = 4
min_distance_uu = 250
max_distance_uu = 900

[[state_setters]]
name = "fifty_fifty"
weight = 3

[[state_setters]]
name = "aerial_ball"
weight = 3
min_height_uu = 300
max_height_uu = 500

[[state_setters]]
name = "shot"
weight = 1

[terminals]
max_episode_seconds = 4
"""


@dataclass
class Checked:
    """How the two compare over the steps where both could be worked out."""

    moments: int
    paid: int  # moments at which the original paid something
    largest: float  # largest difference
    size: float  # the largest payment, for scale
    problem: str = ""

    @property
    def same(self) -> bool:
        return not self.problem and self.paid > 0 and self.largest <= CLOSE * max(self.size, 1e-3)


class Games:
    """The same few games again and again, each time paying another formula: what every car and the ball did
    at every step, as the core sees it."""

    def __init__(
        self, team_size: int = 1, tick_skip: int = 8, seed: int = 0, meshes: Path | None = None
    ) -> None:
        self.team_size, self.tick_skip, self.seed, self.meshes = team_size, tick_skip, seed, meshes
        self.cars = team_size * 2
        self.known: dict[str, np.ndarray] = {}

    def config(self, rewards: list[dict[str, Any]]) -> Any:
        import tomllib

        from nitro.config.loader import from_plain
        from nitro.config.schema import NitroConfig

        table = tomllib.loads(
            GAMES.format(
                size=self.team_size, arenas=ARENAS, skip=self.tick_skip, threads=min(4, os.cpu_count() or 1)
            )
        )
        table["rewards"] = rewards
        table["run"] = {"seed": self.seed}
        if self.meshes is not None:
            table["paths"] = {"collision_meshes": str(self.meshes)}
        return from_plain(table, NitroConfig, what="the check's games", base_dir=Path.cwd())

    def pay(self, rewards: list[dict[str, Any]]) -> np.ndarray:
        """What each car earned at each step, [steps, arenas, cars], from the rewards given."""
        from nitro.envs import EnvPool

        pool = EnvPool(self.config(rewards), pin_memory=False)
        out = np.zeros((STEPS, ARENAS, self.cars), dtype=np.float64)
        self.ended = np.zeros((STEPS, ARENAS), dtype=bool)
        for at, chosen in enumerate(self.actions(pool)):
            out[at] = chosen.reshape(ARENAS, self.cars)
        return out

    def actions(self, pool: EnvPool) -> Any:
        import torch

        tensors = pool.groups[0]
        for arena in range(ARENAS):  # most cars go for the ball, so that things happen
            for team, script in enumerate(_SCRIPTS[arena % len(_SCRIPTS)]):
                if script:
                    pool.set_scripted(arena, team, script)
        generator = torch.Generator().manual_seed(self.seed)
        held = torch.zeros_like(tensors.actions)
        for at in range(STEPS):
            fresh = torch.multinomial(tensors.mask.float() + 1e-12, 1, generator=generator).flatten().int()
            allowed = tensors.mask.gather(1, held.long()[:, None]).flatten()
            keep = allowed if at % HOLD else torch.zeros_like(allowed)
            held = torch.where(keep, held, fresh)
            tensors.actions.copy_(held)
            pool.step(0)
            pool.wait(0)
            over = tensors.terminal | tensors.truncated
            self.ended[at] = over.numpy().reshape(ARENAS, self.cars)[:, 0]
            yield tensors.reward.numpy().copy()

    def busiest(self) -> list[int]:
        """The games in which most happened: the ones to compare."""
        words = ("me.touch", "me.flip", "goal", "me.bump", "me.regained_flip")
        happened = np.sum([self.value(w) for w in words], axis=0)
        kinds = (happened > 0).sum(axis=(0, 2)) + 3 * (self.value("me.touch") > 0).sum(axis=(0, 2))
        return sorted(np.argsort(-kinds, kind="stable")[:LOOKED_AT].tolist())

    def value(self, formula: str) -> np.ndarray:
        """A formula's number for every car at every step."""
        if formula not in self.known:
            # Paid by an event-like term, so nothing is scaled: `me.touch * 0` makes it one.
            term = {"value": f"{formula} + 0 * me.touch"}
            self.known[formula] = self.pay(
                [{"name": "built", "title": "seen", "weight": 1.0, "terms": [term]}]
            )
        return self.known[formula]


_SCRIPTS = (("chaser", None), (None, "chaser"), ("chaser", "chaser"), ("aerial", "chaser"), (None, None))


class Seen:
    """One arena at one step, for the reader (`reader.World`)."""

    def __init__(self, games: Games) -> None:
        self.games = games
        self.arena = self.step = 0

    def cars(self) -> list[int]:
        return list(range(self.games.cars))

    def read(self, who: Who, name: str, past: bool) -> Node:
        car = who if isinstance(who, int) else 0
        prefix = "" if name in ("goal", "concede", "dt") else "ball." if who == "ball" else "me."

        def at(part: str) -> float:
            word = f"{prefix}{name}"
            seen = self.games.value((f"prev({word})" if past else word) + part)
            return float(seen[self.step, self.arena, car])

        if name in VECTORS:
            return fo.vector(*(num(at(f".{axis}")) for axis in "xyz"))
        return num(at(""))


def original(games: Games, files: Project, cls: Class, args: Any, kwargs: Any, own: bool) -> np.ndarray:
    """What the code itself pays at every step (nan where it gives no number, as at 0 / 0). `own`: every car
    has a copy of the reward to itself, as the formula has."""
    seen = Seen(games)
    out = np.full((STEPS, ARENAS, games.cars), np.nan)
    games.value("me.touch")
    ended = games.ended
    empty = Unread("RLGym's shared_info")
    over = Unread("whether the game has ended (is_terminated, is_truncated)")
    last = Unread("the last controls (previous_action)")
    for arena in games.busiest():
        seen.arena = arena
        copies: list[Any] = []
        for step in range(STEPS):
            seen.step = step
            if step == 0 or ended[step - 1, arena]:
                copies = []
                for _ in range(games.cars if own else 1):
                    reader = files.reader(seen)
                    me, flow = files.instance(reader, cls, args, kwargs)
                    first = State(True)  # the state this step came from is the game's first
                    given = [Agents(), first, empty] if reader.second else [first]
                    _call(reader, me, "reset", given, flow)
                    copies.append((reader, me, flow))
            for number in range(len(copies)):
                reader, me, flow = copies[number]
                if reader.second:
                    paid = _call(reader, me, "get_rewards", [Agents(), State(), over, over, empty], flow)
                    for car in range(games.cars) if not own else [number]:
                        out[step, arena, car] = _number(reader, paid.get(CarId(car), 0))
                    continue
                for car in range(games.cars) if not own else [number]:
                    got = _call(reader, me, "get_reward", [Car(car), State(), last], flow)
                    out[step, arena, car] = _number(reader, got)
            for _, _, flow in copies:
                _age(flow)
    return out


def _age(flow: Flow) -> None:
    """After a step, the game a reward kept is the one of the step before."""
    for path, value in leaves(flow).items():
        if isinstance(value, (State, Car, Body, CarTable, Ticks)):
            old = Unread("a game of more than one step before")
            place(flow, path, old if value.past else dataclasses.replace(value, past=True))


def _number(reader: Any, value: Any) -> float:
    if value is None:
        return math.nan
    node = reader.number(value)
    return node.number if node.number is not None else math.nan


def _call(reader: Any, me: Any, name: str, args: list[Any], flow: Flow) -> Any:
    try:
        func = reader.of_class(me.cls, name, flow, me)
    except NotRead:
        if name == "reset":
            return None
        raise
    return reader.apply(func, args, {}, flow)


def check(
    games: Games, files: Project, cls: Class, turned: Turned, args: Any = (), kwargs: Any = None
) -> Checked:
    """Compares `turned` (made for these games' tick skip, weight 1) with its original."""
    assert turned.block is not None
    ours = games.pay([{**turned.block, "weight": 1.0}])
    own = any("on its own" in line for line in turned.close)
    try:
        theirs = original(games, files, cls, args, kwargs, own)
    except NotRead as err:
        return Checked(0, 0, 0.0, 0.0, err.why)
    fine = np.isfinite(theirs)
    apart = np.abs(ours - theirs)[fine]
    return Checked(
        int(fine.sum()),
        int((theirs[fine] != 0).sum()),
        float(apart.max(initial=0.0)),
        float(np.abs(theirs[fine]).max(initial=0.0)),
    )
