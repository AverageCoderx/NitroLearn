"""What the names in a reward's code stand for while it is read: cars, the ball, the game, lists of cars."""

from __future__ import annotations

import ast
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

from nitro.reward_reader.formula import Node

Who = str | int  # "me", "it", "mate" or "opp" in a formula; a car's number when real states are played


class NotRead(Exception):
    """A part of the code that has no formula: what it is, in plain words, and its line."""

    def __init__(self, why: str, line: int = 0) -> None:
        super().__init__(why)
        self.why, self.line = why, line


class _Missing:
    def __repr__(self) -> str:
        return "missing"

    def __deepcopy__(self, _: Any) -> _Missing:
        return self


class Array(list[Any]):
    """A numpy array of anything but a position: its sums go number by number, a plain list's join."""


MISSING = _Missing()  # a key a dict does not have, a name not set yet


@dataclass(frozen=True)
class State:
    past: bool = False


@dataclass(frozen=True)
class Car:
    who: Who
    past: bool = False


@dataclass(frozen=True)
class Body:
    """A car's or the ball's position, speeds and directions; `turned`: the field turned half a turn."""

    who: Who  # "ball" too
    past: bool = False
    turned: bool = False


@dataclass(frozen=True)
class CarId:
    who: Who


@dataclass(frozen=True)
class Team:
    who: Who
    past: bool = False


@dataclass(frozen=True)
class Scored:
    """RLGym 2's `scoring_team`: the team that scored in this step, or None."""


@dataclass(frozen=True)
class LastTouch:
    """RLGym 1's `last_touch`: the id of the car that touched the ball last."""


@dataclass(frozen=True)
class Victim:
    """RLGym 2's `bump_victim_id`; only whether there is one can be asked."""

    who: Who


@dataclass(frozen=True)
class Events:
    """GigaLearn's `eventState`: what a player did in this step."""

    who: Who


class Table(dict[Any, Any]):
    """C++'s map: a key that is not there reads as 0."""


@dataclass(frozen=True)
class Ticks:
    past: bool = False


@dataclass(frozen=True)
class Agents:
    """RLGym 2's list of the cars to pay."""


@dataclass(frozen=True)
class CarTable:
    """RLGym 2's `state.cars`."""

    past: bool = False


@dataclass(frozen=True)
class Part:
    """Cars of a list: which (`me`, `mates`, `opps`, or `one` value that is no loop), when each is in it, and
    its value, with `it` for the car."""

    whom: str
    when: Node
    value: Any


@dataclass(frozen=True)
class Bag:
    """A list with something for each car, whose length depends on the game."""

    parts: tuple[Part, ...]


@dataclass(frozen=True)
class Maybe:
    """A value that is there only when `has` holds, else None (or a key that is not there)."""

    has: Node
    value: Any


@dataclass(frozen=True)
class Either:
    """One of two things that are no numbers, by a condition."""

    when: Node
    a: Any
    b: Any


@dataclass(frozen=True)
class Marked:
    """A set of cars: for each car asked about, whether it is in."""

    cars: tuple[tuple[Any, Node], ...]


@dataclass(frozen=True)
class Unread:
    """Something the reader met but cannot use; it is only a problem when the reward does."""

    what: str


@dataclass(frozen=True)
class Module:
    name: str


@dataclass(eq=False)
class File:
    """One of the project's Python files."""

    name: str
    text: str
    tree: ast.Module
    names: dict[str, Any]
    imports: dict[str, str]  # name -> dotted path
    shift: int = 0  # lines put before what somebody pasted
    cpp: bool = False  # GigaLearn's C++ (`cpp.py`)


@dataclass(eq=False)
class Class:
    name: str
    file: File
    node: ast.ClassDef


@dataclass(eq=False)
class Function:
    name: str
    file: File
    node: ast.FunctionDef | ast.Lambda
    owner: Class | None = None
    me: Any = None  # the object it was read from
    closure: dict[str, Any] | None = None


@dataclass(eq=False)
class Instance:
    cls: Class
    number: int


@dataclass(frozen=True)
class Native:
    """A function of numpy, math or RLGym."""

    name: str
    run: Callable[..., Any]
