"""What a reward keeps on `self` from step to step, and one whole step of it: the pay as a formula, and for
each value kept how it starts and what it becomes.

The step is read again and again until what it was given fits what it leaves: a value that only ever repeats
the state (`self.prev_state = state`) becomes the state of the step before; a number that is counted or chosen
becomes a variable."""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any

from nitro.reward_reader import formula as fo
from nitro.reward_reader.formula import ONE, VECTOR, ZERO, Node, kept, num
from nitro.reward_reader.reader import ME, Flow, Reader, canonical, leaves, mentions, numeric, place, same
from nitro.reward_reader.values import (
    MISSING,
    Agents,
    Body,
    Car,
    CarTable,
    Class,
    Either,
    Function,
    Instance,
    Maybe,
    NotRead,
    State,
    Ticks,
    Unread,
)

ROUNDS = 12


@dataclass
class Kept:
    """One variable: a number (a direction is three)."""

    name: str
    start: float
    next: Node


@dataclass
class Step:
    pay: Node
    kept: list[Kept] = field(default_factory=list)


def earlier(value: Any) -> Any:
    """`value` as it was at the step before; None when that has no short form."""
    if isinstance(value, (State, Car, Body, CarTable)):
        import dataclasses

        return None if value.past else dataclasses.replace(value, past=True)
    if isinstance(value, Ticks):
        return None if value.past else Ticks(True)
    if isinstance(value, Node):
        return _earlier(value)
    if isinstance(value, (bool, int, float)):
        return value
    if isinstance(value, Either):
        when, a, b = _earlier(value.when), earlier(value.a), earlier(value.b)
        return None if when is None or a is None or b is None else Either(when, a, b)
    return None


def _earlier(a: Node) -> Node | None:
    if a.events or a.memory or a.past or any(p.op == "over" for p in a.parts()):
        return None if a.events or a.memory or a.past else fo.prev(a)
    return _each_word(a)


def _each_word(a: Node) -> Node:
    if a.op == "word":
        return a if a.args[0] == "me.team" else fo.prev(a)  # a car never changes its team
    return Node(a.op, tuple(_each_word(p) if isinstance(p, Node) else p for p in a.args), a.type, a.truth)


def names_step(second: bool, me: Instance, reader: Reader, flow: Flow, first: bool) -> Any:
    """Calls the reward's reset (`first`) or its pay, as RLGym 1 or 2 does."""
    empty = Unread("RLGym's shared_info")
    if first:
        given = [Agents(), State(), empty] if second else [State()]
        try:
            func = reader.of_class(me.cls, "reset", flow, me)
        except NotRead as err:
            if err.why.startswith("'reset' is not set"):
                return None
            raise
        return reader.apply(func, given, {}, flow)
    if second:
        ended = Unread("whether the game has ended (is_terminated, is_truncated)")
        func = reader.of_class(me.cls, "get_rewards", flow, me)
        return reader.apply(func, [Agents(), State(), ended, ended, empty], {}, flow)
    func = reader.of_class(me.cls, "get_reward", flow, me)
    return reader.apply(func, [Car("me"), State(), Unread("the last controls (previous_action)")], {}, flow)


class Keeper:
    def __init__(self, reader: Reader, me: Instance, flow: Flow, second: bool) -> None:
        self.reader, self.me, self.second = reader, me, second
        self.flow = flow
        self.taken: dict[str, tuple[Any, ...]] = {}

    def name(self, path: tuple[Any, ...], more: str = "") -> str:
        """A variable's name from where the value is kept (`self.last_touch[agent]` -> last_touch)."""
        attribute = path[1][1]
        plain = re.sub(r"[^a-z0-9]+", "_", str(attribute).lower()).strip("_") or "kept"
        extra = [str(p[1]) for p in path[2:] if isinstance(p, tuple) and not hasattr(p[1], "who")]
        base = re.sub(r"[^a-z0-9_]+", "_", "_".join([plain, *extra]).lower())
        if not base[0].isalpha():
            base = f"kept_{base}"
        if base in RESERVED:
            base += "_kept"
        wanted, n = base, 2
        while self.taken.get(wanted, path) != path:
            wanted, n = f"{base}_{n}", n + 1
        self.taken[wanted] = path
        return wanted + more

    def step(self) -> Step:
        names_step(self.second, self.me, self.reader, self.flow, True)
        start = {k: v for k, v in leaves(Flow({}, self.flow.store)).items()}
        modes: dict[tuple[Any, ...], tuple[str, Any]] = {}
        for _ in range(ROUNDS):
            flow = Flow({}, dict(self.flow.store))
            entry: dict[tuple[Any, ...], Any] = {}
            for path in {**start, **modes}:
                entry[path] = self.entry(path, start.get(path, MISSING), modes.get(path))
                if not same(entry[path], start.get(path, MISSING)):
                    place(flow, path, entry[path])
            answer = names_step(self.second, self.me, self.reader, flow, False)
            end = leaves(Flow({}, flow.store))
            if self.settle(start, entry, end, modes):
                return self.finish(answer, start, end, modes)
        raise NotRead("what the reward keeps from step to step has no formula")

    def entry(self, path: tuple[Any, ...], first: Any, mode: tuple[str, Any] | None) -> Any:
        """What the value holds when a step begins."""
        if path[-1] in ("table", "set"):
            return first
        if mode is None:
            before = earlier(first)
            return first if before is None or isinstance(first, (bool, int, float)) else before
        kind, shape = mode
        if kind == "unread":
            return Unread(shape)
        if kind == "same":  # not there at first, then the state of the step before
            return Maybe(kept("begun", True), earlier(shape))
        vector, absent, truth, begins = shape
        name = self.name(path)
        value: Any = fo.vector(*(kept(f"{name}_{axis}") for axis in "xyz")) if vector else kept(name, truth)
        if begins:  # it starts as something of the game's first state
            value = fo.choose(kept("begun", True), value, earlier(canonical(first)))
        return Maybe(kept(f"{name}_there", True), value) if absent else value

    def settle(
        self,
        start: dict[tuple[Any, ...], Any],
        entry: dict[tuple[Any, ...], Any],
        end: dict[tuple[Any, ...], Any],
        modes: dict[tuple[Any, ...], tuple[str, Any]],
    ) -> bool:
        """Whether every value left behind fits what was given; `modes` is corrected where it does not."""
        good = True
        for path in {**start, **end}:
            if path[-1] in ("table", "set"):
                continue
            into = isinstance(path[-1], tuple) and path[-1][0] == "in"
            first = start.get(path, ZERO if into else MISSING)
            given, left = entry.get(path, first), end.get(path, first)
            mode = modes.get(path)
            if mode is not None and mode[0] == "unread":
                continue
            if mode is None:
                changes = earlier(first)
                still = same(left, given)
                if changes is None or isinstance(first, (bool, int, float)):
                    if still:
                        continue
                elif same(left, first):  # it follows the state
                    continue
            elif mode[0] == "same" and same(left, mode[1]):
                continue
            good = self.correct(path, first, left, mode, modes) and good
        return good

    def correct(
        self,
        path: tuple[Any, ...],
        first: Any,
        left: Any,
        mode: tuple[str, Any] | None,
        modes: dict[tuple[Any, ...], tuple[str, Any]],
    ) -> bool:
        """Chooses how the value is kept; true when that is what it was already."""
        nothing = first is None or first is MISSING
        if (
            nothing
            and mode is None
            and not isinstance(left, (Maybe, bool, int, float))
            and earlier(left) is not None
        ):
            modes[path] = ("same", left)
            return False
        inner = left.value if isinstance(left, Maybe) else left
        absent = nothing or isinstance(left, Maybe) or left is None or left is MISSING
        old = mode[1] if mode is not None and mode[0] == "variable" else None
        if inner is None or inner is MISSING:
            inner = ZERO if old is None or not old[0] else fo.vector(ZERO, ZERO, ZERO)
        if hasattr(inner, "who") and type(inner).__name__ == "Team":
            inner = self.reader.number(inner)
        if isinstance(inner, (list, tuple)) and len(inner) == 3 and all(numeric(x) for x in inner):
            inner = self.reader.direction(inner)
        starts = canonical(first) if numeric(first) else None
        if isinstance(first, (list, tuple)) and len(first) == 3 and all(numeric(x) for x in first):
            starts = self.reader.direction(first)
        if not numeric(inner) or (starts is None and not nothing):
            what = (
                "a list that changes from step to step"
                if isinstance(left, (list, tuple))
                else ("a value kept from an earlier step that is no number or direction")
            )
            modes[path] = ("unread", what)
            return False
        node = canonical(inner)
        vector = node.type == VECTOR
        truth = node.truth and (starts is None or starts in (ZERO, ONE))
        begins = starts is not None and starts.number is None and fo.plain(starts) is None
        shape = (vector, absent, truth, begins)
        if old is not None:  # never back: what one round needs, the next keeps
            shape = (vector or old[0], absent or old[1], truth and old[2], begins or old[3])
        if mode == ("variable", shape):
            return True
        modes[path] = ("variable", shape)
        return False

    def finish(
        self,
        answer: Any,
        start: dict[tuple[Any, ...], Any],
        end: dict[tuple[Any, ...], Any],
        modes: dict[tuple[Any, ...], tuple[str, Any]],
    ) -> Step:
        pay = self.pay(answer)
        ready: dict[str, Kept] = {"begun": Kept("begun", 0.0, ONE)}
        for path, (kind, shape) in modes.items():
            if kind != "variable":
                continue
            vector, absent, _, _ = shape
            name = self.name(path)
            into = isinstance(path[-1], tuple) and path[-1][0] == "in"
            first = start.get(path, ZERO if into else MISSING)
            left = end.get(path, first)
            there = left.has if isinstance(left, Maybe) else num(left is not None and left is not MISSING)
            value = left.value if isinstance(left, Maybe) else left
            if value is None or value is MISSING:
                value = fo.vector(ZERO, ZERO, ZERO) if vector else ZERO
            value = self.reader.direction(value) if vector else self.reader.number(value)
            if absent:
                ready[f"{name}_there"] = Kept(
                    f"{name}_there", float(first is not None and first is not MISSING), there
                )
            begun = canonical(first) if numeric(first) else None
            if vector:
                opening = self.reader.direction(first) if isinstance(first, (list, tuple, Node)) else None
                at = (fo.plain(opening) if opening is not None else None) or (0.0, 0.0, 0.0)
                for axis, letter in enumerate("xyz"):
                    ready[f"{name}_{letter}"] = Kept(f"{name}_{letter}", at[axis], fo.component(value, axis))
            else:
                ready[name] = Kept(name, (begun.number or 0.0) if begun is not None else 0.0, value)
            holder = any(isinstance(p, tuple) and p[1] == ME for p in path[2:])
            if not holder and (mentions(value, "me.") or mentions(value, "it.")):
                self.reader.note(
                    f"self.{path[1][1]} is kept for each car on its own here; in RLGym all the cars share it."
                )
        step = Step(pay, self.needed(pay, ready))
        if any(fo.counted(p) for root in (pay, *(k.next for k in step.kept)) for p in root.parts()):
            self.reader.note("The number of touches in a step counts here as one touch or none.")
        return step

    def pay(self, answer: Any) -> Node:
        if self.second:
            if isinstance(answer, Maybe):
                answer = answer.value
            if not isinstance(answer, dict):
                raise NotRead("get_rewards does not give back a table with each car's reward")
            answer = answer.get(ME, 0)
        if isinstance(answer, Maybe):
            answer = self.reader.pick(answer.has, answer.value, 0)
        if answer is None or answer is MISSING:
            raise NotRead("the reward gives nothing back")
        return self.reader.number(answer)

    @staticmethod
    def needed(pay: Node, ready: dict[str, Kept]) -> list[Kept]:
        """Only the variables the pay needs, in the order they were met."""
        wanted: set[str] = set()
        todo = [pay]
        while todo:
            for part in todo.pop().parts():
                if part.op == "kept" and part.args[0] not in wanted:
                    wanted.add(part.args[0])
                    todo.append(ready[part.args[0]].next)
        return [k for name, k in ready.items() if name in wanted]


# Names the formula language has itself (expr.rs, `reserved`).
_RESERVED = """and or not me mate opp it ball pi begun dt goal concede kickoff has_mate has_opp own_goal
opp_goal own_net opp_net if min max clamp abs sign sqrt pow exp log decay dot cross dist angle
length norm flat local vec nearest_pad nearest_big_pad prev delta since held count once
sum_mates sum_opps min_mates min_opps max_mates max_opps count_mates count_opps"""
RESERVED = frozenset(_RESERVED.split())


def uses_second(cls: Class, line: list[Class]) -> bool:
    """Whether the class is RLGym 2's kind."""
    methods = {n.name for c in line for n in c.node.body if hasattr(n, "name")}
    return "get_rewards" in methods


def needs_final(line: list[Class]) -> Function | None:
    """The class's own `get_final_reward`, when it does more than call `get_reward`."""
    import ast

    for c in line:
        for n in c.node.body:
            if isinstance(n, ast.FunctionDef) and n.name == "get_final_reward":
                code = ast.dump(ast.Module(n.body, []))
                if "'get_reward'" in code or "NotImplementedError" in code:
                    return None
                return Function(n.name, c.file, n, c)
    return None
