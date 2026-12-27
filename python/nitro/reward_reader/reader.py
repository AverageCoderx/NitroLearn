"""Works a reward's Python through without running it: every number becomes a formula of the game (`Node`), an
`if` becomes both answers with its condition, a loop over the cars a sum over mates and opponents, and what
the reward keeps on `self` its value at the step before. With `world` set (`check.py`) the same reader works
with the numbers of real games instead, as Python itself would."""

from __future__ import annotations

import ast
import dataclasses
import itertools
from collections.abc import Callable, Iterator
from dataclasses import dataclass
from typing import Any, Protocol

from nitro.reward_reader import formula as fo
from nitro.reward_reader.formula import NUMBER, ONE, VECTOR, ZERO, Node, num, word
from nitro.reward_reader.values import (
    MISSING,
    Agents,
    Array,
    Bag,
    Body,
    Car,
    CarId,
    CarTable,
    Class,
    Either,
    Events,
    File,
    Function,
    Instance,
    LastTouch,
    Marked,
    Maybe,
    Module,
    Native,
    NotRead,
    Part,
    Scored,
    State,
    Table,
    Team,
    Ticks,
    Unread,
    Victim,
    Who,
)

BIGGEST = 20_000  # parts of one value before the reader gives up (the core takes 400 in a formula)
ROUNDS_IN_A_LOOP = 64
DEEPEST = 40
ME = CarId("me")


class World(Protocol):
    """Real games to read the numbers from (`check.py`)."""

    def read(self, who: Who, name: str, past: bool) -> Node: ...
    def cars(self) -> list[int]: ...


@dataclass
class Flow:
    """Where the reading is: the names of the function, what the objects hold, and whether this way through
    has returned, or gone on to the next round of a loop, or out of it."""

    names: dict[str, Any]
    store: dict[tuple[int, str], Any]
    done: Node = ZERO
    answer: Any = None
    skip: Node = ZERO
    stop: Node = ZERO

    def copy(self) -> Flow:
        return dataclasses.replace(self, names=dict(self.names), store=dict(self.store))

    @property
    def gone(self) -> Node:
        return fo.either(fo.either(self.done, self.skip), self.stop)


# What a car's names in RLGym 1 and 2 are here (its other parts: `Reader.car`).
_CAR = {
    "on_ground": "on_ground",
    "ball_touched": "touch",
    "ball_touches": "touch",
    "has_flip": "has_flip",
    "is_demoed": "demoed",
    "has_jumped": "jumped",
    "has_double_jumped": "double_jumped",
    "has_flipped": "flipped",
    "is_flipping": "flipping",
    "is_boosting": "boosting",
    "is_supersonic": "supersonic",
}
_BODY = {
    "position": "pos",
    "linear_velocity": "vel",
    "angular_velocity": "angvel",
    "forward": "forward",
    "right": "right",
    "up": "up",
}
# The same for GigaLearn's C++.
_CAR_CPP = {
    "isOnGround": "on_ground",
    "ballTouchedStep": "touch",
    "hasJumped": "jumped",
    "hasDoubleJumped": "double_jumped",
    "hasFlipped": "flipped",
    "isFlipping": "flipping",
    "isSupersonic": "supersonic",
    "isDemoed": "demoed",
    "airTime": "air_time",
    "boost": "boost",
}
_BODY_CPP = {
    "pos": "pos",
    "vel": "vel",
    "angVel": "angvel",
    "forward": "forward",
    "right": "right",
    "up": "up",
}
_EVENTS_CPP = {"bump": "bump", "demo": "demo", "demoed": "got_demoed"}
_NOT_HERE = {
    "prevAction": "the last controls",
    "lastControls": "the last controls",
    "ballTouchedTick": "a touch on the last tick alone",
    "ballHitInfo": "the last hit of the ball in detail",
    "goal": "the player a goal is counted for",
    "save": "GigaLearn's save detection",
    "shot": "GigaLearn's shot detection",
    "shotPass": "GigaLearn's pass detection",
    "assist": "GigaLearn's assist detection",
    "bumped": "being bumped",
    "wheelsWithContact": "each wheel on its own",
    "isJumping": "whether the car is in the first part of its jump",
    "airTimeSinceJump": "the time since the jump",
    "timeSpentBoosting": "the time of boosting",
    "supersonicTime": "the time at supersonic speed",
    "handbrakeVal": "the handbrake",
    "demoRespawnTimer": "the time until the car is back",
    "carContact": "which car was touched last",
    "worldContact": "what the car touches",
    "boostPads": "the boost pads one by one",
    "boostPadsInv": "the boost pads one by one",
    "boostPadTimers": "the boost pads one by one",
    "boostPadTimersInv": "the boost pads one by one",
    "GetBoostPads": "the boost pads one by one",
    "GetBoostPadTimers": "the boost pads one by one",
    "lastArena": "the simulator itself",
    "lastTickCount": "the number of the tick",
    "blue_score": "the score of the match (games here last until a goal)",
    "orange_score": "the score of the match (games here last until a goal)",
    "match_goals": "the goals one player has scored",
    "match_saves": "Rocket League's own save detection",
    "match_shots": "Rocket League's own shot detection",
    "match_demolishes": "the count of demolitions",
    "boost_pickups": "the count of boost pads taken",
    "boost_pads": "the boost pads one by one",
    "inverted_boost_pads": "the boost pads one by one",
    "boost_pad_timers": "the boost pads one by one",
    "inverted_boost_pad_timers": "the boost pads one by one",
    "wheels_with_contact": "each wheel on its own",
    "handbrake": "the handbrake",
    "is_holding_jump": "whether jump is held",
    "is_jumping": "whether the car is in the first part of its jump",
    "jump_time": "the time of the jump",
    "flip_time": "the time of the flip",
    "flip_torque": "the turn of the flip",
    "air_time_since_jump": "the time since the jump",
    "supersonic_time": "the time at supersonic speed",
    "boost_active_time": "the time of boosting",
    "demo_respawn_timer": "the time until the car is back",
    "quaternion": "the car's turn as a quaternion",
    "rotation_mtx": "the car's turn as a matrix",
    "euler_angles": "the car's turn as angles",
    "pitch": "the car's pitch as an angle",
    "yaw": "the car's yaw as an angle",
    "roll": "the car's roll as an angle",
}


def same(a: Any, b: Any) -> bool:
    return a is b or canonical(a) == canonical(b)


def canonical(value: Any) -> Any:
    return num(value) if isinstance(value, (bool, int, float)) else value


def numeric(value: Any) -> bool:
    return isinstance(value, (bool, int, float, Node))


def mentions(value: Any, start: str) -> bool:
    return isinstance(value, Node) and any(
        p.op == "word" and p.args[0].startswith(start) for p in value.parts()
    )


class Reader:
    def __init__(self, world: World | None = None, library: Any = None) -> None:
        self.library = library  # where names come from (`project.Library`)
        self.world = world
        self.close: list[str] = []  # what is nearly the same here, in plain words
        self.relation: str | None = None  # inside a loop over the cars: "mates" or "opps" for `it`
        self.one_car = False  # inside RLGym 2's `for agent in agents`
        self.line = self.returned = 0  # where the reading is, and the last `return` it met
        self.depth = 0
        self._count = itertools.count(1)

    # ---------- the game ----------
    def read(self, who: Who, name: str, past: bool = False) -> Node:
        if self.world is not None:
            return self.world.read(who, name, past)
        node = word(name if who == "" else f"{who}.{name}")
        return fo.prev(node) if past else node

    def note(self, text: str) -> None:
        if text not in self.close:
            self.close.append(text)

    def blue(self, who: Who = "me") -> Node:
        """Whether the car is Blue."""
        if self.world is None and who != "me":
            mine = self.friend(who)
            return fo.choose(mine, self.blue(), fo.negate(self.blue()))
        return fo.binary(">", self.read(who, "team"), ZERO)

    def friend(self, who: Who) -> Node:
        """Whether car `who` is on the paid car's team (a formula's cars only)."""
        if who == "it" and self.relation is None:
            raise NotRead("a car from a loop is used after the loop")
        return num(who in ("me", "mate") or (who == "it" and self.relation == "mates"))

    def scored(self, who: Who = "me") -> Node:
        """Whether `who`'s team scored in this step."""
        if self.world is not None:
            return self.world.read(who, "goal", False)
        return fo.choose(self.friend(who), self.read("", "goal"), self.read("", "concede"))

    def everybody(self, value: Callable[[Who], Any]) -> Any:
        if self.world is not None:
            return [value(car) for car in self.world.cars()]
        return Bag(
            (
                Part("me", ONE, value("me")),
                Part("mates", ONE, value("it")),
                Part("opps", ONE, value("it")),
            )
        )

    # ---------- choosing between two values ----------
    def pick(self, when: Node, a: Any, b: Any) -> Any:
        """`a` where `when` holds, else `b`, of any kind."""
        if when.number is not None:
            return a if when.number else b
        if same(a, b):
            return a
        if isinstance(a, Unread) or isinstance(b, Unread):
            return a if isinstance(a, Unread) else b
        nothing = (None, MISSING)
        if (a is None or a is MISSING) and (b is None or b is MISSING):
            return None
        if (
            any(a is n for n in nothing)
            or any(b is n for n in nothing)
            or isinstance(a, Maybe)
            or isinstance(b, Maybe)
        ):
            has, inner = [], []
            for side in (a, b):
                if isinstance(side, Maybe):
                    has.append(side.has)
                    inner.append(side.value)
                else:
                    gone = side is None or side is MISSING
                    has.append(ZERO if gone else ONE)
                    inner.append(MISSING if gone else side)
            value = (
                inner[1]
                if inner[0] is MISSING
                else inner[0]
                if inner[1] is MISSING
                else self.pick(when, *inner)
            )
            return Maybe(fo.choose(when, *has), value)
        if all(numeric(x) or isinstance(x, Team) for x in (a, b)):
            if _vectors(a, b):
                return self.choose(when, a, b)
            return self.choose(when, self.number(a), self.number(b))
        if (
            _vectorlike(a)
            and _vectorlike(b)
            and (isinstance(a, Node) or isinstance(b, Node) or len(a) == len(b) == 3)
        ):
            return self.choose(when, self.direction(a), self.direction(b))
        if isinstance(a, (tuple, list)) and isinstance(b, (tuple, list)):
            if len(a) == len(b) and not any(isinstance(x, Bag) for x in (*a, *b)):
                both = [self.pick(when, x, y) for x, y in zip(a, b, strict=True)]
                return type(a)(both)
            return self.join_lists(when, _bag(a), _bag(b))
        if isinstance(a, (Bag, list, tuple)) and isinstance(b, (Bag, list, tuple)):
            return self.join_lists(when, _bag(a), _bag(b))
        if isinstance(a, dict) and isinstance(b, dict):
            keys = [*a, *(k for k in b if k not in a)]
            return type(a)({k: self.pick(when, a.get(k, MISSING), b.get(k, MISSING)) for k in keys})
        if isinstance(a, Marked) and isinstance(b, Marked):
            left, right = dict(a.cars), dict(b.cars)
            keys = [*left, *(k for k in right if k not in left)]
            return Marked(tuple((k, fo.choose(when, left.get(k, ZERO), right.get(k, ZERO))) for k in keys))
        return Either(when, a, b)

    def join_lists(self, when: Node, a: Bag, b: Bag) -> Bag:
        alike = 0
        while alike < min(len(a.parts), len(b.parts)) and a.parts[alike] == b.parts[alike]:
            alike += 1
        return Bag(
            (
                *a.parts[:alike],
                *(dataclasses.replace(p, when=fo.both(when, p.when)) for p in a.parts[alike:]),
                *(dataclasses.replace(p, when=fo.both(fo.negate(when), p.when)) for p in b.parts[alike:]),
            )
        )

    def choose(self, when: Node, a: Node, b: Node) -> Node:
        """`fo.choose`, knowing the two halves of the field: what differs only by the team is shorter as
        `me.team * x`, `opp_net` and so on."""
        made = fo.choose(when, a, b)
        if made.op != "if" or self.world is not None:
            return self.sized(made)
        blue = self.blue()
        when, a, b = made.args
        if when == fo.negate(blue):
            when, a, b = blue, b, a
        if when != blue:
            return self.sized(made)
        if a.type == NUMBER:
            if b == fo.minus(a):
                return fo.binary("*", word("me.team"), a)
            return self.sized(Node("if", (blue, a, b), a.type, a.truth and b.truth))
        spots = {
            (6000.0, 321.3875): ("opp_net", "own_net"),
            (5120.0, 321.3875): ("opp_goal", "own_goal"),
        }
        u, v = fo.plain(a), fo.plain(b)
        across = u and v and u[0] == v[0] == 0 and u[1] == -v[1] and u[2] == v[2]
        if u and across and (names := spots.get((abs(u[1]), round(u[2], 6)))):
            return word(names[0] if u[1] > 0 else names[1])
        return self.sized(Node("if", (blue, a, b), VECTOR))

    def sized(self, node: Node) -> Node:
        if node.size > BIGGEST:
            raise NotRead("this reward is too long for a formula")
        return node

    # ---------- as a number, a direction, a condition ----------
    def number(self, value: Any) -> Node:
        if isinstance(value, Node):
            if value.type == VECTOR:
                raise NotRead("a direction or position is used where a number belongs")
            return value
        if isinstance(value, (bool, int, float)):
            return num(value)
        if isinstance(value, Team):
            return fo.choose(self.blue(value.who), ZERO, ONE)
        if isinstance(value, Maybe):
            return self.number(value.value)
        if isinstance(value, Either):
            return self.choose(value.when, self.number(value.a), self.number(value.b))
        if isinstance(value, Unread):
            raise NotRead(value.what)
        if value is None or value is MISSING:
            raise NotRead("a value that is not set (None) is used as a number")
        if isinstance(value, (list, tuple)) and len(value) == 1:
            return self.number(value[0])
        raise NotRead(f"{_kind(value)} is used where a number belongs")

    def direction(self, value: Any) -> Node:
        if isinstance(value, Node) and value.type == VECTOR:
            return value
        if isinstance(value, Maybe):
            return self.direction(value.value)
        if isinstance(value, Either):
            return self.choose(value.when, self.direction(value.a), self.direction(value.b))
        if isinstance(value, Unread):
            raise NotRead(value.what)
        if isinstance(value, (list, tuple)) and len(value) in (2, 3):
            parts = [self.number(v) for v in value]
            return fo.vector(*(parts if len(parts) == 3 else [*parts, ZERO]))
        raise NotRead(f"{_kind(value)} is used where a position or direction belongs")

    def condition(self, value: Any) -> Node:
        """Whether Python takes `value` as true."""
        if value is None or value is MISSING:
            return ZERO
        if isinstance(value, Maybe):
            return fo.both(value.has, self.condition(value.value))
        if isinstance(value, Either):
            return fo.choose(value.when, self.condition(value.a), self.condition(value.b))
        if isinstance(value, Unread):
            raise NotRead(value.what)
        if isinstance(value, (str, list, tuple, dict)):
            return num(bool(value))
        if isinstance(value, Bag):
            return fo.binary(">", self.many("count", value), ZERO)
        if isinstance(value, Marked):
            raise NotRead("whether a set of cars is empty")
        if numeric(value) or isinstance(value, Team):
            return fo.truth(self.number(value))
        return ONE

    # ---------- lists with something for each car ----------
    def many(self, how: str, value: Any) -> Node:
        """`sum`, `min`, `max` or `count` over a list."""
        parts = _bag(value).parts
        total: Node | None = None
        for part in parts:
            each = ONE if how == "count" else self.number(part.value)
            nothing = {"min": num(1e9), "max": num(-1e9)}.get(how, ZERO)
            each = fo.choose(part.when, each, nothing)
            if part.whom in ("mates", "opps"):
                each = fo.over("sum" if how == "count" else how, part.whom, each)
            total = each if total is None else fo.binary("+" if how in ("sum", "count") else how, total, each)
        if total is None:
            if how in ("min", "max"):
                raise NotRead(f"{how} of an empty list")
            return ZERO
        return self.sized(total)

    def items(self, value: Any) -> Any:
        """What a loop goes over: a Python list of values, or a Bag."""
        if isinstance(value, Maybe):
            value = value.value
        if isinstance(value, Unread):
            raise NotRead(value.what)
        if isinstance(value, Agents):
            if self.world is not None:
                return [CarId(car) for car in self.world.cars()]
            return self.everybody(CarId) if self.one_car else [ME]
        if isinstance(value, CarTable):
            return self.everybody(CarId)
        if isinstance(value, dict):
            return list(value)
        if isinstance(value, Node) and value.type == VECTOR:
            return [fo.component(value, axis) for axis in range(3)]
        if isinstance(value, (list, tuple, range)):
            if len(value) > ROUNDS_IN_A_LOOP:
                raise NotRead(f"a loop of {len(value)} rounds")
            return list(value)
        if isinstance(value, Bag):
            return value
        raise NotRead(f"a loop over {_kind(value)}")

    # ---------- statements ----------
    def block(self, body: list[ast.stmt], flow: Flow) -> None:
        for i, statement in enumerate(body):
            self.statement(statement, flow)
            gone, rest = flow.gone, body[i + 1 :]
            if gone.number == 1:
                return
            if gone.number is None and rest:  # only some ways through have left
                other = flow.copy()
                other.done = other.skip = other.stop = ZERO
                self.block(rest, other)
                self.join(flow, gone, flow.copy(), other)
                return

    def join(self, flow: Flow, when: Node, a: Flow, b: Flow) -> None:
        """Makes `flow` way `a` where `when` holds, else way `b`."""
        both: tuple[tuple[dict[Any, Any], ...], ...] = (
            (flow.names, a.names, b.names),
            (flow.store, a.store, b.store),
        )
        for mine, left, right in both:
            for key in [*left, *(k for k in right if k not in left)]:
                x, y = left.get(key, MISSING), right.get(key, MISSING)
                # A name set on one way only is that way's: Python would stop at it on the other.
                mine[key] = y if x is MISSING else x if y is MISSING else self.pick(when, x, y)
        if a.done == ZERO:
            flow.answer = b.answer
        elif b.done == ZERO:
            flow.answer = a.answer
        else:
            flow.answer = self.pick(fo.both(when, a.done), a.answer, b.answer)
        flow.done = fo.choose(when, a.done, b.done)
        flow.skip = fo.choose(when, a.skip, b.skip)
        flow.stop = fo.choose(when, a.stop, b.stop)

    def branch(
        self, when: Node, flow: Flow, then: Callable[[Flow], None], other: Callable[[Flow], None]
    ) -> None:
        if when.number is not None:
            (then if when.number else other)(flow)
            return
        a, b = flow.copy(), flow.copy()
        then(a)
        other(b)
        self.join(flow, when, a, b)

    def statement(self, s: ast.stmt, flow: Flow) -> None:
        self.line = getattr(s, "lineno", self.line)
        try:
            self._statement(s, flow)
        except NotRead as err:
            if not err.line:
                err.line = self.line
            raise
        except ValueError as err:  # a formula that cannot be made
            raise NotRead(str(err), self.line) from None
        except (ArithmeticError, TypeError, KeyError, IndexError, AttributeError) as err:
            raise NotRead(f"this line could not be followed ({err})", self.line) from None

    def _statement(self, s: ast.stmt, flow: Flow) -> None:
        if isinstance(s, ast.Return):
            flow.answer = self.value(s.value, flow) if s.value is not None else None
            flow.done = ONE
            self.returned = s.lineno
        elif isinstance(s, ast.Expr):
            self.value(s.value, flow)
        elif isinstance(s, ast.Assign):
            value = self.value(s.value, flow)
            for target in s.targets:
                self.assign(target, value, flow)
        elif isinstance(s, ast.AnnAssign):
            if s.value is not None:
                self.assign(s.target, self.value(s.value, flow), flow)
        elif isinstance(s, ast.AugAssign):
            old = self.value(s.target, flow)
            self.assign(s.target, self.operate(s.op, old, self.value(s.value, flow)), flow)
        elif isinstance(s, ast.If):
            when = self.condition(self.value(s.test, flow))
            self.branch(when, flow, lambda f: self.block(s.body, f), lambda f: self.block(s.orelse, f))
        elif isinstance(s, ast.For):
            self.loop(s, flow)
        elif isinstance(s, ast.Continue):
            flow.skip = ONE
        elif isinstance(s, ast.Break):
            flow.stop = ONE
        elif isinstance(s, (ast.Pass, ast.Assert, ast.Import, ast.ImportFrom, ast.Global, ast.Nonlocal)):
            pass
        elif isinstance(s, ast.FunctionDef):
            file = flow.names["__file__"]
            flow.names[s.name] = Function(s.name, file, s, closure=flow.names)
        elif isinstance(s, ast.Delete):
            for target in s.targets:
                self.assign(target, MISSING, flow)
        elif isinstance(s, ast.While):
            raise NotRead("a while loop")
        else:
            raise NotRead(f"a '{type(s).__name__.lower()}' statement")

    def assign(self, target: ast.expr, value: Any, flow: Flow) -> None:
        if isinstance(target, ast.Name):
            flow.names[target.id] = value
        elif isinstance(target, (ast.Tuple, ast.List)):
            values = self.items(value)
            if isinstance(values, Bag) or len(values) != len(target.elts):
                raise NotRead("the names on the left do not fit the values on the right")
            for t, v in zip(target.elts, values, strict=True):
                self.assign(t, v, flow)
        elif isinstance(target, ast.Attribute):
            owner = self.value(target.value, flow)
            if not isinstance(owner, Instance):
                raise NotRead(f"{_kind(owner)} is changed by the reward")
            flow.store[owner.number, target.attr] = value
        elif isinstance(target, ast.Subscript):
            holder = self.value(target.value, flow)
            if isinstance(holder, Unread):  # shared_info[...] = ...: for others to read, nothing paid
                return
            if isinstance(target.slice, ast.Compare):  # values[values < 0] = 0
                self.assign(target.value, self.masked(target, holder, value, flow), flow)
                return
            key = self.key(self.value(target.slice, flow))
            self.assign(target.value, self.put(holder, key, value), flow)
        else:
            raise NotRead("this kind of assignment")

    def masked(self, target: ast.Subscript, holder: Any, value: Any, flow: Flow) -> Any:
        test = target.slice
        assert isinstance(test, ast.Compare)
        if not isinstance(holder, (list, tuple)) or ast.dump(test.left) != ast.dump(target.value):
            raise NotRead("this kind of assignment")
        limit = self.value(test.comparators[0], flow)
        return Array(self.pick(self.compare(test.ops[0], v, limit), value, v) for v in holder)

    def put(self, holder: Any, key: Any, value: Any) -> Any:
        """`holder` with `value` at `key`."""
        if isinstance(holder, Maybe):
            holder = holder.value
        if isinstance(holder, dict):
            if isinstance(key, CarId) and key.who in ("it", "mate", "opp"):
                raise NotRead("one car's turn changes what another car is paid or keeps")
            out = type(holder)({**holder, key: value})
            if value is MISSING:
                del out[key]
            return out
        if isinstance(holder, list) and isinstance(key, int):
            changed = type(holder)(holder)
            changed[key] = value
            return changed
        if isinstance(holder, Node) and holder.type == VECTOR and isinstance(key, int):
            parts = [fo.component(holder, axis) for axis in range(3)]
            parts[key] = self.number(value)
            return fo.vector(*parts)
        raise NotRead(f"{_kind(holder)} is changed by the reward")

    def key(self, value: Any) -> Any:
        if isinstance(value, Node):
            if value.number is None:
                raise NotRead("a place in a list that depends on the game")
            return int(value.number) if value.number == int(value.number) else value.number
        return value

    # ---------- loops ----------
    def loop(self, s: ast.For, flow: Flow) -> None:
        if s.orelse:
            raise NotRead("a loop with an 'else'")
        over = self.value(s.iter, flow)
        by_id = isinstance(over, (Agents, CarTable)) or (
            isinstance(over, Bag)
            and isinstance(s.iter, ast.Call)
            and isinstance(s.iter.func, ast.Attribute)
            and s.iter.func.attr == "items"
        )
        if by_id and not self.one_car and self.world is None:
            # RLGym 2 pays every car in one call: read for the car that is paid.
            self.one_car = True
            try:
                self.assign(s.target, (ME, Car("me")) if isinstance(over, Bag) else ME, flow)
                self.block(s.body, flow)
            finally:
                self.one_car = False
            if flow.stop != ZERO:
                raise NotRead("a loop over the cars that stops before the last car")
            flow.skip = ZERO
            return
        items = self.items(over)
        parts = items.parts if isinstance(items, Bag) else [Part("one", ONE, item) for item in items]
        for part in parts:
            gone = fo.either(flow.done, flow.stop)
            if gone.number == 1:
                break
            if gone.number == 0:
                self.turn(part, s, flow)
                continue
            other = flow.copy()  # some ways through have left the loop: only the others go on
            other.done = other.stop = ZERO
            self.turn(part, s, other)
            self.join(flow, gone, flow.copy(), other)
        flow.stop = flow.skip = ZERO

    def turn(self, part: Part, s: ast.For, flow: Flow) -> None:
        """One round of a loop, or all the rounds for the mates or the opponents."""
        if part.whom in ("mates", "opps"):
            self.over_cars(part, s, flow)
            return

        def body(f: Flow) -> None:
            self.assign(s.target, part.value, f)
            self.block(s.body, f)
            f.skip = ZERO

        self.branch(part.when, flow, body, lambda f: None)

    def over_cars(self, part: Part, s: ast.For, flow: Flow) -> None:
        """One loop body for every teammate or opponent at once. The body is read with a hole for each value
        it changes; what it does to the hole says whether that is a sum, the smallest, the largest, or 'if any
        car ...'."""
        if self.relation is not None:
            raise NotRead("a loop over the cars inside another loop over the cars")

        def run(f: Flow) -> None:
            self.relation = part.whom
            try:
                self.assign(s.target, part.value, f)
                self.branch(part.when, f, lambda g: self.block(s.body, g), lambda g: None)
            finally:
                self.relation = None
            f.skip = ZERO

        first = flow.copy()
        run(first)
        before, after = leaves(flow), leaves(first)
        changed = [k for k in after if not same(before.get(k, MISSING), after[k])]
        probe = flow.copy()
        holes: dict[Any, Any] = {}
        for key in changed:
            now = before.get(key, MISSING)
            if numeric(now):
                old = canonical(now)
                holes[key] = Node("hole", (repr(key),), old.type, _truthlike(now) and _truthlike(after[key]))
            elif isinstance(now, (list, Bag)):
                holes[key] = Bag((Part("hole", ONE, repr(key)),))
            if key in holes:
                place(probe, key, holes[key])
        run(probe)
        result = leaves(probe)
        looped = [
            k for k in changed if any(isinstance(n, ast.Name) and n.id in k for n in ast.walk(s.target))
        ]
        for key in changed:
            now, new = before.get(key, MISSING), result.get(key, MISSING)
            kept = new in (Car("it"), CarId("it")) and key not in looped
            if key not in holes and kept:  # the car itself is kept: 'the opponent'
                there = fo.binary(">", fo.over("sum", part.whom, ONE), ZERO)
                place(flow, key, self.pick(there, self.nearest(new, part.whom), now))
                continue
            if key not in holes:
                place(flow, key, Unread("a value from inside a loop over the cars is used after the loop"))
                continue
            try:
                place(flow, key, self.gathered(now, new, holes[key], part.whom, probe.stop != ZERO))
            except (NotRead, ValueError) as err:  # only a problem if it is used after the loop
                place(flow, key, Unread(str(err)))
        if probe.done != ZERO:
            if _holed(probe.done) or (
                isinstance(probe.answer, Node) and (_holed(probe.answer) or mentions(probe.answer, "it."))
            ):
                raise NotRead("a loop over the cars that returns a value of one of them")
            flow.done = fo.binary(">", fo.over("sum", part.whom, fo.truth(probe.done)), ZERO)
            flow.answer = probe.answer

    def gathered(self, now: Any, new: Any, hole: Any, whom: str, stops: bool) -> Any:
        if isinstance(hole, Bag):
            if not isinstance(new, Bag) or not new.parts or new.parts[0] != hole.parts[0]:
                raise NotRead("a list changed in a loop over the cars in a way that has no formula")
            grown = tuple(dataclasses.replace(p, whom=whom) for p in new.parts[1:])
            return Bag((*_bag(now).parts, *grown))
        old, new = canonical(now), self.number(new) if hole.type == NUMBER else new
        if decided := _decided(new, hole):
            when, value = decided
            if not mentions(value, "it.") and not _holed(when) and not _holed(value):
                return fo.choose(fo.binary(">", fo.over("sum", whom, fo.truth(when)), ZERO), value, old)
        if not stops:
            added = _added(new, hole)
            if added is not None and not _holed(added):
                return fo.binary("+", old, fo.over("sum", whom, added))
            for how in ("min", "max"):
                best = _best(new, hole, how)
                if best is not None and not _holed(best):
                    return fo.binary(how, old, fo.over(how, whom, best))
        raise NotRead("a loop over the cars that is no sum, smallest, largest or 'any car'")

    # ---------- expressions ----------
    def value(self, e: ast.expr, flow: Flow) -> Any:
        if isinstance(e, ast.Constant):
            return e.value
        if isinstance(e, ast.Name):
            return self.name(e.id, flow)
        if isinstance(e, ast.Attribute):
            return self.attribute(self.value(e.value, flow), e.attr, flow)
        if isinstance(e, ast.Call):
            return self.call(e, flow)
        if isinstance(e, ast.BinOp):
            return self.operate(e.op, self.value(e.left, flow), self.value(e.right, flow))
        if isinstance(e, ast.UnaryOp):
            inner = self.value(e.operand, flow)
            if isinstance(e.op, ast.Not):
                return fo.negate(self.condition(inner))
            if isinstance(e.op, ast.UAdd):
                return inner
            if isinstance(inner, (list, tuple)):
                return Array(fo.minus(self.number(v)) for v in inner)
            if isinstance(e.op, ast.Invert):
                node = self.number(inner)
                if not node.truth:
                    raise NotRead("'~' on a number")
                return fo.negate(node)
            return fo.minus(inner if isinstance(inner, Node) else self.number(inner))
        if isinstance(e, ast.BoolOp):
            return self.logic(e, flow)
        if isinstance(e, ast.Compare):
            out: Node = ONE
            left = self.value(e.left, flow)
            for op, item in zip(e.ops, e.comparators, strict=True):
                right = self.value(item, flow)
                out = fo.both(out, self.compare(op, left, right))
                left = right
            return out
        if isinstance(e, ast.IfExp):
            when = self.condition(self.value(e.test, flow))
            if when.number is not None:
                return self.value(e.body if when.number else e.orelse, flow)
            return self.pick(when, self.value(e.body, flow), self.value(e.orelse, flow))
        if isinstance(e, ast.Subscript):
            return self.item(e, flow)
        if isinstance(e, (ast.List, ast.Tuple)):
            values: list[Any] = []
            for x in e.elts:
                if isinstance(x, ast.Starred):
                    values += self.items(self.value(x.value, flow))
                else:
                    values.append(self.value(x, flow))
            return tuple(values) if isinstance(e, ast.Tuple) else values
        if isinstance(e, ast.Set):
            return Marked(tuple((self.value(x, flow), ONE) for x in e.elts))
        if isinstance(e, ast.Dict):
            return {
                self.key(self.value(k, flow)): self.value(v, flow)
                for k, v in zip(e.keys, e.values, strict=True)
                if k is not None
            }
        if isinstance(e, (ast.ListComp, ast.GeneratorExp)):
            return self.comprehension(e.elt, e.generators, flow)
        if isinstance(e, ast.DictComp):
            pairs = self.comprehension(ast.Tuple([e.key, e.value], ast.Load()), e.generators, flow)
            if isinstance(pairs, Bag):  # one entry a car: only the paid car's own can be read later
                table = {}
                for part in pairs.parts:
                    who = {"me": "me", "mates": "it", "opps": "it"}.get(part.whom)
                    if who is None or part.value[0] != CarId(who):
                        raise NotRead("a table made from the list of cars")
                    if who == "me":
                        table[ME] = self.pick(part.when, part.value[1], MISSING)
                return table
            return {self.key(k): v for k, v in pairs}
        if isinstance(e, ast.Lambda):
            return Function("lambda", flow.names["__file__"], e, closure=flow.names)
        if isinstance(e, ast.NamedExpr):
            value = self.value(e.value, flow)
            self.assign(e.target, value, flow)
            return value
        if isinstance(e, ast.JoinedStr):
            return "text"
        raise NotRead(f"'{type(e).__name__}' in a formula")

    def logic(self, e: ast.BoolOp, flow: Flow) -> Any:
        wants = isinstance(e.op, ast.And)
        value = self.value(e.values[0], flow)
        for item in e.values[1:]:
            so_far = self.condition(value)
            if so_far.number is not None:
                if bool(so_far.number) != wants:  # False and ..., True or ...
                    return value
                value = self.value(item, flow)
                continue
            other = self.value(item, flow)
            if numeric(other) and _truthlike(other) and _truthlike(value):
                value = (fo.both if wants else fo.either)(so_far, self.condition(other))
            else:
                value = self.pick(so_far, other, value) if wants else self.pick(so_far, value, other)
        return value

    def comprehension(self, made: ast.expr, loops: list[ast.comprehension], flow: Flow) -> Any:
        inner = flow.copy()
        first, *rest = loops
        items = self.items(self.value(first.iter, inner))
        parts = items.parts if isinstance(items, Bag) else [Part("one", ONE, i) for i in items]
        out: list[Part] = []
        mine = isinstance(self.value(first.iter, inner), Agents) and not self.one_car and self.world is None
        for part in parts:
            crowd = part.whom in ("mates", "opps")
            if crowd and self.relation is not None:
                raise NotRead("a loop over the cars inside another loop over the cars")
            old, was = self.relation, self.one_car
            self.relation = part.whom if crowd else self.relation
            self.one_car = self.one_car or mine
            try:
                self.assign(first.target, part.value, inner)
                when = part.when
                for test in first.ifs:
                    if when.number == 0:
                        break
                    when = fo.both(when, self.condition(self.value(test, inner)))
                if when.number == 0:
                    continue
                if rest:
                    got = self.comprehension(made, rest, inner)
                    if crowd or isinstance(got, Bag) or when.number is None:
                        raise NotRead("a loop inside a loop over the cars")
                    out += [Part("one", ONE, g) for g in got]
                else:
                    out.append(Part(part.whom, when, self.value(made, inner)))
            finally:
                self.relation, self.one_car = old, was
        flow.store.update(inner.store)
        if all(p.whom in ("one", "me") and p.when == ONE for p in out) and not isinstance(items, Bag):
            return [p.value for p in out]
        return Bag(tuple(out))

    def name(self, name: str, flow: Flow) -> Any:
        found = flow.names.get(name, MISSING)
        if found is not MISSING:
            return found
        file = flow.names.get("__file__")
        if isinstance(file, File):
            from nitro.reward_reader import project

            return project.lookup(self, file, name)
        raise NotRead(f"'{name}' is not set")

    def item(self, e: ast.Subscript, flow: Flow) -> Any:
        holder = self.value(e.value, flow)
        if isinstance(e.slice, ast.Slice):
            ends = [
                None if x is None else self.key(self.value(x, flow)) for x in (e.slice.lower, e.slice.upper)
            ]
            if e.slice.step is not None:
                raise NotRead("a slice with a step")
            if isinstance(holder, (list, tuple)):
                return holder[ends[0] : ends[1]]
            if isinstance(holder, Node) and holder.type == VECTOR:
                span = range(3)[ends[0] : ends[1]]
                if span == range(2):
                    return fo.call("flat", holder)
                return holder if span == range(3) else [fo.component(holder, axis) for axis in span]
            raise NotRead(f"a slice of {_kind(holder)}")
        return self.at(holder, self.key(self.value(e.slice, flow)))

    def at(self, holder: Any, key: Any) -> Any:
        if isinstance(holder, Maybe):
            return self.at(holder.value, key)
        if isinstance(holder, Either):
            return self.pick(holder.when, self.at(holder.a, key), self.at(holder.b, key))
        if isinstance(holder, Unread):
            raise NotRead(holder.what)
        if isinstance(key, Maybe):
            key = key.value
        if isinstance(holder, CarTable):
            if isinstance(key, Victim):
                raise NotRead("the car that was bumped (only whether there was one can be asked)")
            if not isinstance(key, CarId):
                raise NotRead("a car chosen in a way the reader does not know")
            return Car(key.who, holder.past)
        if isinstance(holder, Table):
            held = holder.get(key, MISSING)
            if held is MISSING and isinstance(key, CarId) and key.who in ("it", "mate", "opp"):
                raise NotRead("what was kept for another car")
            return (
                0
                if held is MISSING
                else self.pick(held.has, held.value, 0)
                if isinstance(held, Maybe)
                else held
            )
        if isinstance(holder, dict):
            if key not in holder:
                if isinstance(key, CarId) and key.who in ("it", "mate", "opp"):
                    raise NotRead("what was kept for another car")
                return MISSING
            return holder[key]
        if isinstance(holder, (list, tuple)):
            return holder[key]
        if isinstance(holder, Node) and holder.type == VECTOR and isinstance(key, int):
            return fo.component(holder, key % 3)
        if isinstance(holder, Bag) and key == 0 and len(holder.parts) == 1:
            only = holder.parts[0]
            crowd = only.whom in ("mates", "opps")
            if crowd and only.when == ONE and only.value in (Car("it"), CarId("it")):
                return self.nearest(only.value, only.whom)
        raise NotRead(f"one entry of {_kind(holder)}")

    def nearest(self, car: Car | CarId, whom: str) -> Car | CarId:
        """The one car a reward picks from a list of `whom`, where a formula can only name the nearest."""
        who = "mate" if whom == "mates" else "opp"
        self.note(
            f"The first {'teammate' if who == 'mate' else 'opponent'} in the list is taken as the "
            "nearest one (the same car in 1v1)."
        )
        return type(car)(who)

    # ---------- comparing and calculating ----------
    def compare(self, op: ast.cmpop, a: Any, b: Any) -> Node:
        if isinstance(op, (ast.NotEq, ast.IsNot, ast.NotIn)):
            opposite = {ast.NotEq: ast.Eq(), ast.IsNot: ast.Is(), ast.NotIn: ast.In()}[type(op)]
            return fo.negate(self.compare(opposite, a, b))
        for value in (a, b):
            if isinstance(value, Unread):
                raise NotRead(value.what)
        if isinstance(op, ast.In):
            return self.inside(a, b)
        if isinstance(op, (ast.Eq, ast.Is)):
            return self.equal(a, b)
        if isinstance(a, Ticks) or isinstance(b, Ticks):
            raise NotRead("the number of the tick")
        name = {ast.Lt: "<", ast.LtE: "<=", ast.Gt: ">", ast.GtE: ">="}[type(op)]
        return fo.binary(name, self.number(a), self.number(b))

    def equal(self, a: Any, b: Any) -> Node:
        if b is None or b is MISSING:
            a, b = b, a
        if a is None or a is MISSING:
            if b is None or b is MISSING:
                return ONE
            if isinstance(b, Maybe):
                return fo.negate(b.has)
            if isinstance(b, Scored):
                return fo.negate(fo.either(self.scored(), self.conceded()))
            if isinstance(b, Victim):
                self.note("A bump counts here when the car bumped an opponent; RLGym also counts teammates.")
                return fo.negate(self.read(b.who, "bump"))
            if isinstance(b, Either):
                return fo.choose(b.when, self.equal(None, b.a), self.equal(None, b.b))
            return ZERO
        for x, y in ((a, b), (b, a)):
            if isinstance(x, Maybe):
                return fo.both(x.has, self.equal(x.value, y))
            if isinstance(x, Either):
                return fo.choose(x.when, self.equal(x.a, y), self.equal(x.b, y))
            if isinstance(x, LastTouch) and isinstance(y, CarId):
                return self.read(y.who, "last_touch")
            if isinstance(x, Scored):
                if isinstance(y, Team):
                    return self.scored(y.who)
                blue_scored = fo.choose(self.blue(), self.scored(), self.conceded())
                orange_scored = fo.choose(self.blue(), self.conceded(), self.scored())
                return fo.choose(fo.truth(self.number(y)), orange_scored, blue_scored)
            if isinstance(x, Team) and numeric(y) and canonical(y).number in (0, 1):
                blue = self.blue(x.who)
                return fo.negate(blue) if canonical(y).number else blue
            if isinstance(x, Team) and isinstance(y, Node):  # RS_TEAM_FROM_Y(...)
                return fo.binary("==", self.number(x), y)
        if type(a) is type(b) and isinstance(a, (Car, CarId, Team)):
            if a.who == b.who:
                return ONE
            if isinstance(a, Team):
                if self.world is not None:
                    return fo.binary("==", self.read(a.who, "team"), self.read(b.who, "team"))
                return fo.choose(self.friend(a.who), self.friend(b.who), fo.negate(self.friend(b.who)))
            if "mate" in (a.who, b.who) or "opp" in (a.who, b.who):
                raise NotRead("whether two cars of a list are the same one")
            return ZERO
        if numeric(a) and numeric(b):
            return fo.binary("==", self.number(a), self.number(b))
        if type(a) is type(b) and isinstance(a, (str, list, tuple, dict, State, Body)):
            return num(a == b)
        if isinstance(a, str) or isinstance(b, str):
            return ZERO
        raise NotRead(f"{_kind(a)} compared with {_kind(b)}")

    def conceded(self) -> Node:
        return self.read("" if self.world is None else "me", "concede")

    def inside(self, a: Any, b: Any) -> Node:
        if isinstance(b, Marked):
            return next((there for who, there in b.cars if who == a), ZERO)
        if isinstance(b, dict):
            held = b.get(self.key(a), MISSING)
            return held.has if isinstance(held, Maybe) else num(held is not MISSING)
        if isinstance(b, (list, tuple)):
            out: Node = ZERO
            for one in b:
                out = fo.either(out, self.equal(a, one))
            return out
        if isinstance(b, (Agents, CarTable)):
            return ONE
        raise NotRead(f"whether something is in {_kind(b)}")

    def operate(self, op: ast.operator, a: Any, b: Any) -> Any:
        for value in (a, b):
            if isinstance(value, Unread):
                raise NotRead(value.what)
        if isinstance(a, Maybe):
            a = a.value
        if isinstance(b, Maybe):
            b = b.value
        if isinstance(a, Ticks) and isinstance(b, Ticks) and isinstance(op, ast.Sub):
            if a.past == b.past:
                return ZERO
            ticks = fo.binary("*", self.read("", "dt"), num(120))
            return fo.minus(ticks) if a.past else ticks
        if isinstance(a, Ticks) or isinstance(b, Ticks):
            raise NotRead("the number of the tick")
        plain = not isinstance(a, Array) and not isinstance(b, Array)
        if plain and isinstance(op, ast.Add) and isinstance(a, list) and isinstance(b, list):
            return a + b
        if plain and isinstance(op, ast.Add) and isinstance(a, tuple) and isinstance(b, tuple):
            return a + b
        if plain and isinstance(op, ast.Mult) and isinstance(a, (list, tuple)) and isinstance(b, int):
            return a * b
        if plain and isinstance(a, (list, tuple)) and numeric(b) and not _vectors(b, b):
            raise NotRead("arithmetic with a plain list, which Python cannot do")
        if (
            isinstance(a, dict)
            or isinstance(b, dict)
            or isinstance(a, (str, Bag))
            or isinstance(b, (str, Bag))
        ):
            raise NotRead(f"arithmetic with {_kind(a if not numeric(a) else b)}")
        if isinstance(op, (ast.BitAnd, ast.BitOr)):
            x, y = self.number(a), self.number(b)
            if x.truth and y.truth:
                return (fo.both if isinstance(op, ast.BitAnd) else fo.either)(x, y)
            raise NotRead("'&' or '|' on numbers")
        return self.maths(op, a, b)

    def maths(self, op: ast.operator, a: Any, b: Any) -> Any:
        """Arithmetic as numpy does it: numbers, positions, and lists number by number."""
        lists = [x for x in (a, b) if isinstance(x, (list, tuple))]
        nodes = [x for x in (a, b) if isinstance(x, Node) and x.type == VECTOR]
        if lists and not nodes:
            size = max(len(x) for x in lists)
            left = a if isinstance(a, (list, tuple)) else [a] * size
            right = b if isinstance(b, (list, tuple)) else [b] * size
            if len(left) != len(right):
                raise NotRead("two lists of different length in one sum")
            return Array(self.maths(op, x, y) for x, y in zip(left, right, strict=True))
        x = self.direction(a) if lists and not isinstance(a, Node) and isinstance(a, (list, tuple)) else a
        y = self.direction(b) if lists and not isinstance(b, Node) and isinstance(b, (list, tuple)) else b
        x = x if isinstance(x, Node) else self.number(x)
        y = y if isinstance(y, Node) else self.number(y)
        if isinstance(op, ast.Pow):
            return self.power(x, y)
        name = {ast.Add: "+", ast.Sub: "-", ast.Mult: "*", ast.Div: "/"}.get(type(op))
        if name is None:
            raise NotRead("this kind of arithmetic ('%' or '//')")
        both = x.type == VECTOR and y.type == VECTOR
        mixed = VECTOR in (x.type, y.type) and not both
        if (both and name in "*/") or (mixed and (name in "+-" or (name == "/" and y.type == VECTOR))):
            parts = [
                fo.binary(name, *(fo.component(z, axis) if z.type == VECTOR else z for z in (x, y)))
                for axis in range(3)
            ]
            return fo.vector(*parts)
        return self.sized(fo.binary(name, x, y))

    def power(self, x: Node, y: Node) -> Node:
        if x.type == VECTOR:
            return fo.vector(*(self.power(fo.component(x, axis), y) for axis in range(3)))
        if y.number == 2 and x.size < 12:
            return fo.binary("*", x, x)
        if y.number == 0.5:
            return fo.call("sqrt", x)
        return ONE if y == ZERO else fo.binary("pow", x, y)

    # ---------- names with a dot ----------
    def attribute(self, owner: Any, name: str, flow: Flow) -> Any:
        if isinstance(owner, Maybe):
            return self.attribute(owner.value, name, flow)
        if isinstance(owner, Either):
            return self.pick(
                owner.when, self.attribute(owner.a, name, flow), self.attribute(owner.b, name, flow)
            )
        if isinstance(owner, Unread):
            raise NotRead(owner.what)
        if owner is None or owner is MISSING:
            raise NotRead(f"'.{name}' of a value that is not set (None)")
        if isinstance(owner, Instance):
            return self.held(owner, name, flow)
        if isinstance(owner, Class):
            return self.of_class(owner, name, flow, None)
        if isinstance(owner, Module):
            from nitro.reward_reader import project

            return project.in_module(self, owner.name, name)
        if isinstance(owner, State):
            return self.game(owner, name)
        if isinstance(owner, Car):
            return self.car(owner, name)
        if isinstance(owner, Events):
            if name in _EVENTS_CPP:
                return self.read(owner.who, _EVENTS_CPP[name])
            raise NotRead(_NOT_HERE.get(name, f"'{name}' of a player's events"))
        if _vectorlike(owner) and name in ("x", "y", "z"):
            return fo.component(self.direction(owner), "xyz".index(name))
        if isinstance(owner, Body):
            return self.body(owner, name)
        raise NotRead(f"'.{name}' of {_kind(owner)}")

    def held(self, owner: Instance, name: str, flow: Flow) -> Any:
        value = flow.store.get((owner.number, name), MISSING)
        if value is not MISSING:
            return value
        return self.of_class(owner.cls, name, flow, owner)

    def of_class(self, cls: Class, name: str, flow: Flow, me: Instance | None) -> Any:
        from nitro.reward_reader import project

        for c in project.line_of(self, cls):
            for node in c.node.body:
                if isinstance(node, ast.FunctionDef) and node.name == name:
                    marks = [d.id for d in node.decorator_list if isinstance(d, ast.Name)]
                    made = Function(name, c.file, node, c, None if "staticmethod" in marks else me or c)
                    return self.invoke(made, [], {}, flow) if "property" in marks else made
                made_of = _written_as(node, name)
                if made_of is not None:
                    return self.value(made_of, Flow({"__file__": c.file}, flow.store))
        raise NotRead(f"'{name}' is not set in {cls.name}")

    def game(self, state: State, name: str) -> Any:
        if name == "ball":
            return Body("ball", state.past)
        if name == "prev":
            if state.past:
                raise NotRead("a game of more than one step before")
            return State(True)
        if name == "deltaTime" and not state.past:
            return self.read("", "dt")
        name = {"goalScored": "goal_scored", "lastTouchCarID": "last_touch"}.get(name, name)
        if name == "inverted_ball":
            return Body("ball", state.past, True)
        if name == "players":
            return self.everybody(lambda who: Car(who, state.past))
        if name == "cars":
            return CarTable(state.past)
        if name == "tick_count":
            return Ticks(state.past)
        if name == "last_touch" and not state.past:
            return LastTouch()
        if name in ("goal_scored", "scoring_team"):
            if state.past:
                raise NotRead("a goal of the step before")
            return Scored() if name == "scoring_team" else fo.either(self.scored(), self.conceded())
        raise NotRead(_NOT_HERE.get(name, f"'{name}' of the game"))

    def car(self, car: Car, name: str) -> Any:
        who, past = car.who, car.past
        if name in _CAR_CPP:
            return self.read(who, _CAR_CPP[name], past)
        if name in ("pos", "vel", "angVel"):
            return self.read(who, _BODY_CPP[name], past)
        if name == "rotMat":
            return Body(who, past)
        if name == "team":
            return Team(who, past)
        if name in ("carId", "index"):
            return CarId(who)
        if name == "eventState" and not past:
            return Events(who)
        if name == "prev":
            if past:
                raise NotRead("a car of more than one step before")
            return Car(who, True)
        if name in _CAR:
            found = self.read(who, _CAR[name], past)
            if name == "ball_touches" and self.world is None:
                return dataclasses.replace(found, truth=False)
            return found
        if name in ("car_data", "physics"):
            return Body(who, past)
        if name in ("inverted_car_data", "inverted_physics"):
            return Body(who, past, True)
        if name == "boost_amount":  # RLGym 1: 0 to 1; RLGym 2: 0 to 100 (`project.py` says which it is)
            boost = self.read(who, "boost", past)
            return boost if self.second else fo.binary("/", boost, num(100))
        if name == "team_num":
            return Team(who, past)
        if name in ("is_blue", "is_orange"):
            return self.blue(who) if name == "is_blue" else fo.negate(self.blue(who))
        if name == "car_id":
            return CarId(who)
        if name == "has_jump":
            return fo.negate(self.read(who, "jumped", past))
        if name == "can_flip":
            self.note(
                "RLGym's can_flip is false while jump is held; here it is true in the air with a flip left."
            )
            return fo.both(fo.negate(self.read(who, "on_ground", past)), self.read(who, "has_flip", past))
        if name in ("bump_victim_id", "had_car_contact"):
            return Victim(who) if name == "bump_victim_id" else fo.negate(self.equal(None, Victim(who)))
        raise NotRead(_NOT_HERE.get(name, f"'{name}' of a car"))

    second = False  # whether the code is RLGym 2's

    def body(self, body: Body, name: str) -> Any:
        if name in ("pos", "vel", "angVel"):
            return self.read(body.who, _BODY_CPP[name], body.past)
        if name in _BODY or name == "left":
            if body.who == "ball" and name not in ("position", "linear_velocity", "angular_velocity"):
                raise NotRead("the ball's own turn")
            value = self.read(body.who, _BODY.get(name, "right"), body.past)
            if name == "left":
                value = fo.minus(value)
            if body.turned:
                return fo.turn(ONE, value)
            return value
        raise NotRead(_NOT_HERE.get(name, f"'{name}' of a car or the ball"))

    # ---------- calls ----------
    def call(self, e: ast.Call, flow: Flow) -> Any:
        self.line = e.lineno
        args: list[Any] = []
        for a in e.args:
            if isinstance(a, ast.Starred):
                args += self.items(self.value(a.value, flow))
            else:
                args.append(self.value(a, flow))
        named = {k.arg: self.value(k.value, flow) for k in e.keywords if k.arg}
        if isinstance(e.func, ast.Attribute):
            inner = e.func.value
            if isinstance(inner, ast.Call) and isinstance(inner.func, ast.Name) and inner.func.id == "super":
                return self.upward(e.func.attr, args, named, flow)
            owner = self.value(inner, flow)
            if isinstance(owner, Maybe):
                owner = owner.value
            if isinstance(owner, Unread):
                raise NotRead(owner.what)
            if isinstance(owner, Car) and e.func.attr == "HasFlipOrJump":
                return self.read(owner.who, "has_flip", owner.past)
            if isinstance(owner, Body) and not args:
                return self.body(owner, e.func.attr)  # RLGym 1's forward(); RLGym 2's has no brackets
            if isinstance(owner, (dict, list, tuple, Marked, Bag, Node, CarTable, str, int, float)):
                return self.method(e.func, owner, args, named, flow)
            func = self.attribute(owner, e.func.attr, flow)
        else:
            func = self.value(e.func, flow)
        return self.apply(func, args, named, flow)

    def apply(self, func: Any, args: list[Any], named: dict[str, Any], flow: Flow) -> Any:
        if isinstance(func, Function):
            return self.invoke(func, args, named, flow)
        if isinstance(func, Class):
            return self.make(func, args, named, flow)
        if isinstance(func, Native):
            return func.run(self, flow, *args, **named)
        if isinstance(func, Unread):
            raise NotRead(func.what)
        raise NotRead(f"{_kind(func)} is called like a function")

    def upward(self, name: str, args: list[Any], named: dict[str, Any], flow: Flow) -> Any:
        """`super().name(...)`."""
        from nitro.reward_reader import project

        running: Function = flow.names["__function__"]
        me = flow.names["__me__"]
        assert running.owner is not None
        line = project.line_of(self, me.cls)
        for cls in line[line.index(running.owner) + 1 :]:
            for node in cls.node.body:
                if isinstance(node, ast.FunctionDef) and node.name == name:
                    return self.invoke(Function(name, cls.file, node, cls, me), args, named, flow)
        return None  # a class of RLGym's own: nothing there to do

    def make(self, cls: Class, args: list[Any], named: dict[str, Any], flow: Flow) -> Instance:
        me = Instance(cls, next(self._count))
        from nitro.reward_reader import project

        for c in project.line_of(self, cls):
            for node in c.node.body:
                if isinstance(node, ast.FunctionDef) and node.name == "__init__":
                    self.invoke(Function("__init__", c.file, node, c, me), args, named, flow)
                    return me
        if args or named:
            raise NotRead(f"{cls.name} is made with values but has no __init__")
        return me

    def invoke(self, func: Function, args: list[Any], named: dict[str, Any], flow: Flow) -> Any:
        if self.depth > DEEPEST:
            raise NotRead(f"{func.name} calls itself")
        node = func.node
        names: dict[str, Any] = dict(func.closure or {})
        names.update(__file__=func.file, __function__=func, __me__=func.me)
        given = [func.me, *args] if func.me is not None else list(args)
        spec = node.args
        plain = [a.arg for a in (*spec.posonlyargs, *spec.args)]
        defaults = Flow({"__file__": func.file}, flow.store)
        for arg, default in zip(plain[len(plain) - len(spec.defaults) :], spec.defaults, strict=True):
            names[arg] = self.value(default, defaults)
        for only, default_ in zip(spec.kwonlyargs, spec.kw_defaults, strict=True):
            if default_ is not None:
                names[only.arg] = self.value(default_, defaults)
        if len(given) > len(plain) and spec.vararg is None:
            raise NotRead(f"{func.name} is called with too many values")
        for arg, value in zip(plain, given, strict=False):
            names[arg] = value
        if spec.vararg is not None:
            names[spec.vararg.arg] = tuple(given[len(plain) :])
        names.update(named)
        missing = [a for a in plain if a not in names]
        if missing:
            raise NotRead(f"{func.name} is called without '{missing[0]}'")
        self.depth += 1
        line = self.line
        try:
            inner = Flow(names, flow.store)
            if isinstance(node, ast.Lambda):
                return self.value(node.body, inner)
            self.block(node.body, inner)
            flow.store = inner.store
            if inner.done.number is None:
                return self.pick(inner.done, inner.answer, None)
            return inner.answer
        finally:
            self.depth -= 1
            self.line = line

    def method(
        self, func: ast.Attribute, owner: Any, args: list[Any], named: dict[str, Any], flow: Flow
    ) -> Any:
        """A method of a list, dict, set, array or number."""
        name = func.attr
        if _vectorlike(owner) and name[0].isupper():
            return self.vector_method(name, self.direction(owner), args)
        if name == "push_back":
            name = "append"
        if name == "empty" and isinstance(owner, (list, Bag)):
            return fo.negate(self.condition(owner))
        if name == "count" and isinstance(owner, (dict, Marked)):
            return self.inside(args[0], owner)
        if name == "insert" and isinstance(owner, Marked):
            name = "add"
        if name == "erase" and isinstance(owner, (dict, Marked)):
            name = "discard" if isinstance(owner, Marked) else "pop"
        if name in ("copy", "astype", "item", "flatten", "tolist"):
            return owner
        if isinstance(owner, Node) or _array(owner):
            from nitro.reward_reader import project

            if name in ("dot", "sum", "min", "max", "mean", "clip"):
                return project.numpy(name).run(self, flow, owner, *args, **named)
        if isinstance(owner, CarTable):
            if name == "values":
                return self.everybody(lambda who: Car(who, owner.past))
            if name == "keys":
                return owner
            if name == "items":
                return self.everybody(lambda who: (CarId(who), Car(who, owner.past)))
            if name == "get":
                return self.at(owner, args[0])
        if isinstance(owner, dict):
            if name == "get":
                held = owner.get(self.key(args[0]), MISSING)
                default = args[1] if len(args) > 1 else None
                if held is MISSING:
                    return default
                return (
                    self.pick(held.has, held.value, default)
                    if isinstance(held, Maybe) and default is not None
                    else held
                )
            if name in ("keys", "values", "items"):
                if any(isinstance(k, CarId) for k in owner) and self.world is None:
                    if name == "items" and list(owner) == [ME]:
                        return list(owner.items())
                    raise NotRead("what was kept for all the cars together")
                return list(getattr(owner, name)())
            if name == "pop":
                held = owner.get(self.key(args[0]), args[1] if len(args) > 1 else MISSING)
                self.assign(func.value, {k: v for k, v in owner.items() if k != args[0]}, flow)
                return held
            if name == "clear":
                return self.assign(func.value, type(owner)(), flow)
            if name == "update" and isinstance(args[0], dict):
                return self.assign(func.value, {**owner, **args[0]}, flow)
            if name == "setdefault":
                if self.key(args[0]) not in owner:
                    self.assign(func.value, {**owner, args[0]: args[1]}, flow)
                    return args[1]
                return owner[args[0]]
        if isinstance(owner, Marked) and name in ("add", "discard", "remove", "clear"):
            if name == "clear":
                return self.assign(func.value, Marked(()), flow)
            if isinstance(args[0], CarId) and args[0].who in ("it", "mate", "opp"):
                raise NotRead("one car's turn changes what is kept for another car")
            cars = {**dict(owner.cars), args[0]: ONE if name == "add" else ZERO}
            return self.assign(func.value, Marked(tuple(cars.items())), flow)
        if isinstance(owner, (list, Bag)) and name == "append":
            grown: Any = (
                [*owner, args[0]]
                if isinstance(owner, list)
                else Bag((*owner.parts, Part("one", ONE, args[0])))
            )
            return self.assign(func.value, grown, flow)
        if isinstance(owner, list) and name == "clear":
            return self.assign(func.value, [], flow)
        raise NotRead(f"'.{name}(...)' of {_kind(owner)}")

    def vector_method(self, name: str, v: Node, args: list[Any]) -> Any:
        """RocketSim's `Vec`: v.Length(), v.Dot(other)..."""
        flat = name.endswith("2D")
        others = [self.direction(a) for a in args]
        if flat:
            v, others = fo.call("flat", v), [fo.call("flat", o) for o in others]
        name = name.removesuffix("2D")
        if name in ("Dist", "DistSq") and len(others) == 1:
            v, name = fo.binary("-", v, others[0]), "Length" + name.removeprefix("Dist")
        if name in ("Length", "LengthSq"):
            size = fo.length(v)
            return size if name == "Length" else fo.binary("*", size, size)
        if name == "Normalized" and not args:
            return fo.call("norm", v)
        if name in ("Dot", "Cross") and len(others) == 1:
            return fo.call(name.lower(), v, others[0])
        raise NotRead(f"'{name}' of a position or direction")


# ---------- small helpers ----------
def _written_as(node: ast.stmt, name: str) -> ast.expr | None:
    """What a class sets `name` to in this line of it."""
    if isinstance(node, ast.Assign):
        return node.value if any(isinstance(t, ast.Name) and t.id == name for t in node.targets) else None
    if isinstance(node, ast.AnnAssign) and isinstance(node.target, ast.Name) and node.target.id == name:
        return node.value
    return None


def _kind(value: Any) -> str:
    names: dict[type, str] = {
        list: "a list",
        tuple: "a list",
        dict: "a table",
        str: "a text",
        Bag: "a list of the cars",
        Marked: "a set of cars",
        State: "the whole game",
        Car: "a car",
        Body: "a car or the ball",
        CarId: "a car's id",
        LastTouch: "the car that touched last",
        Scored: "the team that scored",
        Victim: "the car that was bumped",
        Ticks: "the number of the tick",
        Team: "a team",
        Function: "a function",
        Class: "a class",
        Instance: "one of your objects",
    }
    if isinstance(value, Node):
        return "a position or direction" if value.type == VECTOR else "a number"
    return "nothing (None)" if value is None or value is MISSING else names.get(type(value), "this value")


def _array(value: Any) -> bool:
    return isinstance(value, (list, tuple)) and bool(value) and all(numeric(v) for v in value)


def _vectors(a: Any, b: Any) -> bool:
    return all(isinstance(x, Node) and x.type == VECTOR for x in (a, b))


def _vectorlike(a: Any) -> bool:
    return (isinstance(a, Node) and a.type == VECTOR) or (_array(a) and len(a) in (2, 3))


def _truthlike(a: Any) -> bool:
    return isinstance(a, bool) or (isinstance(a, Node) and a.truth and a.op != "num") or a in (ZERO, ONE)


def _bag(value: Any) -> Bag:
    if isinstance(value, Bag):
        return value
    if isinstance(value, Node) and value.type == VECTOR:
        value = [fo.component(value, axis) for axis in range(3)]
    if isinstance(value, dict):
        value = list(value)
    if not isinstance(value, (list, tuple, range)):
        raise NotRead(f"{_kind(value)} is used as a list")
    return Bag(tuple(Part("one", ONE, v) for v in value))


def leaves(flow: Flow) -> dict[tuple[Any, ...], Any]:
    """Every value the names and objects hold, by where it is; tables and sets of cars entry by entry."""
    out: dict[tuple[Any, ...], Any] = {}

    def walk(path: tuple[Any, ...], value: Any) -> None:
        if isinstance(value, dict):
            out[(*path, "table")] = "table"
            for k, v in value.items():
                walk((*path, ("at", k)), v)
        elif isinstance(value, Marked):
            out[(*path, "set")] = "set"
            for who, there in value.cars:
                out[(*path, ("in", who))] = there
        else:
            out[path] = value

    for name, value in flow.names.items():
        if not name.startswith("__"):
            walk(("name", name), value)
    for key, value in flow.store.items():
        walk(("store", key), value)
    return out


def place(flow: Flow, path: tuple[Any, ...], value: Any) -> None:
    """Puts `value` where `leaves` found it."""
    if path[-1] in ("table", "set"):
        return
    where: dict[Any, Any] = flow.names if path[0] == "name" else flow.store

    def put(old: Any, rest: tuple[Any, ...]) -> Any:
        if not rest:
            return value
        kind, key = rest[0]
        if kind == "in":
            cars = dict(old.cars) if isinstance(old, Marked) else {}
            return Marked(tuple({**cars, key: value}.items()))
        table = type(old)(old) if isinstance(old, dict) else {}
        table[key] = put(table.get(key, MISSING), rest[1:])
        if table[key] is MISSING:
            del table[key]
        return table

    where[path[1]] = put(where.get(path[1], MISSING), path[2:])


def _holed(node: Node) -> bool:
    return any(p.op == "hole" for p in node.parts())


def _conditions(a: Node) -> Iterator[Node]:
    if a.op == "and":
        for part in a.args:
            yield from _conditions(part)
    else:
        yield a


def _added(f: Node, hole: Node) -> Node | None:
    """What `f` adds to the hole."""
    if f == hole:
        return ZERO if f.type == NUMBER else fo.vector(ZERO, ZERO, ZERO)
    if f.op in "+-" and len(f.args) == 2 and f.type == NUMBER:
        a, b = f.args
        if _holed(a) and not _holed(b):
            inner = _added(a, hole)
            return None if inner is None else fo.binary(f.op, inner, b)
        if f.op == "+" and _holed(b) and not _holed(a):
            inner = _added(b, hole)
            return None if inner is None else fo.binary("+", a, inner)
    if f.op == "if" and not _holed(f.args[0]):
        a, b = _added(f.args[1], hole), _added(f.args[2], hole)
        return None if a is None or b is None else fo.choose(f.args[0], a, b)
    return None


def _best(f: Node, hole: Node, how: str) -> Node | None:
    """What `f` lets compete with the hole for the smallest or largest."""
    nothing = num(1e9 if how == "min" else -1e9)
    if f == hole:
        return nothing
    if f.op == how:
        a, b = f.args
        if _holed(a) and not _holed(b):
            a, b = b, a
        inner = _best(b, hole, how)
        return None if inner is None or _holed(a) else fo.binary(how, a, inner)
    if f.op == "if":
        when, a, b = f.args
        if not _holed(when):
            x, y = _best(a, hole, how), _best(b, hole, how)
            return None if x is None or y is None else fo.choose(when, x, y)
        signs = ("<", "<=") if how == "min" else (">", ">=")
        others: Node = ONE
        won = False
        for part in _conditions(when):
            if not _holed(part):
                others = fo.both(others, part)
            elif (part.op in signs and part.args == (a, hole)) or (
                part.op in _TURNED and _TURNED[part.op] in signs and part.args == (hole, a)
            ):
                won = True
            else:
                return None
        if won and b == hole and not _holed(a):
            return fo.choose(others, a, nothing)
    return None


_TURNED = {"<": ">", "<=": ">=", ">": "<", ">=": "<="}


def _decided(f: Node, hole: Node) -> tuple[Node, Node] | None:
    """(when, value) if `f` is the hole until some car makes it `value`."""
    if f.op == "if" and f.args[2] == hole:
        return f.args[0], f.args[1]
    if f.op == "if" and f.args[1] == hole:
        return fo.negate(f.args[0]), f.args[2]
    if f.op in ("or", "and") and hole in f.args:
        other = f.args[0] if f.args[1] == hole else f.args[1]
        return (other, ONE) if f.op == "or" else (fo.negate(other), ZERO)
    return None
