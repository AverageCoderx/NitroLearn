"""The formulas a translated reward is made of: small trees over the words of a built reward's language
(crates/nitro_core/src/built/expr.rs), simplified as they are made and written out as that language's text."""

from __future__ import annotations

import math
from collections.abc import Callable, Iterator
from dataclasses import dataclass, field
from typing import Any

NUMBER, VECTOR = "number", "vector"
# Fields that say what happened during a step, not how things are (expr.rs, FIELDS with Kind::Event).
_EVENTS = """touch touch_air touch_strength shot bump demo got_demoed jump flip regained_flip flip_reset
last_touch touched goal concede"""
EVENTS = frozenset(_EVENTS.split())
_VECTORS = "pos vel angvel forward up right own_goal opp_goal own_net opp_net"
VECTORS = frozenset(_VECTORS.split())
_NUMBERS = "x y z speed boost team air_time wall_dist ceiling_dist touch_strength dt"
NUMBERS = frozenset(_NUMBERS.split())


@dataclass(frozen=True)
class Node:
    """One part of a formula: `op` and its parts. Leaves: "num" (value), "word" (`me.pos`, `goal`; `it` for
    the car a sum is over), "kept" (a variable's value from the step before), "let" (its value now)."""

    op: str
    args: tuple[Any, ...]
    type: str = NUMBER
    truth: bool = False  # only ever 0 or 1
    events: bool = field(init=False, compare=False, default=False)
    memory: bool = field(init=False, compare=False, default=False)
    past: bool = field(init=False, compare=False, default=False)
    size: int = field(init=False, compare=False, default=1)

    def __post_init__(self) -> None:
        parts = [a for a in self.args if isinstance(a, Node)]
        word = self.args[0].split(".")[-1] if self.op == "word" else ""
        put = object.__setattr__
        put(self, "events", word in EVENTS or any(p.events for p in parts))
        put(self, "memory", self.op in ("kept", "let") or word == "dt" or any(p.memory for p in parts))
        put(self, "past", self.op == "prev" or any(p.past for p in parts))
        put(self, "size", 1 + sum(p.size for p in parts))

    @property
    def state_only(self) -> bool:
        """Of the state alone, so the core scales it to the tick skip (expr.rs, `Uses::state_only`)."""
        return not (self.events or self.memory or self.past)

    @property
    def number(self) -> float | None:
        return self.args[0] if self.op == "num" else None

    @property
    def inner(self) -> Node:
        """Its first part."""
        first: Node = self.args[0]
        return first

    def parts(self) -> Iterator[Node]:
        yield self
        for a in self.args:
            if isinstance(a, Node):
                yield from a.parts()


def num(value: float) -> Node:
    return Node("num", (float(value),), truth=value in (0, 1))


ZERO, ONE = num(0), num(1)


def word(name: str) -> Node:
    last = name.split(".")[-1]
    truth = last not in VECTORS and last not in NUMBERS
    return Node("word", (name,), VECTOR if last in VECTORS else NUMBER, truth)


def counted(a: Node) -> bool:
    """A number of touches (`word(...)` says whether there was one)."""
    return a.op == "word" and a.args[0].endswith(".touch") and not a.truth


def kept(name: str, truth: bool = False) -> Node:
    return Node("kept", (name,), truth=truth)


def let(name: str) -> Node:
    return Node("let", (name,))


def prev(a: Node) -> Node:
    if a.op == "num":
        return a
    if a.events or a.memory or a.past:
        raise ValueError("this cannot be read from the step before")
    return Node("prev", (a,), a.type, a.truth)


_FOLD: dict[str, Callable[[float, float], float]] = {
    "+": lambda a, b: a + b,
    "-": lambda a, b: a - b,
    "*": lambda a, b: a * b,
    "/": lambda a, b: a / b,
    "<": lambda a, b: float(a < b),
    "<=": lambda a, b: float(a <= b),
    ">": lambda a, b: float(a > b),
    ">=": lambda a, b: float(a >= b),
    "==": lambda a, b: float(a == b),
    "!=": lambda a, b: float(a != b),
    "min": min,
    "max": max,
    "pow": lambda a, b: math.pow(a, b),
}
COMPARE = ("<", "<=", ">", ">=", "==", "!=")
_TURNED = {"<": ">", "<=": ">=", ">": "<", ">=": "<="}
_OPPOSITE = {"<": ">=", ">=": "<", ">": "<=", "<=": ">", "==": "!=", "!=": "=="}


def plain(a: Node) -> tuple[float, ...] | None:
    """A direction written with three plain numbers, as those numbers."""
    if a.op != "vec" or any(p.op != "num" for p in a.args):
        return None
    return tuple(p.args[0] for p in a.args)


def binary(op: str, a: Node, b: Node) -> Node:
    x, y = a.number, b.number
    if op in "+-*/" and VECTOR in (a.type, b.type):
        u, v = plain(a) or x, plain(b) or y
        if isinstance(u, tuple) and isinstance(v, tuple) and op in "+-":
            return vector(*(binary(op, num(p), num(q)) for p, q in zip(u, v, strict=True)))
        if isinstance(u, tuple) and isinstance(v, float) and op in "*/" and (op == "*" or v != 0):
            return vector(*(binary(op, num(p), num(v)) for p in u))
        if isinstance(u, float) and isinstance(v, tuple) and op == "*":
            return vector(*(binary(op, num(u), num(p)) for p in v))
    if x is not None and y is not None:
        try:
            return num(_FOLD[op](x, y))
        except (ArithmeticError, ValueError):
            pass  # 1 / 0: left as written, and it pays 0 there as in the core
    if op in ("min", "max"):
        for one, other in ((x, b), (y, a)):
            if one is not None and math.isinf(one):  # `best = np.inf` before a loop
                return other if (one > 0) == (op == "min") else num(one)
        return a if a == b else Node(op, (a, b), truth=a.truth and b.truth)
    if op in COMPARE:
        for one, turned in ((y, op), (x, _TURNED.get(op, op))):  # against np.inf
            if one is not None and math.isinf(one):
                return num(turned == "!=" or ((turned in ("<", "<=")) == (one > 0) and turned != "=="))
        # RLGym 2 counts touches; whether there was one is all a formula knows.
        if counted(a) and ((op == ">" and y == 0) or (op == ">=" and y == 1) or (op == "!=" and y == 0)):
            return word(a.args[0])
        if counted(a) and ((op == "==" and y == 0) or (op == "<" and y == 1) or (op == "<=" and y == 0)):
            return negate(word(a.args[0]))
        for truth, value in ((a, y), (b, x)):
            if truth.truth and value in (0, 1) and op in ("==", "!="):
                return truth if (op == "==") == (value == 1) else negate(truth)
        if a.truth and y == 0 and op in (">", "<="):  # touches > 0
            return a if op == ">" else negate(a)
        if a.truth and y == 1 and op in (">=", "<"):
            return a if op == ">=" else negate(a)
        return Node(op, (a, b), truth=True)
    both = VECTOR in (a.type, b.type)
    if op in "+-" and (inner := alike(a, b)):
        return turn(next(p.args[0] for p in (a, b) if p.op == "turn"), binary(op, *inner))
    if op in "*/" and a.op == "turn" and b.type == NUMBER:
        return turn(a.args[0], binary(op, a.args[1], b))
    if op == "*" and b.op == "turn" and a.type == NUMBER:
        return turn(b.args[0], binary(op, a, b.args[1]))
    if op == "+" and x == 0 and b.type == NUMBER:
        return b
    if op in "+-" and y == 0 and a.type == NUMBER:
        return a
    if op == "-" and x == 0 and b.type == NUMBER:
        return minus(b)
    if op == "-" and a == b:
        return num(0) if not both else vector(ZERO, ZERO, ZERO)
    if op in "*/" and y == 1:
        return a
    if op == "*" and x == 1:
        return b
    if op == "*" and 0 in (x, y) and not both:
        return ZERO
    if op == "/" and x == 0 and b.type == NUMBER:
        return ZERO
    if op in "+-" and b.op == "neg":
        return binary("-" if op == "+" else "+", a, b.args[0])
    if op == "/" and a.type == VECTOR and b == length(a):  # v / |v|
        return Node("norm", (a,), VECTOR)
    if op == "pow" and y == 1:
        return a
    if op in "*/" and y and a.op in ("*", "/") and a.args[1].number:  # x * 120 / 120
        first = a.args[1].number
        factor = (first if a.op == "*" else 1 / first) * (y if op == "*" else 1 / y)
        if abs(factor) >= 1:
            return binary("*", a.args[0], num(factor))
        return binary("/", a.args[0], num(1 / factor))
    return Node(op, (a, b), VECTOR if both else NUMBER, op == "*" and a.truth and b.truth)


def turn(when: Node, v: Node) -> Node:
    """`v` seen with the field turned half a turn, where `when` holds. Kept as a part of its own because
    distances, angles and products of two directions turned alike are what they were."""
    if when == ZERO:
        return v
    if v.op == "turn" and v.args[0] == when:
        return v.args[1] if when == ONE else turned(when, v)
    if when == ONE and v.op == "vec":
        return vector(minus(v.args[0]), minus(v.args[1]), v.args[2])
    return Node("turn", (when, v), VECTOR)


def turned(when: Node, v: Node) -> Node:
    """The same written out, for the core's formulas."""
    x, y, z = (component(v, axis) for axis in range(3))
    return choose(when, vector(minus(x), minus(y), z), v)


def alike(*parts: Node) -> tuple[Node, ...] | None:
    """The parts without their turn, when all are turned by the same condition (a zero or a height is too)."""
    turns = {p.args[0] for p in parts if p.op == "turn"}
    if len(turns) != 1 or not all(p.op == "turn" or _upright(p) for p in parts):
        return None
    return tuple(p.args[1] if p.op == "turn" else p for p in parts)


def _upright(v: Node) -> bool:
    return v.op == "vec" and v.args[0] == ZERO and v.args[1] == ZERO


def minus(a: Node) -> Node:
    if a.op == "neg":
        return a.inner
    if a.op == "vec":
        return vector(*(minus(p) for p in a.args))
    return num(-a.number) if a.number is not None else Node("neg", (a,), a.type)


def truth(a: Node) -> Node:
    """`a` as a condition: whether it is not 0."""
    if a.type == VECTOR:
        raise ValueError("a direction or position is neither true nor false")
    if a.number is not None:
        return num(a.number != 0)
    if counted(a):
        return word(a.args[0])
    return a if a.truth else Node("!=", (a, ZERO), truth=True)


def negate(a: Node) -> Node:
    a = truth(a)
    if a.number is not None:
        return num(1 - a.number)
    if a.op == "not":
        return a.inner
    if a.op in _OPPOSITE:
        return Node(_OPPOSITE[a.op], a.args, truth=True)
    return Node("not", (a,), truth=True)


def both(a: Node, b: Node) -> Node:
    a, b = truth(a), truth(b)
    if a.number is not None:
        return b if a.number else ZERO
    if b.number is not None:
        return a if b.number else ZERO
    return a if a == b else ZERO if a == negate(b) else Node("and", (a, b), truth=True)


def either(a: Node, b: Node) -> Node:
    a, b = truth(a), truth(b)
    if a.number is not None:
        return ONE if a.number else b
    if b.number is not None:
        return ONE if b.number else a
    return a if a == b else ONE if a == negate(b) else Node("or", (a, b), truth=True)


def choose(condition: Node, a: Node, b: Node) -> Node:
    """`a` where `condition` holds, else `b`."""
    condition = truth(condition)
    if condition.number is not None:
        return a if condition.number else b
    if a == b:
        return a
    if a.type != b.type:
        raise ValueError("a number on one side and a direction on the other")
    if condition.op == "not":
        return choose(condition.args[0], b, a)
    if a.type == VECTOR:  # the field turned on one of the two sides only
        for one, other, when in ((a, b, condition), (b, a, negate(condition))):
            if one.op == "turn" and one.args[0] == ONE and one.args[1] == other:
                return turn(when, other)
    # The same condition again inside is already known.
    if a.op == "if" and a.args[0] == condition:
        a = a.args[1]
    if b.op == "if" and b.args[0] == condition:
        b = b.args[2]
    if a == ONE and b == ZERO:
        return condition
    if a == ZERO and b == ONE:
        return negate(condition)
    if a.truth and b.truth:
        if a == ONE:
            return either(condition, b)
        if b == ZERO:
            return both(condition, a)
        if a == ZERO:
            return both(negate(condition), b)
        if b == ONE:
            return either(negate(condition), a)
    if b.op == "if" and b.args[2] == a:  # if(c, x, if(d, y, x))
        return choose(both(negate(condition), b.args[0]), b.args[1], a)
    if a.op == "if" and a.args[2] == b:
        return choose(both(condition, a.args[0]), a.args[1], b)
    return Node("if", (condition, a, b), a.type, a.truth and b.truth)


def vector(x: Node, y: Node, z: Node) -> Node:
    parts = (x, y, z)
    if all(p.op in ("x", "y", "z") for p in parts):
        source = parts[0].inner
        if all(p.op == n and p.args[0] == source for p, n in zip(parts, "xyz", strict=True)):
            return source
    return Node("vec", parts, VECTOR)


def component(v: Node, axis: int) -> Node:
    if v.op == "turn":
        inner = component(v.args[1], axis)
        return inner if axis == 2 else choose(v.args[0], minus(inner), inner)
    if v.op == "vec":
        part: Node = v.args[axis]
        return part
    if v.op == "flat":
        return ZERO if axis == 2 else component(v.args[0], axis)
    if v.op == "neg":
        return minus(component(v.args[0], axis))
    if v.op == "if":
        return choose(v.args[0], component(v.args[1], axis), component(v.args[2], axis))
    if v.op in "+-" and v.type == VECTOR:
        return binary(v.op, component(v.args[0], axis), component(v.args[1], axis))
    return Node("xyz"[axis], (v,))


def length(v: Node) -> Node:
    if (at := plain(v)) is not None:
        return num(math.hypot(*at))
    if v.op == "turn":
        return length(v.args[1])
    return length(v.args[0]) if v.op == "neg" else Node("length", (v,))


def call(name: str, *args: Node) -> Node:
    """A function of the language that gives a number (or, for cross and flat, a direction)."""
    values = [a.number for a in args]
    if name in _FUNCTIONS and all(v is not None for v in values):
        try:
            return num(_FUNCTIONS[name](*values))
        except (ArithmeticError, ValueError):
            pass
    if name in ("dot", "angle") and (inner := alike(*args)):
        return call(name, *inner)
    if name in ("norm", "flat") and args[0].op == "turn":
        return turn(args[0].args[0], call(name, args[0].args[1]))
    flat = [plain(a) for a in args]
    if name == "dot" and None not in flat:
        return num(sum(p * q for p, q in zip(*flat, strict=True)))
    if name == "cross" and None not in flat:
        (a, b, c), (d, e, f) = flat  # type: ignore[misc]
        return vector(num(b * f - c * e), num(c * d - a * f), num(a * e - b * d))
    if name == "flat" and args[0].op == "vec":
        return vector(args[0].args[0], args[0].args[1], ZERO)
    if name == "norm" and flat[0] is not None:
        size = math.hypot(*flat[0])
        return vector(*(num(p / size if size else 0.0) for p in flat[0]))
    if name == "angle" and None not in flat:
        u, v = (call("norm", a) for a in args)
        return num(math.degrees(math.acos(max(-1.0, min(1.0, call("dot", u, v).args[0])))))
    return Node(name, args, VECTOR if name in ("cross", "flat", "norm") else NUMBER)


_FUNCTIONS: dict[str, Callable[..., float]] = {
    "abs": abs,
    "sqrt": math.sqrt,
    "exp": math.exp,
    "log": math.log,
    "sign": lambda x: float((x > 0) - (x < 0)),
}


def over(kind: str, whom: str, inner: Node) -> Node:
    """`sum_mates(inner)` and the like: `inner` for each teammate or opponent (`it`)."""
    if any(p.op == "over" for p in inner.parts()):
        raise ValueError("a loop over cars inside another loop over cars")
    if kind in ("sum", "count") and inner == ZERO:
        return ZERO
    return Node("over", (f"{kind}_{whom}", inner))


# ---------- writing it out ----------
_LEVEL = {"or": 1, "and": 2, "not": 3, **dict.fromkeys(COMPARE, 4), "+": 5, "-": 5, "*": 6, "/": 6, "neg": 7}


def _written(value: float) -> str:
    if not math.isfinite(value):
        raise ValueError("an endless number (inf) is left over")
    text = repr(int(value)) if value == int(value) and abs(value) < 1e15 else f"{value:.9g}"
    return text


def text(a: Node, level: int = 0) -> str:
    """`a` in the formula language, in brackets where what is around it (`level`) needs them."""
    op, args = a.op, a.args
    own = _LEVEL.get(op, 9)
    if op == "num":
        out = _written(args[0])
        own = 7 if args[0] < 0 else 9
    elif op in ("word", "let"):
        out = args[0]
    elif op == "kept":
        out = f"prev({args[0]})"
    elif op in ("or", "and"):
        out = f"{text(args[0], own)} {op} {text(args[1], own + 1)}"
    elif op == "not":
        out = f"not {text(args[0], own)}"
    elif op in COMPARE:
        out = f"{text(args[0], 5)} {op} {text(args[1], 5)}"
    elif op in ("+", "-", "*", "/"):
        out = f"{text(args[0], own)} {op} {text(args[1], own + 1)}"
    elif op == "neg":
        out = f"-{text(args[0], own)}"
    elif op in ("x", "y", "z"):
        inner = args[0]
        if inner.op == "word" and inner.args[0].endswith(".pos"):  # me.pos.x is me.x
            out = f"{inner.args[0][:-4]}.{op}"
        else:
            out = f"{text(inner, 9)}.{op}"
    elif op == "turn":
        whole = turned(args[0], args[1])
        out, own = text(whole), _LEVEL.get(whole.op, 9)
    elif op == "over":
        out = f"{args[0]}({text(args[1])})"
    else:
        out = f"{op}({', '.join(text(arg) for arg in args)})"
    return f"({out})" if own < level else out


def swap(a: Node, old: Node, new: Node) -> Node:
    """`a` with every `old` in it replaced by `new`."""
    if a == old:
        return new
    if not any(isinstance(p, Node) for p in a.args):
        return a
    return Node(a.op, tuple(swap(p, old, new) if isinstance(p, Node) else p for p in a.args), a.type, a.truth)
