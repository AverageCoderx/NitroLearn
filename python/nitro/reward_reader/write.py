"""A reward read (`keep.Step`) written as a built reward's settings: its variables and its terms."""

from __future__ import annotations

from collections import Counter
from typing import Any

from nitro.reward_reader import formula as fo
from nitro.reward_reader.formula import NUMBER, ONE, ZERO, Node, let, text
from nitro.reward_reader.keep import Kept, Step
from nitro.reward_reader.values import NotRead

MOST_VARIABLES, MOST_TERMS, MOST_CONDITIONS = 16, 32, 16  # built.rs
REFERENCE_TICK_SKIP = 8


def terms_of(pay: Node, factor: float = 1.0, inside: bool = False) -> list[tuple[list[Node], Node, float]]:
    """`pay` as a sum of (conditions, value, weight)."""
    if pay == ZERO:
        return []
    if pay.op in "+-" and len(pay.args) == 2 and not inside:  # a sum under a condition stays one value
        a, b = pay.args
        return [*terms_of(a, factor), *terms_of(b, factor if pay.op == "+" else -factor)]
    if pay.op == "neg":
        return terms_of(pay.args[0], -factor, inside)
    if pay.op in "*/" and len(pay.args) == 2:
        a, b = pay.args
        if b.number:
            return terms_of(a, factor / b.number if pay.op == "/" else factor * b.number, inside)
        if pay.op == "*" and a.number is not None:
            return terms_of(b, factor * a.number, inside)
        if pay.op == "*" and a.truth != b.truth:  # touch * height: height when touch
            when, value = (a, b) if a.truth else (b, a)
            return [([*_all(when), *w], v, f) for w, v, f in terms_of(value, factor, True)]
    if pay.op == "if":
        when, a, b = pay.args
        out = [([*_all(when), *w], v, f) for w, v, f in terms_of(a, factor, True)]
        return out + [([*_all(fo.negate(when)), *w], v, f) for w, v, f in terms_of(b, factor, True)]
    if pay.number is not None:
        return [([], ONE, factor * pay.number)]
    if pay.truth:
        return [(_all(pay), ONE, factor)]
    return [([], pay, factor)]


def _all(when: Node) -> list[Node]:
    if when.op == "and":
        return [*_all(when.args[0]), *_all(when.args[1])]
    return [when]


def plainer(whens: list[Node]) -> list[Node]:
    """The conditions without what another one says already: `goal or concede` beside `goal`."""
    while True:
        whens = [w for i, w in enumerate(whens) if w not in whens[:i]]
        for i, w in enumerate(whens):
            others = [*whens[:i], *whens[i + 1 :]]
            if w.op != "or":
                continue
            if any(part in others for part in w.args):
                whens = others
                break
            left = [part for part in w.args if fo.negate(part) not in others]
            if len(left) == 1:
                whens = [*whens[:i], *_all(left[0]), *whens[i + 1 :]]
                break
        else:
            return whens


def shared(step: Step) -> tuple[Step, list[Kept]]:
    """Long pieces used more than once become variables worked out first: every formula stays short."""
    named: list[Kept] = []
    taken = {k.name for k in step.kept}
    while len(named) + len(step.kept) < MOST_VARIABLES:
        seen: Counter[Node] = Counter()
        for root in [step.pay, *(k.next for k in step.kept), *(k.next for k in named)]:
            for part in root.parts():
                if part.type == NUMBER and part.size >= 6 and not _of_a_loop(part):
                    seen[part] += 1
        best = max(seen.items(), key=lambda s: (s[0].size - 1) * (s[1] - 1), default=None)
        if best is None or best[1] < 2:
            break
        n = 1 + len(named)
        while f"part_{n}" in taken:
            n += 1
        taken.add(f"part_{n}")
        name, piece = let(f"part_{n}"), best[0]
        step = Step(
            fo.swap(step.pay, piece, name),
            [Kept(k.name, k.start, fo.swap(k.next, piece, name)) for k in step.kept],
        )
        # A piece holding an earlier one comes after it: those that use this one move behind it.
        named = [Kept(k.name, k.start, fo.swap(k.next, piece, name)) for k in named]
        named.append(Kept(f"part_{n}", 0.0, piece))
    return step, _in_order(named)


def _in_order(named: list[Kept]) -> list[Kept]:
    out: list[Kept] = []
    left = list(named)
    while left:
        done = {k.name for k in out}
        for k in left:
            needs = {p.args[0] for p in k.next.parts() if p.op == "let"}
            if needs <= done:
                out.append(k)
                left.remove(k)
                break
        else:
            raise NotRead("this reward is too tangled for a formula")
    return out


def _of_a_loop(a: Node) -> bool:
    """Whether `a` reads `it`, which only means something inside its loop."""
    return any(p.op == "word" and p.args[0].startswith("it.") for p in a.parts()) and a.op != "over"


def block(step: Step, title: str, weight: float, tick_skip: int) -> dict[str, Any]:
    """The built reward: paid once per decision as in RLGym, whatever the tick skip it was made for."""
    whole = max([step.pay.size, *(k.next.size for k in step.kept)])
    parts = terms_of(step.pay)
    named: list[Kept] = []
    longest = max((v.size + sum(w.size for w in whens) for whens, v, _ in parts), default=0)
    if longest > 300 or len(parts) > MOST_TERMS or whole > 300:
        step, named = shared(step)
        parts = terms_of(step.pay)
    if len(parts) > MOST_TERMS or any(len(w) > MOST_CONDITIONS for w, _, _ in parts):
        parts = [([], step.pay, 1.0)]
    terms: list[dict[str, Any]] = []
    for whens, value, factor in parts:
        whens = plainer(whens)
        if any(fo.negate(w) in whens for w in whens):  # never true
            continue
        # What is paid for the state alone is scaled to the tick skip by the core: undone here.
        if value.state_only and all(w.state_only for w in whens):
            factor *= REFERENCE_TICK_SKIP / tick_skip
        term: dict[str, Any] = {}
        if whens:
            term["when"] = [text(w) for w in whens]
        term["value"] = text(value)
        if factor != 1:
            term["weight"] = float(f"{factor:.9g}")
        terms.append(term)
    if not terms:
        raise NotRead("this reward never pays anything")
    out: dict[str, Any] = {"name": "built", "title": title, "weight": weight}
    variables = [*named, *step.kept]
    if len(variables) > MOST_VARIABLES:
        raise NotRead(f"it keeps more than {MOST_VARIABLES} numbers from step to step")
    if variables:
        out["vars"] = [{"name": k.name, "start": k.start, "next": text(k.next)} for k in variables]
    out["terms"] = terms
    return out
