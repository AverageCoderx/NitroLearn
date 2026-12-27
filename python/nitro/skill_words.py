"""The skill check in plain words: what `nitro skills` prints for each drill, and reading it back for the
dashboard's table. Free of PyTorch, which nitro.skills needs and the dashboard does not load."""

from __future__ import annotations

import math
import re
from typing import Any

# What each skill of `nitro skills` is: the drill, and what its score counts.
SKILLS = {
    "ball_touch": "Touch a ball at rest",
    "recovery": "Land on its wheels",
    "boost_pickup": "Collect boost",
    "shot": "Score in an empty net",
    "save": "Save a shot",
    "aerial_touch": "Touch a ball in the air",
    "kickoff_duel": "Win the kickoff against a scripted rusher",
    "fifty_fifty": "Win a 50/50 against a scripted chaser",
    "wall_read": "Reach a ball coming off a side wall",
}
MEASURES = {
    "time_to_touch": "seconds until it touches",
    "time_to_land": "seconds until it lands",
    "boost_collected": "boost collected in 20 seconds",
    "goal_rate": "share of tries scored",
    "save_rate": "share of shots kept out",
    "time_to_first_touch": "seconds until the first touch",
    "first_touch_share": "share of kickoffs touched first",
    "win_share": "share of 50/50s won",
}
# The other numbers a drill gives besides its score.
_OTHERS = {
    "touch_rate": "touched it in",
    "landing_rate": "landed in",
    "first_touch_rate": "somebody touched it in",
    "first_touch_share": "touched it first in",
    "time_to_first_touch": "first touch after",
    "time_to_goal": "scored after",
    "ball_y_after_touch": "ball after the touch, from the middle (minus: its own half)",
    "ball_progress": "ball moved forward by",
}


def number(metric: str, value: float, more: int = 0) -> str:
    """`value` of a drill's `metric` as people read it: a share in percent, a time in seconds; with `more`
    decimals than usual."""
    if math.isnan(value):
        return "none"
    if metric.endswith(("_share", "_rate")):
        return f"{_short(value * 100, more)}%"
    if "time" in metric:
        return f"{_short(value, 1 + more)}s"
    return _short(value, more)


def beside(metric: str, value: float, bar: float) -> tuple[str, str]:
    """A score and its bar as people read them. A near miss needs its decimals: "45%" beside a bar of 45%
    makes no sense."""
    more = 0
    while value != bar and more < 3 and number(metric, value, more) == number(metric, bar, more):
        more += 1
    return number(metric, value, more), number(metric, bar, more)


def _short(value: float, decimals: int) -> str:
    text = f"{value:,.{decimals}f}"
    return text.rstrip("0").rstrip(".") if decimals else text


def line(
    task: str, metric: str, value: float, bar: float, higher_is_better: bool, others: dict[str, float]
) -> str:
    """A drill's result: 'Touch a ball at rest: over the bar - seconds to touch 1.9s (bar: at most 3s)'."""
    has = value >= bar if higher_is_better else value <= bar
    shown = beside(metric, value, bar)
    extras = "".join(f"; {_OTHERS.get(m, _plain(m))} {number(m, v)}" for m, v in others.items())
    return (
        f"{SKILLS.get(task, _plain(task))}: {'over the bar' if has else 'not yet'} - "
        f"{MEASURES.get(metric, _plain(metric))} {shown[0]} "
        f"(bar: {'at least' if higher_is_better else 'at most'} {shown[1]}){extras}"
    )


def _plain(name: str) -> str:
    return name.replace("_", " ")


_LINE = re.compile(
    r"^(?P<skill>[^:\n]+): (?P<said>has it|over the bar|not yet) - (?P<measure>.+) "
    r"(?P<value>[\d.,-]+|none)(?P<unit>[s%]?) \(bar: at (?P<way>least|most) (?P<bar>[\d.,]+)[s%]?\)",
    re.MULTILINE,
)


def rows(text: str) -> list[dict[str, Any]]:
    """The drills in what `nitro skills` printed, one row each."""
    tasks = {words: task for task, words in SKILLS.items()}
    return [
        {
            "task": tasks.get(found["skill"], found["skill"].replace(" ", "_")),
            "skill": found["skill"],
            "measure": found["measure"],
            "value": found["value"],
            "bar": found["bar"],
            "unit": found["unit"],
            "has": found["said"] != "not yet",
            "lower_is_better": found["way"] == "most",
        }
        for found in _LINE.finditer(text)
    ]
