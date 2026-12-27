"""The report at the top of a bot's Overview: what changed in it since its page was last looked at, a day or a
week ago, or since the newest settings change. It holds the newest stretch of its training against the one
before that moment and names only what differs by more than the bot's own ups and downs; what was measured in
matches or drills comes first, for counts from games against itself do not say whether it got better.
It only reads the bot's files. Loads no PyTorch."""

from __future__ import annotations

import json
import math
import statistics
import threading
import time
from collections.abc import Sequence
from dataclasses import dataclass
from itertools import pairwise
from pathlib import Path
from typing import TYPE_CHECKING, Any

from nitro import decline, goback, measured, settings_history, strength, timeline
from nitro.dashboard import bots, changes, charts, coach, describe, edits
from nitro.dashboard.rewards import decisions_a_minute
from nitro.dashboard.safe import safe as _safe
from nitro.runs import RunFolder

DAY = 86400.0
AWAY = 30 * 60.0  # this long without a look, and the next one is "since you last looked"
MIN_ROUNDS = 40  # rounds of training since then: fewer say nothing
STRETCH = 30  # the fewest rounds in each of the two stretches held against each other
SAMPLE = 480  # the most rounds read of each
# A difference counts from this many standard errors on (measured on made-up numbers that only wander: under 1
# in 100 a number is named, 1 in 20 where one round hardly differs from the next) ...
SURE = 3.5
MATTERS = 0.15  # ... and from this share of the number itself ...
MATTERS_POINTS = 3.0  # ... or, for a percentage, this many points
FAR, FAR_POINTS = (
    3.0,
    20.0,
)  # three times as much, or this many points: enough where no round reaches the others
LEAST = 0.02  # counts a minute below this on both sides are left out
PAY_POINTS = 6.0  # a reward's share of all pay that moved by this many points
SHOWN = 6  # differences named; the rest are counted
FILE = "looked.json"  # in the runs folder's .dashboard: when each bot's page was last looked at

TOUCHES = "touches_per_minute"
# What is held against each other, the most telling first: (column, its name in a sentence).
PLAY = (
    ("fired_goal", "goals"),
    ("shots_per_minute", "shots"),
    ("saves_per_minute", "saves"),
    (TOUCHES, "ball touches"),
    ("aerial_touches_per_minute", "touches in the air"),
    ("dribbles_per_minute", "dribbles"),
    ("flicks_per_minute", "flicks"),
    ("double_taps_per_minute", "double taps"),
    ("flip_resets_per_minute", "flip resets"),
    ("mustys_per_hour", "mustys"),
    ("passes_per_minute", "passes"),
    ("double_commits_per_minute", "double commits"),
    ("nobody_back_share", "time with its net left empty"),
    ("demos_per_minute", "demos"),
    ("speed_kmh", "speed"),
    ("supersonic_share", "time at top speed"),
    ("in_air_share", "time in the air"),
    ("ball_on_car_share", "time with the ball on its car"),
    ("boost_held", "boost in the tank"),
)


# A bot that hardly finds the ball does these by accident: not named below this many ball touches a minute.
TRICKS = {
    "dribbles_per_minute",
    "flicks_per_minute",
    "double_taps_per_minute",
    "flip_resets_per_minute",
    "mustys_per_hour",
}
FINDS_BALL = 10.0


@dataclass(frozen=True)
class Difference:
    column: str
    name: str
    unit: str
    was: float
    now: float

    sure: bool = True  # False: about the same

    @property
    def up(self) -> bool:
        return self.now > self.was

    def view(self) -> dict[str, Any]:
        return {
            "chart": self.column,
            "name": self.name,
            "unit": self.unit,
            "was": self.was,
            "now": self.now,
            "up": self.up,
            "sure": self.sure,
        }


def _mean_and_error(values: Sequence[float]) -> tuple[float, float]:
    """The mean of a stretch's rounds and its standard error. One round is much like the one before it, which
    leaves fewer independent ones: counted by how alike neighbours are (an AR(1) series)."""
    n, mean = len(values), statistics.fmean(values)
    apart = [v - mean for v in values]
    whole = sum(d * d for d in apart)
    if whole <= 0:
        return mean, 0.0
    alike = sum(a * b for a, b in pairwise(apart)) / whole
    alike = min(0.97, max(0.0, alike + (1 + 3 * alike) / n))  # a short stretch makes it look smaller
    return mean, math.sqrt(whole / (n - 1) / n * (1 + alike) / (1 - alike))


def differs(
    was: Sequence[float | None], now: Sequence[float | None], unit: str
) -> tuple[float, float] | None:
    """The means of two stretches of rounds when they differ by more than the rounds' own ups and downs
    explain and by enough to matter; None when they do not, or hold too few numbers to say."""
    held = [[v for v in part if v is not None] for part in (was, now)]
    if any(
        len(part) < STRETCH // 2 or len(part) < len(all_) // 2
        for part, all_ in zip(held, (was, now), strict=True)
    ):
        return None
    (a, error_a), (b, error_b) = map(_mean_and_error, held)
    apart = abs(b - a)
    enough = MATTERS_POINTS if unit == "%" else MATTERS * max(abs(a), abs(b))
    if not apart or apart < enough or (unit.startswith("/") and max(a, b) < LEAST):
        return None
    sure = apart > SURE * math.hypot(error_a, error_b)
    return (a, b) if sure or _clear_apart(held[0], held[1], a, b, unit) else None


def _clear_apart(was: list[float], now: list[float], a: float, b: float, unit: str) -> bool:
    """Whether hardly any round of one stretch reaches the other's, and by far: a bot that learns fast moves
    within its stretches too, which looks like wandering to `_mean_and_error`."""
    low, high = (was, now) if a < b else (now, was)
    if statistics.quantiles(low, n=10)[8] >= statistics.quantiles(high, n=10)[0]:
        return False
    return abs(b - a) >= FAR_POINTS if unit == "%" else max(abs(a), abs(b)) >= FAR * min(abs(a), abs(b))


def _spread(first: int, end: int) -> list[int]:
    """At most `SAMPLE` rows evenly over those from `first` up to `end`."""
    count = end - first
    return [first + k * count // min(count, SAMPLE) for k in range(min(count, SAMPLE))]


def stretches(first: int, count: int) -> tuple[range, range] | None:
    """The rows to hold against each other: the newest, and as many before row `first` (from its first row
    on, where there is nothing before). None while there are too few."""
    since = count - first
    if since < MIN_ROUNDS:
        return None
    length = max(STRETCH, since // 3)
    if first >= STRETCH:
        return range(max(0, first - length), first), range(count - length, count)
    return range(first, first + length), range(count - length, count)


def compared(folder: RunFolder, m: bots.Metrics, was: range, now: range) -> dict[str, list[Any]]:
    """What the bot does more or less of in the rows `now` than in `was`, and whose reward's share of all its
    pay moved."""
    shown = {chart.id: chart for chart in charts.catalog(m.header, decisions_a_minute(folder))}
    names = [(column, name) for column, name in PLAY if column in shown]
    pays = [c for c in m.header if c.startswith("paid_abs_")]
    rows = _spread(was.start, was.stop), _spread(now.start, now.stop)
    columns = ["agent_steps", *(c for c, _ in names), *pays]
    begun = charts.begun_anew(folder)
    tables = [_settled(m.values(columns, r, every=True), *begun) for r in rows]
    found = []
    touches = [v for v in tables[1].get(TOUCHES, []) if v is not None]
    young = bool(touches) and statistics.fmean(touches) < FINDS_BALL
    for column, name in names:
        if young and column in TRICKS:
            continue
        scale, unit = shown[column].scale, shown[column].unit
        was_now = [[None if v is None else v * scale for v in table[column]] for table in tables]
        if (means := differs(was_now[0], was_now[1], unit)) is not None:
            found.append(Difference(column, name, unit, *means))
        elif column == PLAY[0][0] and all(held := [[v for v in part if v is not None] for part in was_now]):
            found.append(
                Difference(column, name, unit, statistics.fmean(held[0]), statistics.fmean(held[1]), False)
            )
    # Until it finds the ball, how often it touches it says the most.
    found.sort(key=lambda d: not (d.column == TOUCHES and min(d.was, d.now) < FINDS_BALL))
    return {"play": found, "pay": _pay(tables, pays) if len(pays) > 1 else []}


def _settled(
    table: dict[str, list[float | None]], begun: list[int], after: float
) -> dict[str, list[float | None]]:
    """`table` without the rounds just after its games began anew."""
    calm = charts.settled(table["agent_steps"], begun, after)
    return {column: [v for v, ok in zip(values, calm, strict=True) if ok] for column, values in table.items()}


def _pay(tables: list[dict[str, list[float | None]]], pays: list[str]) -> list[Difference]:
    shares: list[dict[str, list[float | None]]] = []
    for table in tables:
        sums = [sum(table[c][k] or 0.0 for c in pays) for k in range(len(table[pays[0]]))]
        shares.append(
            {
                c: [100 * (v or 0.0) / s if s else None for v, s in zip(table[c], sums, strict=True)]
                for c in pays
            }
        )
    found = []
    for column in pays:
        means = differs(shares[0][column], shares[1][column], "%")
        if means is not None and abs(means[1] - means[0]) >= PAY_POINTS:
            label = column[len("paid_abs_") :]
            found.append(Difference(f"share_{label}", describe.label(label), "%", *means))
    return sorted(found, key=lambda d: -abs(d.now - d.was))


# ---------- what was measured ----------
def checked(folder: RunFolder, start: int, end: int) -> list[dict[str, Any]]:
    """The matches and drills whose newest result is from after `start` agent steps, each against the newest
    one from before: {"text", "better" (True, False, None: no clear difference)}."""
    out = _match(folder.root, start, end)
    ratings = []
    for r in strength.one_scale(strength.read(folder.root / strength.FILE))["ratings"]:
        try:
            error = (float(r["high"]) - float(r["low"])) / (2 * 1.959964)
            ratings.append(decline.Check(int(r["agent_steps"]), float(r["rating"]), error))
        except (KeyError, TypeError, ValueError):
            continue
    if (pair := _pair(ratings, start, end)) is not None:
        was, now = pair
        out.append({"text": f"Strength {now.value:.0f}, it was {was.value:.0f}", "better": _surely(was, now)})
    return out + _skills(folder.root / "skills.csv", start, end)


def _match(root: Path, start: int, end: int) -> list[dict[str, Any]]:
    """The newest match of a save made since against one of its own from before (Test it against another)."""
    met = [
        one
        for one in measured.read(root)
        if one["kind"] == "eval"
        and one.get("against_steps") is not None
        and one["against_steps"] <= start < one["steps"] <= end
    ]
    if not met or met[-1].get("share") is None:
        return []
    last = met[-1]
    better = True if last["low"] > 0.5 else False if last["high"] < 0.5 else None
    then = bots._short(last["against_steps"])
    text = f"{last['share']:.0%} of the goals ({last['low']:.0%} to {last['high']:.0%} allowing for luck)"
    return [{"text": f"{text} against its save at {then} steps", "better": better}]


def _pair(
    checks: Sequence[decline.Check], start: int, end: int
) -> tuple[decline.Check, decline.Check] | None:
    before = [c for c in checks if c.steps <= start]
    after = [c for c in checks if start < c.steps <= end]
    return (before[-1], after[-1]) if before and after else None


def _surely(was: decline.Check, now: decline.Check) -> bool | None:
    apart = now.value - was.value
    return apart > 0 if abs(apart) > 1.959964 * math.hypot(was.error, now.error) else None


def _skills(file: Path, start: int, end: int) -> list[dict[str, Any]]:
    """The drills it reaches the bar in now and did not before, and those it lost."""
    try:
        rows = coach.read_skills(file)
    except (OSError, ValueError):
        return []
    before: dict[str, bool] = {}
    after: dict[str, bool] = {}
    for row in rows:
        steps, task = coach._steps(row), row.get("task", "")
        if task in coach.SKILLS and 0 <= steps <= end:
            part = before if steps <= start else after
            part[task] = row.get("above_bar", "").strip().lower() == "true"
    both = [task for task in coach.SKILLS if task in before and task in after]
    won = [coach.SKILLS[t].label for t in both if after[t] and not before[t]]
    lost = [coach.SKILLS[t].label for t in both if before[t] and not after[t]]
    out = []
    if won:
        out.append({"text": f"New over the bar in the skill check: {_joined(won)}", "better": True})
    if lost:
        out.append({"text": f"Under the bar again in the skill check: {_joined(lost)}", "better": False})
    return out


def best_plays(root: Path, start: int) -> list[dict[str, Any]]:
    """Up to three of the best plays found in its games since `start` agent steps (the Watch dialog's Find its
    best plays): {"n" (its place in the recording), "name", "new" (never seen of this bot before)}."""
    if not (root / "best_plays.nlrec").is_file():
        return []
    try:
        plays = json.loads((root / "best_plays.json").read_text(encoding="utf-8"))["plays"]
        found = [
            {"n": n, "name": str(play["name"]), "new": bool(play["new"])}
            for n, play in enumerate(plays)
            if int(play["steps"]) > start
        ]
    except (OSError, ValueError, KeyError, TypeError):
        return []
    return sorted(found, key=lambda play: not play["new"])[:3]


# ---------- the words ----------
def _joined(names: Sequence[str]) -> str:
    return names[0] if len(names) == 1 else f"{', '.join(names[:-1])} and {names[-1]}"


def headline(play: Sequence[Difference], checks: Sequence[dict[str, Any]]) -> tuple[str, str]:
    """(the report in one sentence, its look: "good", "bad" or "")."""
    better, worse = [c for c in checks if c["better"]], [c for c in checks if c["better"] is False]
    if better and not worse:
        return "It got better.", "good"
    if worse and not better:
        return "It got worse.", "bad"
    if better:
        return "Better in one thing, worse in another.", ""
    play = [d for d in play if d.sure]  # the goals are shown also when they stayed as they were
    more = [d.name for d in play[:SHOWN] if d.up][:3]
    fewer = [d.name for d in play[:SHOWN] if not d.up and d.unit.startswith("/")][:3]
    less = [d.name for d in play[:SHOWN] if not d.up and not d.unit.startswith("/")][:3]
    kinds = (("more", more), ("fewer", fewer), ("less", less))
    said = [f"{word} {_joined(names)}" for word, names in kinds if names]
    if not said:
        return "No clear change in how it plays.", ""
    text = "; ".join(said)
    return text[:1].upper() + text[1:] + ".", ""


# ---------- since when ----------
@dataclass(frozen=True)
class Since:
    id: str
    at: float | None
    steps: int


def _now(folder: RunFolder, steps: int) -> timeline.Point | None:
    """Where it stands and since when, by its newest numbers; None after going back to a save, which wrote
    them anew."""
    at = bots._modified(folder.metrics)
    return timeline.Point(at, steps) if at > bots._modified(folder.root / goback.HISTORY) else None


def moments(folder: RunFolder, steps: int, looked: timeline.Point | None, now: float) -> list[Since]:
    """The moments a report can begin at, each with the agent steps it stood at then. Training it went back
    from since is not in its numbers any more: the moment moves to the save it went back to."""
    known = timeline.points(folder, _now(folder, steps))
    found = []
    if looked is not None:
        found.append(Since("look", looked.at, looked.steps))
    for ident, back in (("day", DAY), ("week", 7 * DAY)):
        if (at := timeline.steps_at(known, now - back)) is not None:
            found.append(Since(ident, now - back, at))
    if marks := changes.marks(folder):
        found.append(Since("change", marks[-1].get("at"), int(marks[-1]["steps"])))
    found.append(Since("start", None, 0))
    history = goback.history(folder.root)
    returned = {turn.get("put_back") for turn in history}
    turns = [turn for turn in history if "to" in turn and turn.get("id") not in returned]
    out = []
    for since in found:
        later = [int(t["to"]) for t in turns if since.at is not None and float(t["at"]) > since.at]
        out.append(Since(since.id, since.at, min([since.steps, *later])))
    return [since for since in out if since.steps <= steps]


def _went(folder: RunFolder, since: float) -> dict[str, int]:
    """How often its training started, and ended by a problem, after `since`."""
    lines = [line for line in timeline.read(folder.root) if float(line["at"]) > since]
    return {
        "starts": sum(line["what"] == timeline.START for line in lines),
        "problems": sum(line["what"] == timeline.END and line.get("how") == "problem" for line in lines),
        "back": sum(float(t["at"]) > since and "to" in t for t in goback.history(folder.root)),
    }


def _trained(m: bots.Metrics, first: int) -> float:
    """The seconds it trained from row `first` on, by its steps and their speed."""
    rows = m.rows_from(max(0, first - 1))
    table = m.values(["agent_steps", "steps_per_second"], rows)
    total, before = 0.0, None
    for steps, speed in zip(table["agent_steps"], table["steps_per_second"], strict=True):
        if steps is None:
            continue
        if before is not None and speed and steps > before:
            total += (steps - before) / speed
        before = steps
    return total


def report(
    folder: RunFolder, span: str, looked: timeline.Point | None, now: float | None = None
) -> dict[str, Any]:
    """The report since `span` ("" picks the first moment with enough training since): what the page shows."""
    now = time.time() if now is None else now
    m = bots.metrics(folder)
    steps = int(m.value("agent_steps", m.count - 1) or 0) if m.count else 0
    if not steps:
        return {"none": True}
    spans = moments(folder, steps, looked, now)
    first = {since.id: m.after(since.steps) if since.steps else 0 for since in spans}
    enough = [since for since in spans if stretches(first[since.id], m.count) is not None]
    if not enough and not span:
        return {"none": True}  # its first minutes: the head says what to expect
    picked = next((s for s in spans if s.id == span), None) or next(iter(enough), spans[-1])
    start = first[picked.id]
    marks = [mark for mark in changes.marks(folder) if picked.steps <= mark["steps"] <= steps]
    pair = stretches(start, m.count)
    found = compared(folder, m, *pair) if pair is not None else {"play": [], "pay": []}
    checks = checked(folder, picked.steps, steps)
    title, look = headline(found["play"], checks)
    if pair is None and not checks:
        title, look = (
            ("It has not trained since." if start >= m.count else "Too little training to tell."),
            "",
        )
    seen = next((s for s in spans if s.id == "look"), None)
    chart = found["play"][0].column if found["play"] else PLAY[3][0]
    view = charts.view(folder, 0, [chart], m=m)
    saves = [int(p.name) for p in bots.saves_of(folder)]
    then = [s for s in saves[:-1] if s <= max(picked.steps, saves[0])]
    began = pair is not None and pair[0].start >= start  # held against its own first rounds since
    return {
        "span": picked.id,
        "spans": [{"id": s.id, "at": s.at, "enough": s in enough} for s in spans],
        "at": picked.at,
        "from": picked.steps,
        "to": steps,
        "steps": steps - picked.steps,
        "trained": _trained(m, start) if start < m.count else 0.0,
        "saves": sum(s > picked.steps for s in saves),
        "headline": title,
        "look": look,
        "measured": checks,
        "play": [d.view() for d in found["play"][:SHOWN]],
        "more": max(0, len(found["play"]) - SHOWN),
        "pay": [d.view() for d in found["pay"][:2]],
        "plays": best_plays(folder.root, picked.steps),
        "changes": [{"steps": mark["steps"], "lines": mark["lines"]} for mark in marks],
        "other_games": _other_games(folder, picked.steps, steps),
        "began": began,
        # Its goals (or what changed most) over all of its training.
        "chart": next(
            ({**c, "points": view["series"][chart]} for c in view["charts"] if c["id"] == chart), None
        ),
        # The last look, when too little was trained since to report from there.
        "seen": {"at": seen.at, "trained": _trained(m, first["look"]) if first["look"] < m.count else 0.0}
        if seen is not None and seen not in enough and picked.id != "look"
        else None,
        "against": then[-1] if then and not began else None,  # the save to play its newest one against
        **(_went(folder, picked.at) if picked.at is not None else {"starts": 0, "problems": 0, "back": 0}),
    }


def _other_games(folder: RunFolder, start: int, end: int) -> bool:
    """Whether how its games begin or are played was changed in between: its counts then differ for that
    alone."""
    for entry in settings_history.read(folder.root):
        if start <= entry["steps"] <= end:
            for change in entry["changes"]:
                if str(change.get("key", "")).split(".")[0] in (
                    "state_setters",
                    "lessons",
                    "terminals",
                    "env",
                ):
                    return True
    return False


# ---------- when its page was looked at ----------
class Looks:
    """When each bot's page was last looked at, and how far the bot was: {"at", "steps"} of the last look and
    "from", the look before the pause that a report begins at."""

    def __init__(self, file: Path) -> None:
        self._file, self._lock = file, threading.Lock()

    def _all(self) -> dict[str, Any]:
        try:
            data = json.loads(self._file.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return {}
        return data if isinstance(data, dict) else {}

    def look(self, bot: str, steps: int, now: float) -> None:
        """The bot's page is being looked at now."""
        with self._lock:
            kept = self._all()
            last = kept.get(bot)
            entry = last if isinstance(last, dict) else {}
            begin = entry.get("from")
            if entry and now - _number(entry.get("at")) >= AWAY:
                begin = {"at": _number(entry.get("at")), "steps": int(_number(entry.get("steps")))}
            elif entry and now - _number(entry.get("at")) < 60 and entry.get("steps") == steps:
                return  # as it is noted
            kept[bot] = {"at": round(now, 1), "steps": steps, "from": begin}
            here = {name for name in kept if (self._file.parents[1] / name).is_dir()} | {bot}
            try:
                self._file.parent.mkdir(parents=True, exist_ok=True)
                edits.save(self._file, json.dumps({name: kept[name] for name in sorted(here)}, indent=1))
            except OSError:
                return  # a full disk: the report then goes by days

    def before(self, bot: str, steps: int) -> timeline.Point | None:
        """The look to report since; None without one, or when the bot is a new one of the same name."""
        entry = self._all().get(bot)
        begin = entry.get("from") if isinstance(entry, dict) else None
        if not isinstance(begin, dict):
            return None
        point = timeline.Point(_number(begin.get("at")), int(_number(begin.get("steps"))))
        return point if 0 < point.steps <= steps and point.at > 0 else None


def _number(value: Any) -> float:
    return float(value) if isinstance(value, int | float) and math.isfinite(value) else 0.0


class LatelyApi:
    """Mixed into `Api`: every public method is callable from the page."""

    _runs: Path
    _looks: Looks | None = None

    if TYPE_CHECKING:

        def _folder(self, name: str) -> RunFolder: ...

    @_safe
    def bot_lately(self, name: str, span: str = "", looking: bool = False) -> dict[str, Any]:
        """The bot's report since `span` ("look", "day", "week", "change", "start"; "" lets it choose).
        `looking`: somebody is at the page now, which notes when."""
        folder = self._folder(name)
        if self._looks is None:
            self._looks = Looks(self._runs / ".dashboard" / FILE)
        m = bots.metrics(folder)
        steps = int(m.value("agent_steps", m.count - 1) or 0) if m.count else 0
        if looking and steps:
            self._looks.look(name, steps, time.time())
        looked = self._looks.before(name, steps)
        return report(folder, span, looked)
