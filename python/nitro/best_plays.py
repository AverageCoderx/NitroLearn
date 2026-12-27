"""`nitro best-plays`: plays many minutes of games with a bot's save as fast as the processor can, finds the
best moments by themselves and keeps them as one recording for the match viewer, best first.

What a car did is marked in the frames by the core (`nitro_core::mechanics`): aerial touches, dribbles,
flicks, double taps, flip resets, shots, saves and demolitions. A play is a goal with what its scorer did just
before it, or a save, a double tap or a flip reset that ended in no goal. `score` is a matter of taste, not a
measure of strength: the rarer and harder, the more points."""

from __future__ import annotations

import dataclasses
import json
import time
from collections import Counter
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np

from nitro.viewer import recording as layouts

if TYPE_CHECKING:
    from nitro.config import NitroConfig

FILE = f"best_plays{layouts.SUFFIX}"  # in the bot's folder: the last search's recording
SEEN = "best_plays.json"  # in the bot's folder: how often each kind of play was found, over all searches
MOST = 8  # plays kept
DAY = 24 * 3600.0  # seconds a play stays among the best before newer searches replace it
FPS = 60
BUILD_UP = 6.0  # seconds before a goal that belong to its play
LEAD, TAIL = 1.5, 1.5  # seconds shown before a play's first move and after its last
SHORTEST = 3.0
RESTART, GOALS = 1.0, (2.0, 3.0)  # the frame markers (nitro_core::capture)
SCORE_AT = 16
TEAM, FLAGS = layouts.HEAD, layouts.HEAD + 17
GROUND, TOUCHED, MARKS_FROM = 1, 64, 7
AERIAL, DRIBBLE, FLICK, DOUBLE_TAP, RESET, SHOT, SAVE, DEMO = (1 << bit for bit in range(8))
KMH = 0.036  # uu/s to km/h


@dataclass
class Play:
    """One moment: `first` and `last` are frames of the games it was found in."""

    kind: str
    first: int
    last: int
    car: int
    team: int
    score: float
    goal: bool
    speed: float = 0.0  # km/h the ball went into the net with
    touches: int = 0  # the scorer's touches in the air, in a row
    new: bool = field(default=False)  # never found in an earlier search
    steps: int = 0  # the save that made it
    time: float = 0.0  # when it was found

    def words(self) -> str:
        """What the viewer and the list say of it."""
        said = [self.kind]
        if self.touches >= 3:
            said.append(f"{self.touches} touches in the air")
        if self.goal:
            said.append(f"{round(self.speed)} km/h")
        return ", ".join(said)


# A play with its frames ([frames, width], real numbers) and its decisions, numbered from its first frame.
Entry = tuple[np.ndarray, list[list[Any]], Play]


def find(frames: np.ndarray, fps: float = FPS) -> list[Play]:
    """Every play in the frames of one arena ([frames, width], real numbers), in order."""
    cars = (frames.shape[1] - layouts.HEAD) // layouts.CAR
    flags = frames[:, FLAGS :: layouts.CAR][:, :cars].astype(np.int64)
    teams = frames[0, TEAM :: layouts.CAR][:cars].astype(int)
    marks, touched = flags >> MARKS_FROM, (flags & TOUCHED) != 0
    starts = np.flatnonzero(frames[:, 0] == RESTART)
    found: list[Play] = []
    taken = np.zeros(len(frames), dtype=bool)
    for goal in np.flatnonzero(np.isin(frames[:, 0], GOALS)).tolist():
        team = GOALS.index(float(frames[goal, 0]))
        begin = max(_before(starts, goal), int(goal - BUILD_UP * fps))
        play = _goal(frames, marks, touched, flags, teams, team, begin, goal, fps)
        if play is not None:
            found.append(play)
            taken[play.first : play.last + 1] = True
    alone = [(SAVE, "Save", 20.0), (DOUBLE_TAP, "Double tap", 26.0), (RESET, "Flip reset", 24.0)]
    for mark, kind, points in alone:
        for at, car in np.argwhere((marks & mark) != 0):
            if taken[at]:
                continue
            at = int(at)
            begin = _before(starts, at)
            later = starts[starts > at]
            end = int(later[0]) - 1 if len(later) else len(frames) - 1
            first, last = max(begin, int(at - 3 * fps)), min(end, int(at + TAIL * fps))
            speed = float(_ball_speed(frames[max(begin, at - 6) : at + 1]).max()) if mark == SAVE else 0.0
            found.append(Play(kind, first, last, int(car), int(teams[car]), points + speed / 10, False))
            taken[first : last + 1] = True
    return sorted(found, key=lambda play: play.first)


def _before(starts: np.ndarray, at: int) -> int:
    """The first frame of the point `at` lies in."""
    earlier = starts[starts <= at]
    return int(earlier[-1]) if len(earlier) else 0


def _ball_speed(frames: np.ndarray) -> np.ndarray:
    speed: np.ndarray = np.linalg.norm(frames[:, 4:7], axis=1) * KMH
    return speed


def _goal(
    frames: np.ndarray,
    marks: np.ndarray,
    touched: np.ndarray,
    flags: np.ndarray,
    teams: np.ndarray,
    team: int,
    begin: int,
    goal: int,
    fps: float,
) -> Play | None:
    """The play that ends in the goal at frame `goal`; None for an own goal or one nobody touched in."""
    last_touches = np.argwhere(touched[begin : goal + 1])
    if not len(last_touches):
        return None
    at, car = last_touches[-1]
    if teams[car] != team:
        return None
    at += begin
    mine = marks[begin : goal + 1, car]
    did = {mark: np.flatnonzero(mine & mark) for mark in (DRIBBLE, FLICK, DOUBLE_TAP, RESET, AERIAL)}
    # The scorer's touches in its last flight: from the last frame it stood on something, or a reset's wheels.
    ground = np.flatnonzero((flags[begin : at + 1, car] & GROUND) != 0)
    flight = begin + (int(ground[-1]) if len(ground) else 0)
    hits = np.flatnonzero(touched[flight : at + 1, car])
    in_air = int((np.diff(hits, prepend=-FPS) > 6).sum()) if len(did[AERIAL]) else 0
    speed = float(_ball_speed(frames[max(begin, goal - 8) : goal + 1]).max())
    resets, taps, flicks = len(did[RESET]), len(did[DOUBLE_TAP]), len(did[FLICK])
    kinds = [
        (bool(taps and resets), "Flip reset double tap goal", 80.0),
        (resets > 1, f"{_count(resets)} flip reset goal", 45.0 + 15 * resets),
        (bool(resets), "Flip reset goal", 45.0),
        (bool(taps), "Double tap goal", 45.0),
        (in_air >= 3 and bool(len(did[AERIAL])), "Air dribble goal", 38.0),
        (bool(flicks), "Flick goal", 32.0),
        (bool(len(did[AERIAL])), "Aerial goal", 22.0),
        (bool(len(did[DRIBBLE])), "Dribble goal", 18.0),
        (speed >= 100, "Fast goal", 14.0),
        (True, "Goal", 8.0),
    ]
    kind, points = next((name, points) for is_it, name, points in kinds if is_it)
    moves = np.concatenate([*did.values(), [at - begin]])
    first = max(begin, min(begin + int(moves.min() - LEAD * fps), int(goal - SHORTEST * fps)))
    return Play(
        kind,
        first,
        goal,
        int(car),
        team,
        points + speed / 8 + 2 * min(in_air, 6),
        True,
        speed,
        in_air if kind.startswith(("Air", "Aerial", "Flip", "Double")) else 0,
    )


def _count(number: int) -> str:
    return {2: "Double", 3: "Triple"}.get(number, f"{number} times")


def best(plays: list[Play], most: int = MOST) -> list[Play]:
    """The best `most` plays, best first; one more of a kind already picked counts two thirds as much each
    time, so that a list is not one move eight times."""
    left, had = list(plays), Counter[str]()
    picked: list[Play] = []
    while left and len(picked) < most:
        play = max(left, key=lambda p: p.score * (2 / 3) ** had[p.kind])
        left.remove(play)
        had[play.kind] += 1
        picked.append(play)
    return picked


def cut(found: list[Entry]) -> tuple[np.ndarray, list[Any], list[dict[str, Any]]]:
    """One recording of the plays, one after another: the frames, the decisions and the list of plays the
    viewer shows. Each entry: its frames, its decisions (numbered from its first frame) and the play."""
    frames, decisions, plays = [], [], []
    base, score = 0, [0, 0]
    for part, made, play in found:
        part = part.copy()
        part[0, 0] = RESTART
        for team in (0, 1):
            part[:, SCORE_AT + team] += score[team] - part[0, SCORE_AT + team]
            score[team] = int(part[-1, SCORE_AT + team])
        frames.append(part)
        decisions += [[base + at, *figures] for at, *figures in made]
        plays.append(
            {
                "from": base,
                "to": base + len(part) - 1,
                "name": play.words(),
                "car": play.car,
                "new": play.new,
                "play": dataclasses.asdict(play),
            }
        )
        base += len(part)
    return np.concatenate(frames), decisions, plays


def earlier(folder: Path, config: NitroConfig) -> list[Entry]:
    """The plays of the last `DAY`, from the bot's last recording: a new search adds to them."""
    try:
        data = layouts.load(folder / FILE)
        cars = int(data["cars"])
        if data["decisionsPerSecond"] != 120 / config.env.tick_skip:
            return []
        scales = np.asarray(layouts.scales(cars), dtype=np.float32)
        frames = layouts.unpack(data["frames"], layouts.width(cars)).astype(np.float32) / scales
        entries: list[Entry] = []
        for one in data["plays"]:
            play = Play(**one["play"])
            if time.time() - play.time < DAY:
                first, last = one["from"], one["to"]
                made = [[d[0] - first, *d[1:]] for d in data["decisions"] if first <= d[0] <= last]
                entries.append((frames[first : last + 1], made, play))
        return entries
    except (OSError, EOFError, ValueError, KeyError, TypeError):
        return []  # none yet, or a damaged one: this search stands alone


@dataclass
class Found:
    data: dict[str, Any] | None  # the recording's page data; None when nothing worth showing was found
    minutes: float  # of play looked through
    plays: list[Play]
    counted: Counter[str]  # every play found, by kind


def search(
    config: NitroConfig,
    state: dict[str, Any],
    minutes: float,
    seed: int,
    *,
    title: str = "",
    seen: dict[str, int] | None = None,
    before: list[Entry] | None = None,
    limit: float = 120.0,
    told: Callable[[float], None] | None = None,
) -> Found:
    """Looks through `minutes` of games (fewer when `limit` seconds are over first): half of them matches from
    kick-offs and half from the bot's own training starts, where more happens; a bot without an opponent plays
    only those. The best of these and of the plays `before` are kept."""
    from nitro.watch import Game

    began, looked = time.monotonic(), 0.0
    kept: list[Entry] = []
    steps = int(state["agent_steps"])
    counted: Counter[str] = Counter()
    game = None
    pieces = [True, False] * max(1, round(minutes)) if config.env.opponents else [False] * round(2 * minutes)
    for index, kickoffs in enumerate(pieces[: max(1, round(2 * minutes))]):
        if looked and time.monotonic() - began > limit:
            break
        game = Game(config, state, seed + index, FPS, kickoffs=kickoffs)
        flat, decisions = [np.asarray(game.start, dtype=np.float32)], []
        for _ in range(round(30 * 120 / game.tick_skip)):
            decision, new = game.decide()
            decisions.append(decision)
            flat.append(np.asarray(new, dtype=np.float32))
        frames = np.concatenate(flat).reshape(-1, game.width)
        looked += 0.5
        plays = find(frames, 120 / game.every)
        counted.update(play.kind for play in plays)
        for play in plays:
            play.steps, play.time = steps, time.time()
            made = [[d[0] - play.first, *d[1:]] for d in decisions if play.first <= d[0] <= play.last]
            kept.append((frames[play.first : play.last + 1], made, play))
        kept.sort(key=lambda entry: -entry[2].score)
        del kept[60:]
        if told is not None:
            told(min(1.0, looked / minutes))
    assert game is not None
    for _, _, play in kept:
        play.new = bool(seen) and play.kind not in (seen or {})
    kept += [entry for entry in before or [] if entry[0].shape[1] == game.width]
    chosen = best([play for _, _, play in kept])
    if not chosen:
        return Found(None, looked, [], counted)
    entries = [next(entry for entry in kept if entry[2] is play) for play in chosen]
    frames, decisions, shown = cut(entries)
    data = layouts.data(
        frames,
        fps=120 / game.every,
        pads=game.pads,
        decisions=decisions,
        decisions_per_second=120 / game.tick_skip,
        title=title,
        subtitle="The best plays found in the last day, best first.",
        attention=game.attention,
        models=game.models,
        short="Best plays",
    )
    data["plays"] = shown
    return Found(data, looked, chosen, counted)


def read_seen(folder: Path) -> dict[str, int]:
    """How often each kind of play was found in this bot's earlier searches."""
    try:
        seen = json.loads((folder / SEEN).read_text(encoding="utf-8"))["seen"]
        return {str(kind): int(count) for kind, count in seen.items()}
    except (OSError, ValueError, KeyError, TypeError, AttributeError):
        return {}


def keep(folder: Path, found: Found, steps: int, seen: dict[str, int]) -> None:
    """Writes the search's recording and list into the bot's folder. A search that found nothing leaves the
    last one's recording where it is."""
    counts = Counter(seen)
    counts.update(found.counted)
    if found.data is not None:
        layouts.save(folder / FILE, found.data)
    note = {
        "steps": steps,
        "minutes": found.minutes,
        "time": time.time(),
        "found": found.data is not None,
        "plays": [
            {"name": play.words(), "new": play.new, "steps": play.steps, "time": play.time}
            for play in found.plays
        ],
        "seen": dict(counts),
    }
    partial = folder / (SEEN + ".part")
    partial.write_text(json.dumps(note), encoding="utf-8")
    partial.replace(folder / SEEN)
