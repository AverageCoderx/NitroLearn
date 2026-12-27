"""The local ladder: your bots rated by matches in the simulator, on this computer only.

Entries are saves of your bots (made here or imported) and the gauntlet's scripted players.
Matches are played on demand, a pair at a time, each a run of points from kickoffs as the gauntlet plays them:
`play_everyone` plays every pair that can meet once more, `play_round` the pairs whose match most narrows the
ratings. Every match is kept in `ladder.json` in the runs folder and the ratings are fitted afresh from all of
them, each game size (1v1, 2v2, 3v3) on its own: Bradley-Terry by maximum likelihood on the strength chart's
scale (400 points = ten to one in goals), the scripted chaser (else the first entry) at 0. An entry not yet
linked to it by goals has no rating.

What is shown beside a rating is how well it compares with your other bots (`rate`): a 95% margin among the
bots the goals can place, or "at least this many points ahead" (behind) where one side hardly scored.
For your own reading, not proof that one setting is better than another.
"""

from __future__ import annotations

import contextlib
import itertools
import json
import math
import os
import stat
import subprocess
import sys
import time
import zlib
from collections.abc import Callable, Iterable, Iterator, Sequence
from dataclasses import asdict, dataclass, field, replace
from functools import partial
from pathlib import Path
from typing import Any, Literal, TypeVar

from nitro.runs import RunFolder  # no PyTorch
from nitro.strength import SCALE, expected
from nitro.typed import COMMAND

FILE = "ladder.json"  # in the runs folder
PLAYING = "ladder.playing.json"  # beside it while matches are played: who plays, and how far it is
ANCHOR_SCRIPT = "chaser"
SCRIPTS = ("idle", "chaser", "goalie", "kickoff", "aerial")
_Z95 = 1.959964
# Goals added each way, shared out over an entry's opponents: added in full to every pair, eight bots that all
# beat the chaser 100-0 would be pulled toward it eight times over.
_PSEUDO = 0.5
_UNPLACED_VARIANCE = (1000.0 / _Z95) ** 2  # an entry without a rating counts as about +-1000 wide
# Fewer goals than this by the lower side of a gap: how wide it is cannot be told, only a least width.
_ENOUGH_GOALS = 10
_SAME_TIME = 2  # seconds: some disks keep a file's time only this finely
_NETWORKS_KEPT = 4 << 30  # bytes of saves kept loaded between matches

SKIPPED = "Not played: "  # starts the line that says why a pair was left out
FINISHED = "Matches played: "  # starts the last line of a round that was not cut short

Kind = Literal["save", "scripted"]
Saves = dict[str, dict[int, int]]  # a bot -> the agent steps of each of its saves -> when that file was made
T = TypeVar("T")


class LadderError(Exception):
    """A plain-English reason the ladder cannot do what was asked."""


class InUse(LadderError):
    """Another program holds the ladder's file (Windows then refuses to read or replace it)."""

    def __init__(self, path: Path) -> None:
        super().__init__(f"{path} is in use by another program: try again in a moment.")


class CannotMeet(LadderError):
    """Two entries whose match the simulator refuses however often it is tried (they see the game
    differently, or one's save is gone): the ladder plays its other pairs. `who`: both names, or the one that
    can never play. `brief`: the reason without their names, the same for every pair it holds for."""

    def __init__(self, reason: str, *who: str, brief: str = "") -> None:
        super().__init__(reason)
        self.who = frozenset(who)
        self.brief = brief or reason


@dataclass(frozen=True)
class Entry:
    name: str
    kind: Kind
    run: str = ""  # a save: its bot's folder name and agent steps
    steps: int = 0
    script: str = ""  # a scripted player's name
    team_size: int = 0  # the game it plays (0 = any: a scripted player)
    added: str = ""
    # When a save's file was made (seconds): with the bot's name and steps, which save this is, also after its
    # bot went back to an earlier save or was replaced by another of its name. 0: not known.
    saved: int = 0

    def describe(self) -> str:
        if self.kind == "save":
            bot, aside, _ = self.run.partition("/")  # a run inside the bot's folder: set aside
            return f"{bot} at {self.steps:,} steps" + (", set aside when it went back" if aside else "")
        return f"scripted {self.script}"

    def same_player(self, other: Entry) -> bool:
        if (self.kind, self.run, self.steps, self.script) != (
            other.kind,
            other.run,
            other.steps,
            other.script,
        ):
            return False
        return not self.saved or not other.saved or abs(self.saved - other.saved) <= _SAME_TIME

    def is_there(self, saves: Saves) -> bool:
        """Whether this save is still among its bot's."""
        made = saves.get(self.run, {}).get(self.steps)
        return made is not None and (not self.saved or abs(made - self.saved) <= _SAME_TIME)


@dataclass(frozen=True)
class Match:
    """`a`'s goals against `b` (won), `b`'s (lost) and points without a goal, from one seed."""

    a: str
    b: str
    won: int
    lost: int
    draws: int
    seed: int
    when: str = ""


@dataclass
class Ladder:
    entries: list[Entry] = field(default_factory=list)
    matches: list[Match] = field(default_factory=list)
    # Pairs (and single entries) that cannot play, and why; found anew by every `find_apart`.
    apart: dict[frozenset[str], str] = field(default_factory=dict)

    def can_meet(self, a: str, b: str) -> bool:
        return playable(self.entry(a), self.entry(b)) is None and not any(
            who in self.apart for who in (frozenset((a,)), frozenset((b,)), frozenset((a, b)))
        )

    def entry(self, name: str) -> Entry:
        for e in self.entries:
            if e.name == name:
                return e
        raise LadderError(
            f"There is no '{name}' on the ladder (on it: {', '.join(self.names()) or 'nobody'})."
        )

    def names(self) -> list[str]:
        return [e.name for e in self.entries]

    def add(self, entry: Entry) -> None:
        if entry.name in self.names():
            raise LadderError(
                f"'{entry.name}' is already on the ladder; give this one another name (--name)."
            )
        self.entries.append(entry)

    def remove(self, name: str) -> None:
        self.entry(name)
        self.entries = [e for e in self.entries if e.name != name]
        self.matches = [m for m in self.matches if name not in (m.a, m.b)]
        self.apart = {who: why for who, why in self.apart.items() if name not in who}

    def sizes(self) -> list[int]:
        """The game sizes on the ladder, smallest first."""
        return sorted({e.team_size for e in self.entries if e.team_size})

    def sized(self, size: int) -> Ladder:
        """The part of the ladder that plays `size` a side: its bots, the scripted players and their matches.
        A 1v1 and a 2v2 rating are never on one scale."""
        entries = [e for e in self.entries if e.team_size in (0, size)]
        names = {e.name for e in entries if e.team_size}
        matches = [m for m in self.matches if m.a in names or m.b in names]
        return Ladder(entries, matches, self.apart)

    def newest(self, saves: Saves) -> list[Entry]:
        """Those who would meet now: each bot's newest save on the ladder, while that save is there, and the
        scripted players."""
        last = self._last(saves)
        return [e for e in self.entries if e.kind != "save" or (last.get(e.run) is e and e.is_there(saves))]

    def moved_on(self, saves: Saves) -> list[str]:
        """The bots whose save that played last is not there any more: the next round rates their newest."""
        return [run for run, e in self._last(saves).items() if not e.is_there(saves)]

    def _last(self, saves: Saves) -> dict[str, Entry]:
        """Each bot's newest save on the ladder. One past the bot's own newest save is of training it went
        back from, or of another bot that had its name."""
        last: dict[str, Entry] = {}
        for e in self.entries:
            if e.kind != "save" or not (own := saves.get(e.run)) or e.steps > max(own):
                continue
            best = last.get(e.run)
            if best is None or (e.steps, e.is_there(saves)) > (best.steps, best.is_there(saves)):
                last[e.run] = e
        return last

    def put(self, entry: Entry) -> str:
        """`entry` on the ladder, unless that save or scripted player is on it already; its name there."""
        name = self.name_of(entry)
        if name not in self.names():
            self.add(replace(entry, name=name))
        elif entry.saved:
            self.entries = [
                replace(e, saved=entry.saved) if e.name == name and not e.saved else e for e in self.entries
            ]
        return name

    def name_of(self, entry: Entry) -> str:
        """The name `entry` has on the ladder, or would get."""
        there = (e.name for e in self.entries if e.same_player(entry))
        return next(there, None) or self._free(entry)

    def _free(self, entry: Entry) -> str:
        """`entry`'s name, or when another save has it the exact steps, then those with a number."""
        taken = set(self.names())
        exact = f"{entry.run}@{entry.steps}" if entry.kind == "save" else entry.name
        numbered = (f"{exact} ({n})" for n in itertools.count(2))
        return next(name for name in itertools.chain((entry.name, exact), numbered) if name not in taken)

    def rename_run(self, old: str, new: str) -> bool:
        """The saves of the bot `old` are the bot `new`'s now, their matches with them. (A run inside its
        folder, as `old/...`, is one that was set aside.)"""
        renamed: dict[str, str] = {}
        for i, e in enumerate(self.entries):
            if e.run != old and not e.run.startswith(f"{old}/"):
                continue
            name = new + e.name[len(old) :] if e.name.startswith(f"{old}@") else e.name
            moved = replace(e, run=new + e.run[len(old) :], name=name)
            if name != e.name:
                moved = replace(moved, name=self._free(moved))
            renamed[e.name] = moved.name
            self.entries[i] = moved
        if not renamed:
            return False
        self.matches = [replace(m, a=renamed.get(m.a, m.a), b=renamed.get(m.b, m.b)) for m in self.matches]
        self.apart = {frozenset(renamed.get(n, n) for n in who): why for who, why in self.apart.items()}
        return True

    def anchor(self) -> str | None:
        scripted = [e.name for e in self.entries if e.kind == "scripted" and e.script == ANCHOR_SCRIPT]
        return scripted[0] if scripted else (self.entries[0].name if self.entries else None)

    def totals(self) -> dict[tuple[str, str], tuple[int, int, int]]:
        """Per unordered pair (names sorted): the first's goals, the second's, points without a goal."""
        out: dict[tuple[str, str], tuple[int, int, int]] = {}
        for m in self.matches:
            key, (won, lost) = (m.a, m.b), (m.won, m.lost)
            if m.b < m.a:
                key, (won, lost) = (m.b, m.a), (m.lost, m.won)
            w, lo, d = out.get(key, (0, 0, 0))
            out[key] = (w + won, lo + lost, d + m.draws)
        return out


# --- the files ----------------------------------------------------------------------------------------


def _patiently(action: Callable[[], T], tries: int = 20) -> T:
    """`action`, tried again while Windows refuses it: a file being read cannot be replaced for that moment,
    nor read while it is replaced."""
    for _ in range(tries - 1):
        try:
            return action()
        except PermissionError:
            time.sleep(0.05)
    return action()


def read(path: Path) -> Ladder:
    try:
        data = json.loads(_patiently(lambda: path.read_text(encoding="utf-8")))
        # A file of another shape (edited by hand, or from a newer version) is refused in plain words.
        return Ladder(
            [Entry(**e) for e in data.get("entries", [])],
            [Match(**m) for m in data.get("matches", [])],
            {frozenset(a["who"]): str(a["why"]) for a in data.get("apart", [])},
        )
    except FileNotFoundError:
        return Ladder()
    except PermissionError:
        raise InUse(path) from None
    except (OSError, ValueError, TypeError, AttributeError, KeyError) as err:
        raise LadderError(f"{path} cannot be read ({err}); move it aside to start a new ladder.") from None


def write(path: Path, ladder: Ladder) -> None:
    data = {
        "entries": [asdict(e) for e in ladder.entries],
        "matches": [asdict(m) for m in ladder.matches],
        "apart": [{"who": sorted(who), "why": why} for who, why in ladder.apart.items()],
    }
    try:
        _swap(path, json.dumps(data, indent=1))
    except PermissionError:
        raise InUse(path) from None


def _swap(path: Path, text: str) -> None:
    partial = path.with_name(path.name + ".partial")
    partial.write_text(text, encoding="utf-8")
    _patiently(lambda: partial.replace(path))


def saves_of(runs: Path, names: Iterable[str]) -> Saves:
    """The saves each of the bots `names` in `runs` has now."""
    out: Saves = {}
    for name in names:
        made = out[name] = {}
        for save in RunFolder(runs / name).save_folders():
            with contextlib.suppress(OSError):  # no finished save, or deleted meanwhile
                found = (save / "state.pt").stat()
                if stat.S_ISREG(found.st_mode):
                    made[int(save.name)] = int(found.st_mtime)
    return out


def playing(runs: Path) -> dict[str, Any] | None:
    """Who plays the ladder in `runs` now ("pid", "size", "done", "of", "now", "since": when the first match
    began), or None. A file left by a process that was ended counts as none."""
    from nitro.dashboard.bots import pid_alive, pid_born

    try:
        text = _patiently(lambda: (runs / PLAYING).read_text(encoding="utf-8"))
        info: dict[str, Any] = json.loads(text)
        pid = int(info["pid"])
    except (OSError, ValueError, KeyError, TypeError):
        return None
    # The number of an ended process can be another program's by now (Stop ends the one named here).
    return info if pid_alive(pid) and info.get("born") == pid_born(pid) else None


@contextlib.contextmanager
def claimed(runs: Path, size: int = 0) -> Iterator[Callable[[int, int, str, str], None]]:
    """The ladder in `runs` is this process's to write until the block ends: a second one is refused. Gives
    the function that notes how far it is (`play_everyone`'s `before`)."""
    from nitro.dashboard.bots import pid_born

    if not runs.is_dir():
        raise LadderError(f"There is no folder {runs}.")
    marker = runs / PLAYING
    info: dict[str, Any] = {"pid": os.getpid(), "born": pid_born(os.getpid()), "size": size}
    info |= {"done": 0, "of": 0, "now": ["", ""], "since": 0.0}
    if not _claim(marker, json.dumps(info)):
        raise LadderError("The ladder is playing matches already: wait until it is done, or stop it.")

    def note(done: int, of: int, a: str, b: str) -> None:
        info.update(done=done, of=of, now=[a, b], since=info["since"] or time.time())
        with contextlib.suppress(PermissionError):  # only what the page shows: the next match writes it again
            _swap(marker, json.dumps(info))

    try:
        yield note
    finally:
        with contextlib.suppress(OSError):
            _patiently(lambda: marker.unlink(missing_ok=True))


def _claim(marker: Path, text: str) -> bool:
    """Makes `marker` (created exclusively, so of two starting at once only one goes on) unless a process that
    still runs has. One left by an ended process is moved away first."""
    for _ in range(3):
        try:
            handle = os.open(marker, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
        except FileExistsError:
            try:
                left = marker.read_text(encoding="utf-8")
                young = time.time() - marker.stat().st_mtime < 10
            except OSError:
                continue  # gone meanwhile
            if playing(marker.parent) is not None or (not left and young):  # or being written this moment
                return False
            taken = marker.with_name(f"{PLAYING}.{os.getpid()}")
            try:
                _patiently(partial(os.replace, marker, taken))
                if taken.read_text(encoding="utf-8") != left:  # another one took it over just now
                    os.replace(taken, marker)
                    return False
                taken.unlink(missing_ok=True)
            except FileNotFoundError:
                pass
            continue
        with os.fdopen(handle, "w", encoding="utf-8") as out:
            out.write(text)
        return True
    return False


def move_run(path: Path, run: str, to_run: str, after: int = -1) -> None:
    """The entries of `run`'s saves past `after` agent steps are of the run folder `to_run` now, where those
    saves went; their matches stay. Nothing is written when there are none."""
    ladder = read(path)
    moved = [replace(e, run=to_run) if e.run == run and e.steps > after else e for e in ladder.entries]
    if moved != ladder.entries:
        ladder.entries = moved
        write(path, ladder)


def follow(path: Path, ladder: Ladder) -> None:
    """Takes over from the file where the entries' saves went since `ladder` was read (`move_run`, a renamed
    bot): a round writes the whole ladder after each match, and would undo that."""
    with contextlib.suppress(LadderError):
        runs = {e.name: e.run for e in read(path).entries}
        ladder.entries = [replace(e, run=runs.get(e.name, e.run)) for e in ladder.entries]


# --- ratings ----------------------------------------------------------------------------------------


@dataclass(frozen=True)
class Standing:
    name: str
    rating: float | None  # None: not linked to the anchor by goals yet
    low: float | None  # its 95% range measured from the anchor
    high: float | None
    games: int  # decided points (goals) it took part in
    variance: float  # of its rating (0 for the anchor)


def _placed(totals: dict[tuple[str, str], tuple[int, int, int]], anchor: str) -> list[str]:
    """The entries linked to the anchor through pairs that scored at least one goal, the anchor first."""
    links: dict[str, set[str]] = {}
    for (a, b), (won, lost, _) in totals.items():
        if won + lost:
            links.setdefault(a, set()).add(b)
            links.setdefault(b, set()).add(a)
    seen, todo = {anchor: None}, [anchor]
    while todo:
        for other in sorted(links.get(todo.pop(), ())):
            if other not in seen:
                seen[other] = None
                todo.append(other)
    return list(seen)


def _solve(matrix: list[list[float]], right: list[list[float]]) -> list[list[float]]:
    """X in matrix X = right, by Gauss-Jordan elimination with partial pivoting (the matrices are small and
    positive definite)."""
    n = len(matrix)
    m = [[*row, *right[i]] for i, row in enumerate(matrix)]
    for col in range(n):
        pivot = max(range(col, n), key=lambda r: abs(m[r][col]))
        m[col], m[pivot] = m[pivot], m[col]
        p = m[col][col]
        m[col] = [x / p for x in m[col]]
        for r in range(n):
            if r != col and m[r][col]:
                f = m[r][col]
                m[r] = [x - f * y for x, y in zip(m[r], m[col], strict=True)]
    return [row[n:] for row in m]


def fit(ladder: Ladder) -> list[Standing]:
    """Every entry's rating and 95% range from the anchor, best first (entries without a rating last)."""
    return fit_with_covariance(ladder)[0]


def fit_with_covariance(ladder: Ladder) -> Fit:
    """`fit`, and the covariance of every two rated entries' ratings (0 with the anchor's)."""
    anchor = ladder.anchor()
    if anchor is None:
        return [], {}
    totals = ladder.totals()
    placed = _placed(totals, anchor)
    free = placed[1:]
    index = {name: i for i, name in enumerate(free)}
    met: dict[str, int] = {}
    decided: dict[str, int] = {}
    for (a, b), (won, lost, _) in totals.items():
        for name in (a, b):
            met[name] = met.get(name, 0) + (won + lost > 0)
            decided[name] = decided.get(name, 0) + won + lost
    ratings = dict.fromkeys(placed, 0.0)
    pairs = []
    for (a, b), (won, lost, _) in totals.items():
        if won + lost and a in ratings and b in ratings:
            half = _PSEUDO / max(met[a], met[b])
            pairs.append((a, b, won + half, won + lost + 2 * half))

    def information() -> tuple[list[list[float]], list[float]]:
        n = len(free)
        info = [[0.0] * n for _ in range(n)]
        grad = [0.0] * n
        for a, b, won, total in pairs:
            e = expected(ratings[a], ratings[b])
            g, h = (won - total * e) / SCALE, total * e * (1 - e) / SCALE**2
            for name, sign in ((a, 1.0), (b, -1.0)):
                if name in index:
                    grad[index[name]] += sign * g
                    info[index[name]][index[name]] += h
            if a in index and b in index:
                info[index[a]][index[b]] -= h
                info[index[b]][index[a]] -= h
        return info, grad

    for _ in range(100):
        if not free:
            break
        info, grad = information()
        step = [row[0] for row in _solve(info, [[g] for g in grad])]
        biggest = max(abs(s) for s in step)
        scale = min(1.0, 400.0 / biggest) if biggest else 1.0
        for name, s in zip(free, step, strict=True):
            ratings[name] += scale * s
        if biggest < 1e-6:
            break
    covariance = {(a, b): 0.0 for a in placed for b in placed}
    if free:
        n = len(free)
        inverse = _solve(information()[0], [[float(i == j) for j in range(n)] for i in range(n)])
        for a in free:
            for b in free:
                covariance[a, b] = inverse[index[a]][index[b]]
    standings = []
    for e in ladder.entries:
        if e.name in ratings:
            r, variance = ratings[e.name], covariance[e.name, e.name]
            margin = _Z95 * math.sqrt(variance)
            standings.append(
                Standing(e.name, round(r, 1) + 0.0, round(r - margin, 1) + 0.0, round(r + margin, 1) + 0.0,
                         decided.get(e.name, 0), variance)
            )  # fmt: skip
        else:
            standings.append(Standing(e.name, None, None, None, decided.get(e.name, 0), _UNPLACED_VARIANCE))
    standings.sort(key=lambda s: (s.rating is None, -(s.rating or 0.0), s.name))
    return standings, covariance


def against_field(
    standings: Sequence[Standing], covariance: dict[tuple[str, str], float], field: Sequence[str]
) -> dict[str, float]:
    """The 95% margin of each of `field` (your bots) against their mean rating instead of against the anchor:
    when every bot beats the chaser 100-0, how far they all are above it is rough, their order and the gaps
    between them are not."""
    rated = {s.name for s in standings if s.rating is not None}
    field = [n for n in field if n in rated]
    k = len(field)
    if not k:
        return {}
    own = sum(covariance[a, b] for a in field for b in field) / k**2
    return {
        n: _Z95 * math.sqrt(max(0.0, covariance[n, n] - 2 * sum(covariance[n, f] for f in field) / k + own))
        for n in field
    }


@dataclass(frozen=True)
class Place:
    """How well an entry's rating compares with your other bots': `margin` points either way (95%), or where
    that cannot be told `ahead` of the ones below (`behind` the ones above) by at least so many points, the
    nearest of them `of`. `low` and `high`: the range that gives, one end of it open in the last two cases."""

    margin: float | None = None
    ahead: float | None = None
    behind: float | None = None
    of: str = ""
    low: float | None = None
    high: float | None = None


@dataclass(frozen=True)
class Rated:
    """The fit of one game size, and what it can say of each entry."""

    standings: list[Standing]
    covariance: dict[tuple[str, str], float]
    places: dict[str, Place]
    # Neighbours at least so many points apart, how far unknown; None: not even a least width is known.
    gaps: list[tuple[str, str, float | None]]


Fit = tuple[list[Standing], dict[tuple[str, str], float]]  # what `fit_with_covariance` gives


def rate(ladder: Ladder, listed: Iterable[str] | None = None, fitted: Fit | None = None) -> Rated:
    """The ratings, and for each entry its `Place`.

    Where the lower side scored fewer than _ENOUGH_GOALS goals in all matches across a gap in the table, how
    wide the gap is cannot be told, and a margin that spans it would be wrong too often (a new bot beside a
    strong one is the usual case). The table is cut there: bots are compared with those on their own side,
    and the gap has a least width instead.

    `listed`: the entries the table shows, when not all: the others count in the ratings and in where the
    table is cut, but places and gaps are only told between those shown. `fitted`: the fit, when the caller
    has it already."""
    standings, covariance = fitted or fit_with_covariance(ladder)
    totals = ladder.totals()
    order = [s.name for s in standings if s.rating is not None]
    ratings = {s.name: s.rating for s in standings if s.rating is not None}
    bots = {e.name for e in ladder.entries if e.kind != "scripted"}
    shown = set(order if listed is None else listed)
    # Each side of the table: all of it, and its rows that are shown.
    groups = [(g, rows) for g in _groups(totals, order) if (rows := [n for n in g if n in shown])]
    places: dict[str, Place] = {}

    def within(name: str, margin: float) -> Place:
        return Place(margin=margin, low=ratings[name] - margin, high=ratings[name] + margin)

    for i, group in enumerate(groups):
        ours = [n for n in group[1] if n in bots]
        if len(ours) > 1:
            places |= {n: within(n, m) for n, m in against_field(standings, covariance, ours).items()}
            continue
        # Nobody of its own to compare it with: how far the others are at least.
        above = next(
            ((g, d) for g in reversed(groups[:i]) if (d := _least_gap(totals, ratings, g, group))), None
        )
        below = next(((g, d) for g in groups[i + 1 :] if (d := _least_gap(totals, ratings, group, g))), None)
        for name in ours or group[1]:
            if above:
                near = above[0][1][-1]
                places[name] = Place(behind=above[1], of=near, high=ratings[near] - above[1])
            elif below:
                near = below[0][1][0]
                places[name] = Place(ahead=below[1], of=near, low=ratings[near] + below[1])
            elif variance := covariance[name, name]:  # the one bot there is: from the anchor
                places[name] = within(name, _Z95 * math.sqrt(variance))
    gaps = []
    margins = [any(n in places and places[n].margin for n in rows) for _, rows in groups]
    for i, (up, down) in enumerate(itertools.pairwise(groups), 1):
        width = _least_gap(totals, ratings, up, down)
        if width or (any(margins[:i]) and any(margins[i:])):  # margins of two sides are not to be compared
            gaps.append((up[1][-1], down[1][0], width))
    return Rated(standings, covariance, places, gaps)


def _groups(totals: dict[tuple[str, str], tuple[int, int, int]], order: Sequence[str]) -> list[list[str]]:
    """`order` (best first) cut wherever the lower side scored fewer than _ENOUGH_GOALS goals across."""
    at = {name: i for i, name in enumerate(order)}
    change = [0] * (len(order) + 1)  # of the goals across each cut, from one cut to the next
    for (a, b), (won, lost, _) in totals.items():
        if won + lost and a in at and b in at:
            upper, lower, goals = (at[a], at[b], lost) if at[a] < at[b] else (at[b], at[a], won)
            change[upper + 1] += goals
            change[lower + 1] -= goals
    groups: list[list[str]] = []
    across = 0
    for i, name in enumerate(order):
        across += change[i]
        if i == 0 or across < _ENOUGH_GOALS:
            groups.append([])
        groups[-1].append(name)
    return groups


def _least_gap(
    totals: dict[tuple[str, str], tuple[int, int, int]],
    ratings: dict[str, float],
    upper: tuple[Sequence[str], Sequence[str]],
    lower: tuple[Sequence[str], Sequence[str]],
) -> float | None:
    """How many points the last shown of `upper` (all of that side, those shown) is above the first shown of
    `lower` at least (95% sure): with a smaller gap, the few goals `lower` scored against `upper` would come
    less than once in 20 times. None: not above it for sure."""
    scored, games = 0, []
    for u in upper[0]:
        for d in lower[0]:
            won, lost, _ = totals.get((u, d)) or totals.get((d, u)) or (0, 0, 0)
            if won + lost:
                scored += lost if (u, d) in totals else won
                games.append((ratings[u] - ratings[d], won + lost))
    likely = _poisson_most(scored)
    if sum(n for _, n in games) <= likely:
        return None
    low, high = -4000.0, 4000.0  # by how much the gap may be smaller than in the fit
    for _ in range(50):
        middle = (low + high) / 2
        if sum(n * expected(middle, gap) for gap, n in games) < likely:
            low = middle
        else:
            high = middle
    least = ratings[upper[1][-1]] - ratings[lower[1][0]] - high
    return least if least > 0 else None


def _poisson_most(seen: int) -> float:
    """The mean at which `seen` events or fewer come once in 20 times."""
    low, high = float(seen), seen + 4 * math.sqrt(seen + 1) + 4
    for _ in range(50):
        mean = (low + high) / 2
        term = total = math.exp(-mean)
        for k in range(1, seen + 1):
            term *= mean / k
            total += term
        low, high = (mean, high) if total > 0.05 else (low, mean)
    return high


def ahead_chance(a: Standing, b: Standing, covariance: dict[tuple[str, str], float]) -> float | None:
    """How sure the ladder is that `a` is stronger than `b` (normal approximation of the fit)."""
    if a.rating is None or b.rating is None:
        return None
    spread = math.sqrt(max(0.0, a.variance + b.variance - 2 * covariance.get((a.name, b.name), 0.0)))
    if spread == 0:
        return 0.5 if a.rating == b.rating else float(a.rating > b.rating)
    return 0.5 * (1 + math.erf((a.rating - b.rating) / (spread * math.sqrt(2))))


# --- which match next ---------------------------------------------------------------------------------


def playable(a: Entry, b: Entry) -> str | None:
    """Why `a` and `b` cannot meet in the simulator (None when they can). Whether two saves see the same game
    is found out by `find_apart`, or when they play (`CannotMeet`)."""
    if a.name == b.name:
        return "the same entry"
    if a.team_size and b.team_size and a.team_size != b.team_size:
        return f"{a.team_size}v{a.team_size} against {b.team_size}v{b.team_size}"
    if "save" not in {a.kind, b.kind}:
        return "two scripted players"
    return None


def next_pair(ladder: Ladder) -> tuple[str, str] | None:
    """The pair whose match teaches the most: first a link for an entry without a rating (with the rated one
    that played most), else the one `_worth` most, of all game sizes."""
    best: tuple[float, tuple[str, str]] | None = None
    for size in ladder.sizes():
        standings = fit(ladder.sized(size))
        rated = sorted((s for s in standings if s.rating is not None), key=lambda s: -s.games)
        for s in standings:
            if s.rating is None:
                for other in rated:
                    if ladder.can_meet(s.name, other.name):
                        return (s.name, other.name)
        for a, b in itertools.combinations([s for s in standings if s.rating is not None], 2):
            if ladder.can_meet(a.name, b.name) and (best is None or _worth(a, b) > best[0]):
                best = _worth(a, b), (a.name, b.name)
    return best[1] if best else None


def _worth(a: Standing, b: Standing) -> float:
    """How much a match of the two would narrow the ratings: p(1-p) weighed by both ratings' variances (an
    even match between two wide ranges teaches the most)."""
    p = 0.5 if a.rating is None or b.rating is None else expected(a.rating, b.rating)
    return p * (1 - p) * (a.variance + b.variance)


def match_seed(seed: int, a: str, b: str, number: int) -> int:
    return (seed * 1_000_003 + zlib.crc32(f"{a}\0{b}".encode()) * 31 + number * 7919) % (2**63)


Play = Callable[[Entry, Entry, int, int], tuple[int, int, int]]
Meet = Callable[[Entry, Entry], None]  # raises CannotMeet when the two cannot play


def play_round(
    ladder: Ladder,
    play: Play,
    matches: int,
    games: int,
    seed: int,
    told: Callable[[str], None] = lambda _: None,
) -> int:
    """Plays up to `matches` matches of `games` points, refitting after each; returns how many it played. A
    pair that turns out unable to play is told, left out of this round and not counted."""
    played = 0
    while played < matches and (pair := next_pair(ladder)) is not None:
        played += _play_pair(ladder, play, pair, games, seed, told)
    return played


def _play_pair(
    ladder: Ladder, play: Play, pair: tuple[str, str], games: int, seed: int, told: Callable[[str], None]
) -> bool:
    """Plays one match of `pair` and keeps it; False when they cannot meet (told, and not picked again)."""
    a, b = (ladder.entry(n) for n in pair)
    number = sum(1 for m in ladder.matches if {m.a, m.b} == {a.name, b.name})
    if number % 2 and a.kind == b.kind == "save":  # each save Blue half of the time
        a, b = b, a
    s = match_seed(seed, a.name, b.name, number)
    try:
        won, lost, draws = play(a, b, games, s)
    except CannotMeet as err:
        ladder.apart[err.who or frozenset(pair)] = err.brief
        if ladder.can_meet(a.name, b.name):  # refused over another entry: still not picked again
            ladder.apart[frozenset(pair)] = err.brief
        told(f"{SKIPPED}{err}")
        return False
    ladder.matches.append(Match(a.name, b.name, won, lost, draws, s, time.strftime("%Y-%m-%d %H:%M")))
    told(f"{a.name} {won} - {lost} {b.name} ({draws} points without a goal)")
    return True


def pairs_left(ladder: Ladder, names: Sequence[str]) -> list[tuple[str, str]]:
    """The pairs of `names` that can meet and have met least often: one more match each finishes the round, so
    a round stopped half-way is carried on and a new bot catches up before anyone plays again."""
    met: dict[frozenset[str], int] = {}
    for m in ladder.matches:
        pair = frozenset((m.a, m.b))
        met[pair] = met.get(pair, 0) + 1
    can = [(a, b) for a, b in itertools.combinations(names, 2) if ladder.can_meet(a, b)]
    least = min((met.get(frozenset(p), 0) for p in can), default=0)
    return [p for p in can if met.get(frozenset(p), 0) == least]


def find_apart(
    ladder: Ladder, meet: Meet, names: Sequence[str], told: Callable[[str], None] = lambda _: None
) -> None:
    """Asks for every pair of `names` whether it can play, playing nothing: what an earlier round found is
    forgotten, since a save or a setting can be back. Left out, a pair that can never meet would stay the one
    that met least, and every later round would play nothing else."""
    ladder.apart = {who: why for who, why in ladder.apart.items() if not who <= set(names)}
    for a, b in itertools.combinations(names, 2):
        if not ladder.can_meet(a, b):
            continue
        try:
            meet(ladder.entry(a), ladder.entry(b))
        except CannotMeet as err:
            ladder.apart[err.who or frozenset((a, b))] = err.brief
            told(f"{SKIPPED}{err}")


def play_everyone(
    ladder: Ladder,
    play: Play,
    size: int,
    names: Sequence[str],
    games: int,
    seed: int,
    told: Callable[[str], None] = lambda _: None,
    before: Callable[[int, int, str, str], None] = lambda *_: None,
) -> int:
    """One match of `size` a side for each of `pairs_left(names)`: the anchor's first (they put everyone on
    the scale), then the pair whose match teaches the most, refitted after each. `before` is told the matches
    played, how many there are and the two names before each match."""
    left = pairs_left(ladder, names)
    played, refused = 0, False
    while True:
        left = [p for p in left if ladder.can_meet(*p)]
        if not left:
            if played or not refused:
                return played
            # Those who met least turned out unable to play: then the others.
            left, refused = pairs_left(ladder, names), False
            continue
        anchor = ladder.anchor()
        pair = next((p for p in left if anchor in p), None)
        if pair is None:
            by = {s.name: s for s in fit(ladder.sized(size))}
            pair = max(left, key=lambda p: _worth(by[p[0]], by[p[1]]))
        left.remove(pair)
        before(played, played + 1 + len(left), *pair)
        if _play_pair(ladder, play, pair, games, seed, told):
            played += 1
        else:
            refused = True


# --- the table ----------------------------------------------------------------------------------------


def view(
    ladder: Ladder, saves: Saves | None = None, every_save: bool = True, fitted: Fit | None = None
) -> dict[str, Any]:
    """One game size's table for the page (`ladder`: `Ladder.sized`): every entry best first with its matches,
    goals and `Place`, and which neighbours are too close to call. Without `every_save`, only each bot's
    newest save that is still there (`Ladder.newest`; the older ones still count in the ratings). `fitted`:
    the fit, when the caller has it already."""
    listed = {e.name for e in (ladder.entries if every_save else ladder.newest(saves or {}))}
    rated = rate(ladder, listed, fitted)
    entries = {e.name: e for e in ladder.entries}
    tally = {name: [0, 0, 0, 0] for name in entries}  # matches, matches won, goals, goals let in
    for m in ladder.matches:
        for name, goals, let_in in ((m.a, m.won, m.lost), (m.b, m.lost, m.won)):
            row = tally[name]
            row[:] = row[0] + 1, row[1] + (goals > let_in), row[2] + goals, row[3] + let_in
    standings = [s for s in rated.standings if s.name in listed]
    rows = []
    ranks = _ranks(
        rated, [s for s in standings if s.rating is not None and entries[s.name].kind != "scripted"]
    )
    for s in standings:
        e = entries[s.name]
        matches, won, goals, let_in = tally[s.name]
        rows.append(
            {
                "name": s.name, "what": e.describe(), "kind": e.kind, "run": e.run.partition("/")[0],
                "steps": e.steps, "script": e.script, "rating": s.rating,
                **asdict(rated.places.get(s.name, Place())),
                "rank": ranks.get(s.name),
                "matches": matches, "won": won, "scored": goals, "let_in": let_in,
                "gone": e.kind == "save" and saves is not None and not e.is_there(saves),
                "aside": "/" in e.run,
            }
        )  # fmt: skip
    return {
        "anchor": ladder.anchor(),
        "rows": rows,
        "close": [[a, b, round(chance, 3)] for a, b, chance in _too_close(rated, standings)],
        "gaps": [list(g) for g in rated.gaps],
        "matches": len(ladder.matches),
        "last": max((m.when for m in ladder.matches), default=""),
    }


def _ranks(rated: Rated, bots: Sequence[Standing]) -> dict[str, tuple[int, bool]]:
    """Each bot's rank, and whether it shares it: one not surely behind the first of a rank is on it too."""
    order = [s.name for s in rated.standings]
    # Behind a gap of a known least width everybody is surely weaker.
    cuts = [order.index(down) for _, down, width in rated.gaps if width]
    groups: list[list[Standing]] = []
    for one in bots:
        if groups:
            first = groups[-1][0]
            a, b = order.index(first.name), order.index(one.name)
            chance = ahead_chance(first, one, rated.covariance)
            if not any(a < cut <= b for cut in cuts) and (chance is None or chance < 0.95):
                groups[-1].append(one)
                continue
        groups.append([one])
    ranks: dict[str, tuple[int, bool]] = {}
    before = 0
    for group in groups:
        ranks |= {one.name: (before + 1, len(group) > 1) for one in group}
        before += len(group)
    return ranks


def _too_close(rated: Rated, standings: Sequence[Standing]) -> list[tuple[str, str, float]]:
    """The neighbours not clearly apart yet, and how sure their order is."""
    apart = {(a, b) for a, b, _ in rated.gaps}
    return [
        (upper.name, lower.name, chance)
        for upper, lower in itertools.pairwise(s for s in standings if s.rating is not None)
        if (upper.name, lower.name) not in apart
        and (chance := ahead_chance(upper, lower, rated.covariance)) is not None
        and chance < 0.95
    ]


def cannot_play(ladder: Ladder, names: Iterable[str]) -> list[dict[str, Any]]:
    """Who of `names` cannot play whom, gathered by reason: {"who", "whom", "why"}; `whom` is empty for one
    that can play nobody."""
    names = list(names)
    out = [
        {"who": [n], "whom": [], "why": ladder.apart[frozenset((n,))]}
        for n in names
        if frozenset((n,)) in ladder.apart
    ]
    reasons: dict[str, dict[str, set[str]]] = {}
    for who, why in ladder.apart.items():
        if len(who) == 2 and who <= set(names):
            a, b = who
            reasons.setdefault(why, {}).setdefault(a, set()).add(b)
            reasons[why].setdefault(b, set()).add(a)
    for why, others in reasons.items():
        alike: dict[frozenset[str], list[str]] = {}  # those who cannot play the same ones, said together
        for name in names:
            if name in others:
                alike.setdefault(frozenset(others[name]), []).append(name)
        said: set[frozenset[str]] = set()
        for whom, who_ in sorted(alike.items(), key=lambda kv: (len(kv[1]), names.index(kv[1][0]))):
            rest = [n for n in names if n in whom and any(frozenset((n, w)) not in said for w in who_)]
            said |= {frozenset((n, w)) for n in rest for w in who_}
            if rest:
                out.append({"who": who_, "whom": rest, "why": why})
    return out


def lines(ladder: Ladder) -> list[str]:
    """The tables, one for each game size, as the command prints them."""
    if not ladder.entries:
        return [f"The ladder is empty: `{COMMAND} ladder play --everyone` puts your bots on it."]
    out = []
    for size in ladder.sizes():
        part = ladder.sized(size)
        rated = rate(part)
        entries = {e.name: e for e in part.entries}
        out.append(f"{size}v{size}: {part.anchor()} = 0. 400 points more = ten times the goals.")
        for rank, s in enumerate(rated.standings, 1):
            what = entries[s.name].describe()
            if s.rating is None:
                out.append(f"  -  {s.name}: no rating yet ({what}; {s.games} goals played)")
                continue
            place = rated.places.get(s.name, Place())
            beside = (
                f" ±{place.margin:.0f}" if place.margin
                else f", at least {place.ahead:.0f} ahead of {place.of}" if place.ahead
                else f", at least {place.behind:.0f} behind {place.of}" if place.behind
                else ""
            )  # fmt: skip
            out.append(f"{rank:3d}  {s.name}: {s.rating:+.0f}{beside}, {s.games} goals, {what}")
        for a, b, gap in rated.gaps:
            if gap:
                out.append(f"  {a} is at least {gap:.0f} points above {b}: too few goals to say how far.")
            else:
                out.append(f"  {a} and {b}: too few goals to say how far apart they are or which is better.")
        for a, b, chance in _too_close(rated, rated.standings):
            out.append(f"  {a} vs {b}: not clearly apart yet ({chance:.0%} sure); play more.")
    out.append("± is for comparing your bots with each other, and covers luck only.")
    return out


# --- entries and matches in the simulator (PyTorch and the core loaded only here) ---------------------


def _load(runs: Path, run: str, steps: int | None) -> Any:
    """`eval.load_side`, whatever is wrong with the bot told as one plain LadderError."""
    from nitro.config.loader import NOT_UTF8, ConfigError
    from nitro.eval import EvalError, load_side
    from nitro.runs import UNREADABLE, UnreadableSave, unreadable_reason

    folder = RunFolder(runs / run)
    try:
        side = load_side(folder, steps)
        newest = folder.complete_checkpoints()[-1:]
        if steps is None and newest and int(newest[0].name) != side.agent_steps:
            # It went on to an older save: the ladder rates a save under its own name only.
            raise LadderError("its save cannot be read (it is damaged or cut short)")
        return side
    except EvalError as err:
        raise LadderError(str(err)) from None
    except ConfigError as err:
        if err.issues[0].message == NOT_UTF8:
            raise LadderError("its settings file cannot be read (it is not plain text)") from None
        raise LadderError(f"its settings have a mistake ({err.issues[0].describe()})") from None
    except UnreadableSave as err:
        raise LadderError(str(err)) from None
    except (*UNREADABLE, LookupError, TypeError, AttributeError) as err:  # all seen with damaged saves
        what, why = "save", unreadable_reason(err)
        try:
            folder.load_settings()
        except (*UNREADABLE, LookupError) as other:
            what, why = "settings file", unreadable_reason(other)
        except ConfigError:
            pass
        raise LadderError(f"its {what} cannot be read ({why})") from None


def newest_entry(runs: Path, run: str, steps: int | None = None, team_size: int = 0) -> Entry | None:
    """The entry of a bot's save (`steps`, else its newest) from its folder alone, unread; None: no such
    save."""
    made = saves_of(runs, [run])[run]
    at = steps if steps is not None else max(made, default=-1)
    if at not in made:
        return None
    when = time.strftime("%Y-%m-%d %H:%M")
    name = f"{run}@{steps_words(at)}"
    return Entry(name, "save", run=run, steps=at, team_size=team_size, added=when, saved=made[at])


def save_entry(runs: Path, run: str, steps: int | None, name: str | None = None) -> Entry:
    """A bot's save (`steps`, else its newest) as an entry, named '<bot>@<steps>' unless `name` is given;
    LadderError says why it cannot join."""
    from nitro.selector import not_yet

    side = _load(runs, run, steps)
    if why := not_yet(side.config, "put on the ladder"):
        raise LadderError(f"'{run}' cannot join the ladder: {why}.")
    if not side.config.env.opponents:
        raise LadderError(
            f"'{run}' trains without opponents (env.opponents = false), so it cannot play matches."
        )
    entry = newest_entry(runs, run, steps, side.config.env.team_size)
    if entry is None:
        raise LadderError(f"The save of '{run}' was deleted meanwhile.")
    return replace(entry, name=name or entry.name)


def steps_in(runs: Path, run: str, text: str) -> int | None:
    """The agent steps meant by `text` in '<bot>@<text>': written in full, or short as the ladder shows them.
    None (the newest save) when `text` is empty."""
    made = sorted(saves_of(runs, [run])[run])
    if not text or not made:  # a bot that is not there or has no save: told when it is loaded
        return None
    with contextlib.suppress(ValueError):
        return int(text.replace("_", "").replace(",", ""))
    fits = [steps for steps in made if steps_words(steps) == text]
    if len(fits) == 1:
        return fits[0]
    raise LadderError(
        f"'{text}' fits {'more than one' if fits else 'no'} save of {run}: write the steps in full. "
        f"{'Those saves' if fits else 'Its saves'}: {', '.join(str(steps) for steps in fits or made)}."
    )


def scripted_entry(script: str, name: str | None = None) -> Entry:
    if script not in SCRIPTS:
        raise LadderError(f"No scripted player called '{script}' (choose from {', '.join(SCRIPTS)}).")
    return Entry(name or script, "scripted", script=script, added=time.strftime("%Y-%m-%d %H:%M"))


def steps_words(steps: int) -> str:
    for size, unit in ((1_000_000_000, "B"), (1_000_000, "M"), (1_000, "k")):
        if steps >= size:
            return f"{steps / size:.3g}{unit}"
    return str(steps)


# Asked in a process of its own, since one keeps the arena files it loads first, good or not.
_ARENA_IS_GOOD = """
import sys
from nitro import _core
sys.exit(not _core.load_collision_meshes(sys.argv[1]).is_complete())
"""


def _arena_folder(runs: Path) -> Path | None:
    """The one folder of arena files all the bots in `runs` play from: the simulator refuses a second one in
    a process, and every good one holds the same arena. The bots' own come first, then NitroLearn's. None:
    none is good, and each bot is refused over its own."""
    from nitro.config.schema import PROJECT
    from nitro.dashboard.bots import bot_folders

    folders: dict[Path, None] = {}
    for bot in bot_folders(runs):
        with contextlib.suppress(Exception):  # a bot with broken settings: told when it is loaded
            folders[bot.load_settings().paths.collision_meshes] = None
    folders[PROJECT / "collision_meshes"] = None
    for folder in folders:
        asked = subprocess.run([sys.executable, "-c", _ARENA_IS_GOOD, str(folder)], capture_output=True)
        if asked.returncode == 0:
            return folder
    return None


def simulator(runs: Path) -> tuple[Play, Meet]:
    """Plays two entries in the simulator from kickoffs as the gauntlet does (`gauntlet_game`): the first's
    goals, the second's and the points without a goal. And whether two entries can play each other at all,
    which plays nothing."""
    import torch

    from nitro import _core
    from nitro.eval import DifferentGames, EvalError, Side, meet, play
    from nitro.gauntlet import gauntlet_game, play_scripted

    sides: dict[str, tuple[Side, int]] = {}  # by entry, the last used last, with the networks' bytes
    arena = _arena_folder(runs)

    def side(entry: Entry) -> Side:
        if entry.name in sides:
            sides[entry.name] = sides.pop(entry.name)
            return sides[entry.name][0]
        try:
            loaded = _load(runs, entry.run, entry.steps)
        except LadderError as err:
            raise CannotMeet(f"{entry.name}: {err}", entry.name, brief=str(err)) from None
        # Of the learner only the networks are kept: the optimizer is most of a save, and bots stay loaded.
        networks = loaded.state["learner"]["model"]
        state = {**loaded.state, "learner": {"model": networks}}
        config = gauntlet_game(loaded.config)
        if config.run.device != "cpu":  # this PC's card, or its processor when it has none
            config = replace(config, run=replace(config.run, device="auto"))
        if arena is not None:
            config = replace(config, paths=replace(config.paths, collision_meshes=arena))
        size = sum(t.numel() * t.element_size() for t in networks.values() if isinstance(t, torch.Tensor))
        sides[entry.name] = replace(loaded, state=state, config=config), size
        while len(sides) > 2 and sum(n for _, n in sides.values()) > _NETWORKS_KEPT:
            sides.pop(next(iter(sides)))
        return sides[entry.name][0]

    def refused(a: Entry, b: Entry, err: EvalError) -> CannotMeet:
        brief = str(err)
        if isinstance(err, DifferentGames):
            brief = f"they see the game differently: {', '.join(err.settings)}"
        return CannotMeet(f"{a.name} against {b.name}: {err}", a.name, b.name, brief=brief)

    def run(a: Entry, b: Entry, games: int, seed: int) -> tuple[int, int, int]:
        if a.kind != "save":
            won, lost, draws = run(b, a, games, seed)
            return lost, won, draws
        try:
            if b.kind == "scripted":
                r = play_scripted(side(a), b.script, games, seed)
            else:
                r = play(side(a), side(b), games, seed)
        except EvalError as err:
            raise refused(a, b, err) from None
        except _core.EnvError as err:  # such as no folder of arena files that loads
            why = f"its games cannot start ({err})"
            raise CannotMeet(f"{a.name}: {why}", a.name, brief=why) from None
        except torch.OutOfMemoryError:
            raise LadderError(
                "The graphics card is out of memory: close what else uses it, then play on (every match so "
                "far is kept)."
            ) from None
        return r.blue_goals, r.orange_goals, r.no_goal

    def can(a: Entry, b: Entry) -> None:
        saves = [side(e) for e in (a, b) if e.kind == "save"]
        if len(saves) == 2:
            try:
                meet(saves[0], saves[1])
            except EvalError as err:
                raise refused(a, b, err) from None

    return run, can
