"""When a bot trained: `timeline.jsonl` in the run folder, one line each time its training starts, saves or
ends, with the time and (saves) the agent steps. The dashboard reads from it where the bot was yesterday, for
its report. Nothing in training reads it. A bot from before this file, and any stretch without lines, is read
from its saves' own dates."""

from __future__ import annotations

import bisect
import json
import logging
import time
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from nitro.runs import RunFolder

log = logging.getLogger(__name__)

FILE = "timeline.jsonl"  # in the run folder
START, SAVE, END = "start", "save", "end"
_NEWEST = 4 * 1024 * 1024  # bytes read of a long one, from its end: over half a year of saves


def note(root: Path, what: str, **more: Any) -> None:
    """Never stops or fails the trainer."""
    try:
        with (root / FILE).open("a", encoding="utf-8") as file:
            file.write(json.dumps({"at": round(time.time(), 1), "what": what, **more}) + "\n")
    except OSError as err:
        log.warning("Could not note when it trained in %s: %s", root / FILE, err)


@dataclass(frozen=True)
class Point:
    """Where the bot stood at a moment."""

    at: float
    steps: int


def read(root: Path) -> list[dict[str, Any]]:
    """The lines, oldest first; a damaged one is left out."""
    try:
        with (root / FILE).open("rb") as file:
            size = file.seek(0, 2)
            file.seek(max(0, size - _NEWEST))
            text = file.read().decode("utf-8", errors="replace")
    except OSError:
        return []
    found = []
    for line in text.splitlines():
        try:
            entry = json.loads(line)
            entry["at"] = float(entry["at"])
        except (ValueError, TypeError, KeyError):
            continue
        if entry.get("what") in (START, SAVE, END):
            found.append(entry)
    return found


def points(folder: RunFolder, now: Point | None = None) -> list[Point]:
    """Every moment whose agent steps are known, in time order: the saves noted, the saves there are by
    their dates, and `now`."""
    found = {Point(float(e["at"]), int(e["steps"])) for e in read(folder.root) if _whole(e.get("steps"))}
    noted = {point.steps for point in found}
    for save in folder.complete_checkpoints():
        if int(save.name) in noted:
            continue
        try:
            found.add(Point((save / "state.pt").stat().st_mtime, int(save.name)))
        except OSError:
            continue
    if now is not None:
        found = {point for point in found if point.at <= now.at} | {now}
    return sorted(found, key=lambda point: (point.at, point.steps))


def _whole(value: Any) -> bool:
    return isinstance(value, int) and not isinstance(value, bool) and value >= 0


def steps_at(known: list[Point], when: float) -> int | None:
    """The agent steps it stood at, at `when`, between the moments `known` (`points`); None before the first
    of them."""
    k = bisect.bisect_right([point.at for point in known], when)
    if not k:
        return None
    before = known[k - 1]
    if k == len(known):
        return before.steps
    after = known[k]
    if after.steps <= before.steps or after.at <= before.at:  # it stood still, or went back to a save
        return before.steps
    share = (when - before.at) / (after.at - before.at)
    return before.steps + int(share * (after.steps - before.steps))
