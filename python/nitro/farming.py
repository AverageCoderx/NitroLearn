"""The farming alarm: games grow longer while the goal's
share of the pay falls, both sides playing for other pay instead of scoring.

Training is summed in blocks of `BLOCK` agent steps; the newest blocks are held against every earlier pair
of the last `LOOKBACK` steps, so a slide over a billion steps shows as well as a fall within minutes,
whatever the size of an iteration. The blocks are kept in `farming.json` in the run folder, so a restart does
not forget them (one with other rewards, starts or game rules begins anew: its shares are not like for like),
and the bot's page reads the same alarm from them. No PyTorch here."""

from __future__ import annotations

import hashlib
import json
import logging
import os
from collections.abc import Sequence
from pathlib import Path
from typing import Any

log = logging.getLogger("nitro")

FILE = "farming.json"
BLOCK = 25_000_000  # agent steps: about a minute at 400k steps/s
NEWEST = 2  # blocks held against as many earlier ones
LOOKBACK = 2_000_000_000
GOAL_DROP = 0.6  # the goal's share fell below this fraction of what it was
LONGER = 1.4  # and games became at least this much longer
REPEAT = 500_000_000  # agent steps between two warnings in the console


def is_goal(label: str) -> bool:
    """A reward column of the goal reward ("goal", or "goal_2" when listed twice)."""
    return label == "goal" or (label.startswith("goal_") and label[5:].isdigit())


# [env] settings that change how fast the games run, never the games.
_SPEED = {f"env.{name}" for name in ("threads", "num_arenas", "groups")}


def game_of(flat: dict[str, Any]) -> str:
    """A code of what makes one bot's shares and game lengths comparable, from `runs.all_settings`: its
    rewards, starts, lessons, game rules and endings."""
    parts = ("env", "rewards", "state_setters", "lessons", "terminals")
    kept = {key: value for key, value in flat.items() if key.split(".")[0] in parts and key not in _SPEED}
    return hashlib.sha256(json.dumps(kept, sort_keys=True, default=str).encode()).hexdigest()[:12]


def _mean(blocks: Sequence[dict[str, Any]], key: str) -> float:
    return sum(float(block[key]) for block in blocks) / len(blocks)


def find(blocks: Sequence[dict[str, Any]]) -> dict[str, Any] | None:
    """The alarm at the newest of `blocks` ({"steps": where it ended, "seconds": the games' mean length,
    "goal": the goal's share of the pay, "shares": every reward's}): what it is held against (the pair it
    stands out from most) and what changed; None without one."""
    if len(blocks) < 2 * NEWEST:
        return None
    new = blocks[-NEWEST:]
    goal_new, long_new = _mean(new, "goal"), _mean(new, "seconds")
    worst, old = 0.0, None
    for end in range(NEWEST, len(blocks) - NEWEST + 1):
        pair = blocks[end - NEWEST : end]
        if pair[0]["steps"] < new[-1]["steps"] - LOOKBACK:
            continue
        goal, long = _mean(pair, "goal"), _mean(pair, "seconds")
        if goal <= 0 or long <= 0 or goal_new >= GOAL_DROP * goal or long_new < LONGER * long:
            continue
        apart = goal / max(goal_new, 1e-6) * long_new / long
        if apart > worst:
            worst, old = apart, pair
    if old is None:
        return None
    names = {name for block in (*old, *new) for name in block["shares"] if not is_goal(name)}
    was, now = (
        {name: sum(b["shares"].get(name, 0.0) for b in part) / len(part) for name in names}
        for part in (old, new)
    )
    rising = sorted(names, key=lambda name: (was[name] - now[name], name))[:3]
    return {
        "from": old[-1]["steps"],
        "to": new[-1]["steps"],
        "seconds": [_mean(old, "seconds"), long_new],
        "goal": [_mean(old, "goal"), goal_new],
        "rising": [[name, was[name], now[name]] for name in rising if now[name] > was[name]],
    }


def words(found: dict[str, Any]) -> str:
    """The console's line for an alarm."""
    (long_old, long_new), (goal_old, goal_new) = found["seconds"], found["goal"]
    listed = ", ".join(f"{name} {was:.0%} -> {now:.0%}" for name, was, now in found["rising"])
    return (
        f"The bot may be farming: from {found['from']:,} to {found['to']:,} agent steps games went from "
        f"{long_old:.0f} s to {long_new:.0f} s and the goal's share of the pay from {goal_old:.0%} to "
        f"{goal_new:.0%}"
        + (f"; rising most: {listed}" if listed else "")
        + ". Consider going back to a save "
        "from before, lowering those weights or raising the goal's."
    )


def read(root: Path, agent_steps: float = float("inf"), game: str | None = None) -> list[dict[str, Any]]:
    """The blocks kept in a run folder up to `agent_steps` (a run that went back plays the later ones again);
    none when they are of another `game` (None: whatever it was)."""
    try:
        data = json.loads((root / FILE).read_text(encoding="utf-8"))
        if game is not None and data["game"] != game:
            return []
        return [
            {
                "steps": int(b["steps"]),
                "seconds": float(b["seconds"]),
                "goal": float(b["goal"]),
                "shares": {str(name): float(share) for name, share in b["shares"].items()},
            }
            for b in data["blocks"]
            if b["steps"] <= agent_steps
        ]
    except (OSError, ValueError, KeyError, TypeError, AttributeError):
        return []


class Farming:
    """The alarm of a running bot. `game`: a code of the settings that make its shares and game lengths
    comparable; `root`: its run folder (None keeps nothing)."""

    def __init__(self, root: Path | None = None, game: str = "", agent_steps: int = 0) -> None:
        self.root, self.game = root, game
        self.blocks = read(root, agent_steps, game) if root is not None else []
        self.last_warned = -REPEAT
        self.began = agent_steps  # where the block being filled began
        self._start_block()

    def _start_block(self) -> None:
        self.rows = self.timed = 0
        self.seconds = 0.0
        self.shares: dict[str, float] = {}

    def add(self, shares: dict[str, float], episode_seconds: float | None, agent_steps: int) -> str | None:
        """One iteration that ended at `agent_steps`: its rewards' shares of the pay and the mean length of
        the games that ended in it, if any did. The warning, when a block ended with the alarm on."""
        self.rows += 1
        for name, share in shares.items():
            self.shares[name] = self.shares.get(name, 0.0) + share
        if episode_seconds is not None:
            self.seconds += episode_seconds
            self.timed += 1
        if agent_steps - self.began < BLOCK:
            return None
        means = {name: total / self.rows for name, total in self.shares.items()}
        goal = sum(share for name, share in means.items() if is_goal(name))
        # Before the first goal's pay there is nothing to fall; after it, a block without one is the worst.
        if self.timed and (goal > 0 or self.blocks):
            shown = {name: round(share, 4) for name, share in means.items() if share >= 0.0005}
            length = round(self.seconds / self.timed, 2)
            self.blocks.append(
                {"steps": agent_steps, "seconds": length, "goal": round(goal, 5), "shares": shown}
            )
            self.blocks = [b for b in self.blocks if b["steps"] >= agent_steps - LOOKBACK - NEWEST * BLOCK]
            self._keep()
        self.began = agent_steps
        self._start_block()
        found = find(self.blocks)
        if found is None or agent_steps - self.last_warned < REPEAT:
            return None
        self.last_warned = agent_steps
        return words(found)

    def _keep(self) -> None:
        if self.root is None:
            return
        try:
            partial = self.root / (FILE + ".partial")
            data = {"game": self.game, "blocks": self.blocks}
            partial.write_text(json.dumps(data, separators=(",", ":")), encoding="utf-8")
            os.replace(partial, self.root / FILE)
        except OSError as err:
            log.warning("Could not keep the farming check's numbers in %s: %s", self.root / FILE, err)
