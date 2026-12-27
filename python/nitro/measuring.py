"""`nitro measure`: one look at how good a bot is and whether it is getting better. Its newest save plays from
kick-offs against its own earlier saves and the scripted players, then the drills of the skill check; every
result goes into the bot's folder (`nitro.measured`).

A bot keeps only its last few saves, so each measured save's networks are also kept as a yardstick
(`yardsticks/`, without what training needs, about a third of a save): next week's save can still play
today's. At most `YARDSTICKS` stay, the first always and the others spread out. Training is not touched."""

from __future__ import annotations

import dataclasses
import time
from collections.abc import Callable
from typing import Any

import torch

from nitro import eval as matches
from nitro import measured, skills
from nitro.gauntlet import DEFAULT_OPPONENTS, append_report, gauntlet_game, run_gauntlet
from nitro.gauntlet_card import REPORT, verdict
from nitro.ladder import steps_words
from nitro.runs import UNREADABLE, RunFolder
from nitro.selector import not_yet
from nitro.skill_words import SKILLS
from nitro.strength import match_seed
from nitro.tasks import EVAL_SEEDS, TASKS

FOLDER = "yardsticks"
YARDSTICKS = 8
RIVALS = 3  # earlier saves one measuring plays against
_TRAINING_ONLY = ("rng_cpu", "rng_cuda", "ramp_starts", "selfplay", "all_settings")


def keep_yardstick(folder: RunFolder, side: matches.Side) -> None:
    """Keeps what `side`'s save needs to play again, and lets go of the one that is missed least."""
    place = folder.root / FOLDER
    place.mkdir(exist_ok=True)
    state = {k: v for k, v in side.state.items() if k not in _TRAINING_ONLY}
    state["learner"] = {"model": side.state["learner"]["model"]}
    file = place / f"{side.agent_steps:012d}.pt"
    partial = file.with_name(file.name + ".partial")
    torch.save(state, partial)
    partial.replace(file)
    while len(files := _files(folder)) > YARDSTICKS:
        known = yardsticks(folder)
        left = [steps for steps in files if steps not in known and steps != side.agent_steps]
        gone = left[0] if left else least_missed(files)
        (place / f"{gone:012d}.pt").unlink(missing_ok=True)


def least_missed(steps: list[int]) -> int:
    """The one whose neighbours lie closest together for its age; never the first or the last two."""
    middle = range(1, len(steps) - 2)
    return steps[min(middle, key=lambda i: (steps[i + 1] - steps[i - 1]) / max(1, steps[-1] - steps[i]))]


def yardsticks(folder: RunFolder) -> list[int]:
    """The agent steps of the kept yardsticks, oldest first. One without a result is of training the bot went
    back from (`nitro.goback` cuts its results): it is not of this bot's way here."""
    known = set(measured.saves(measured.read(folder.root)))
    return sorted(steps for steps in _files(folder) if steps in known)


def _files(folder: RunFolder) -> list[int]:
    found = [f.stem for f in (folder.root / FOLDER).glob("*.pt")]
    return sorted(int(stem) for stem in found if stem.isdigit())


def rivals(folder: RunFolder, newest: int, lines: list[dict[str, Any]]) -> list[int]:
    """The earlier saves the save at `newest` plays: the one measured last, the oldest there is, and one
    between; for a bot never measured, its saves."""
    there = sorted({*yardsticks(folder), *(int(p.name) for p in folder.complete_checkpoints())})
    there = [steps for steps in there if steps < newest]
    if len(there) <= RIVALS:
        return there
    done = [steps for steps in measured.saves(lines) if steps in there]
    last = done[-1] if done else there[-1]
    others = [steps for steps in there[1:] if steps != last]
    middle = min(others, key=lambda steps: abs(steps - (there[0] + last) / 2))
    return sorted({there[0], middle, last})


def _side(folder: RunFolder, steps: int) -> matches.Side:
    """An earlier save as a player: from its checkpoint, else from its yardstick."""
    if (folder.checkpoints / f"{steps:012d}" / "state.pt").is_file():
        return matches.load_side(folder, steps)
    state = torch.load(folder.root / FOLDER / f"{steps:012d}.pt", map_location="cpu", weights_only=True)
    return matches.Side(folder.root.name, steps, state, folder.load_settings(state))


def measure(
    folder: RunFolder,
    points: int = 200,
    situations: int = 256,
    seed: int = 0,
    told: Callable[[str], None] = print,
) -> None:
    """Measures the newest save and writes each result as it comes; raises EvalError when it cannot play."""
    began = time.monotonic()
    me = matches.load_side(folder, None)
    name = folder.root.name
    if why := not_yet(me.config, "measured"):
        raise matches.EvalError(f"'{name}' cannot be measured: {why}.")
    lines = measured.read(folder.root)
    # A save measured again plays other games: the same ones counted twice would look surer than they are.
    seed += 101 * sum(line["steps"] == me.agent_steps for line in lines)
    earlier = rivals(folder, me.agent_steps, lines) if me.config.env.opponents else []
    drills = [t for t in skills.DEFAULT_TASKS if skills.unsuited(TASKS[t], me.config) is None]
    parts = len(earlier) + (len(DEFAULT_OPPONENTS) if me.config.env.opponents else 0) + len(drills)
    done = 0

    def step(what: str) -> None:
        nonlocal done
        done += 1
        told(f"Step {done} of {parts}: {what}")

    if me.config.env.opponents:
        ready = dataclasses.replace(me, config=gauntlet_game(me.config))
        for steps in earlier:
            words = f"its save at {steps_words(steps)} steps"
            step(f"a match against {words}")
            try:
                them = _side(folder, steps)
                them = dataclasses.replace(them, config=gauntlet_game(them.config))
                played = matches.play(ready, them, points, match_seed(seed, me.agent_steps, steps))
            except (matches.EvalError, *UNREADABLE) as err:
                told(f"  left out: {err}")
                continue
            line = measured.match(
                me.agent_steps,
                played.blue_goals,
                played.orange_goals,
                played.points,
                words,
                against_steps=steps,
                kickoffs=True,
            )
            measured.append(folder.root, line)
            told("  " + _said(line))
        cards = []
        for number, opponent in enumerate(DEFAULT_OPPONENTS):
            step(f"a match against the scripted {opponent}")
            [card] = run_gauntlet(me, (opponent,), points, seed + 7919 * number)
            cards.append(card)
            told("  " + verdict(card.entry()))
        append_report(folder.root / REPORT, me.agent_steps, cards, seed, points)
        keep_yardstick(folder, me)
    results = []
    for task in drills:
        step(f"a drill: {SKILLS.get(task, task).lower()}")
        for result in skills.run_battery(me, (task,), situations):
            results.append(result)
            told("  " + result.line())
    skills.save_results(folder.root, me.agent_steps, results, EVAL_SEEDS[0], situations)
    took = {"at": time.time(), "steps": me.agent_steps, "kind": "took", "seconds": time.monotonic() - began}
    measured.append(folder.root, took)
    told(f"Measured {name} at {steps_words(me.agent_steps)} steps.")


def _said(line: dict[str, Any]) -> str:
    if line["share"] is None:
        return "nobody scored"
    return f"{line['share']:.0%} of the goals (95% range {line['low']:.0%} to {line['high']:.0%})"
