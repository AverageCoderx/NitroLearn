"""Your own other NitroLearn bots as opponents (`[opponents] my_bots`).

Each named bot's save (its newest when the run starts, or `name@steps`) drives the Orange cars of an equal
part of `my_bots_share` of the games, beside self-play's past versions (`NitroConfig.opponent_arenas`). Its
networks are built from its own settings, so they may differ in size from this bot's, but it must read the
same observation: the same game size, observation, ball prediction, tick skip and action table. It never
learns; its games are counted (`my_bots_<name>_games`, `_goal_share`), never rated.
"""

from __future__ import annotations

import re
from pathlib import Path

import torch

from nitro.config.schema import NitroConfig
from nitro.runs import RunFolder, actions_problem
from nitro.selfplay import Frozen

COLUMN = "my_bots"
# What both bots must share for the other bot's policy to read this bot's observation as it was trained to.
SAME = (
    ("env.team_size", lambda c: c.env.team_size),
    ("env.opponents", lambda c: c.env.opponents),
    ("env.observation", lambda c: c.env.observation),
    ("env.obs_team_size", lambda c: c.env.obs_team_size),
    ("env.ball_prediction", lambda c: tuple(c.env.ball_prediction)),
    ("env.tick_skip", lambda c: c.env.tick_skip),
)


class MyBotError(ValueError):
    """A bot named in opponents.my_bots cannot be played against; the message says why."""


def label(name: str) -> str:
    """A bot's name as it appears in the metrics columns: letters, digits and _ only."""
    return re.sub(r"[^a-z0-9_]+", "_", name.partition("@")[0].lower()).strip("_") or "bot"


def load(name: str, runs: Path, config: NitroConfig) -> tuple[dict[str, torch.Tensor], NitroConfig, str]:
    """The policy weights, settings and description ("racer at 500,000,000 agent steps") of the bot named
    `name` ("racer" or "racer@500000000") in the runs folder `runs`, checked against this bot's `config`."""
    bot, _, at = name.partition("@")
    folder = RunFolder(runs / bot)
    if not folder.info.is_file():
        raise MyBotError(f"opponents.my_bots: there is no bot called '{bot}' in {runs}")
    steps = int(at.replace("_", "")) if at else 0
    state = folder.load_checkpoint(steps) if steps else folder.load_latest()
    if state is None:
        saves = ", ".join(f"{int(p.name):,}" for p in folder.complete_checkpoints()) or "none yet"
        which = f"no save at {steps:,} agent steps" if steps else "no save yet"
        raise MyBotError(f"opponents.my_bots: '{bot}' has {which} (saves: {saves})")
    what = f"{bot} at {int(state['agent_steps']):,} agent steps"
    if "specialists" in state:
        raise MyBotError(f"opponents.my_bots: {what} is a multi-model bot, which cannot be an opponent yet")
    model = state["learner"]["model"]
    if problem := actions_problem(model, f"opponents.my_bots: {what}"):
        raise MyBotError(problem)
    try:
        theirs = folder.load_settings(state)
    except ValueError as err:
        raise MyBotError(f"opponents.my_bots: {what}: its settings cannot be read ({err})") from None
    differs = [f"{path} is {get(theirs)!r} there and {get(config)!r} here" for path, get in SAME
               if get(theirs) != get(config)]  # fmt: skip
    if differs:
        raise MyBotError(
            f"opponents.my_bots: {what} reads another observation than this bot, so it cannot play here: "
            + "; ".join(differs)
        )
    weights = {k: v for k, v in model.items() if k.startswith(("shared.", "policy."))}
    return weights, theirs, what


def frozen_for(config: NitroConfig, runs: Path) -> tuple[Frozen | None, list[str]]:
    """Your bots of `config` as frozen networks in their games, and one line for the run log per bot."""
    names = config.opponents.my_bots
    if not names:
        return None, []
    _, (start, stop) = config.opponent_arenas()
    loaded = [load(name, runs, config) for name in names]
    labels = tuple(label(name) for name in names)
    if len(set(labels)) < len(labels):
        raise MyBotError("opponents.my_bots: two bots have the same name in the metrics; rename one")
    share = (stop - start) // len(names)
    lines = [f"Playing against your bot {what} in about {share} games." for _, _, what in loaded]
    frozen = Frozen(
        COLUMN,
        start,
        stop,
        tuple(weights for weights, _, _ in loaded),
        configs=tuple(theirs for _, theirs, _ in loaded),
        labels=labels,
    )
    return frozen, lines


def columns(config: NitroConfig) -> list[str]:
    """The metrics columns of the games against your bots."""
    if not config.opponents.my_bots:
        return []
    out = [f"{COLUMN}_games", f"{COLUMN}_goal_share"]
    for name in config.opponents.my_bots:
        out += [f"{COLUMN}_{label(name)}_games", f"{COLUMN}_{label(name)}_goal_share"]
    return out
