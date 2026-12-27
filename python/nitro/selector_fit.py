"""Whether a bot can drive in a multi-model bot, and how it sees the game: the part of `nitro.selector` that
needs no PyTorch, so the dashboard's form checks a bot without loading it."""

from __future__ import annotations

import dataclasses
import re
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

from nitro.config.schema import ModelConfig, NitroConfig, observation_room
from nitro.runs import all_settings

if TYPE_CHECKING:
    import torch

# What a model must share with the multi-model bot: it decides at the same rate.
_SAME = ("env.tick_skip",)
# How a model sees the game; one that differs gets a view of its own.
_VIEW = (
    "env.observation", "env.obs_team_size", "env.team_size", "env.opponents", "env.action_masks",
    "env.ball_prediction",
)  # fmt: skip
_RECORDED = (*_SAME, *_VIEW, "env.action_delay")


@dataclass(frozen=True)
class Specialist:
    """A model the selector can hand a car to, as a multi-model run's saves keep it."""

    name: str  # its metrics label: the run's name
    label: str  # "touch at 10,000,000 agent steps"
    model: dict[str, Any]  # its [model] settings, to rebuild its networks
    weights: dict[str, torch.Tensor] = field(repr=False)
    game: dict[str, Any] = field(default_factory=dict)  # the game settings it learned with (_RECORDED)
    # Its weights when this run began, which `train_models` pulls it back toward; None while never trained.
    start: dict[str, torch.Tensor] | None = field(default=None, repr=False)
    # Its value network's units in its own run (PopArt's statistics); None when that run kept none.
    value_norm: dict[str, torch.Tensor] | None = field(default=None, repr=False)


def pseudo(name: str, config: NitroConfig) -> Specialist:
    """A bot as a model, from its settings alone (no weights): enough to tell whether it can drive in a
    multi-model bot (`problems_of`), as the dashboard's form checks before anything is loaded."""
    flat = _game_of(config)
    settings = {f.name: flat[f"model.{f.name}"] for f in dataclasses.fields(ModelConfig)}
    return Specialist(_label(name), name, settings, {}, {path: flat[path] for path in _RECORDED})


def _game_of(config: NitroConfig) -> dict[str, Any]:
    """`all_settings`, with the observation room the networks really read (`observation_room`): an
    attention network with env.obs_team_size 0 reads its own team size's room."""
    return {**all_settings(config), "env.obs_team_size": observation_room(config)}


def problems_of(specialist: Specialist, config: NitroConfig) -> list[str]:
    """Why `specialist` cannot drive in `config`'s games, in plain words (empty: it can)."""
    mine = _game_of(config)
    problems = [
        f"it decides every {theirs} ticks and this bot every {mine[path]} (env.tick_skip must match)"
        for path in _SAME
        if (theirs := specialist.game.get(path, mine[path])) != mine[path]
    ]
    delay = specialist.game.get("env.action_delay", mine["env.action_delay"])
    if delay != mine["env.action_delay"]:
        problems.append(
            f"its actions reached the game {delay} ticks after it decided and this bot's "
            f"{mine['env.action_delay']} (env.action_delay must match)"
        )
    view = view_of(specialist, config)
    if view is not None and (problem := _core_view_problem(view, config)):
        problems.append(problem)
    return problems


def _core_view_problem(view: dict[str, Any], config: NitroConfig) -> str | None:
    from nitro import _core

    try:
        _core.observation_layout_of(
            view["observation"],
            view["team_size"],
            view["opponents"],
            view["obs_team_size"],
            len(view.get("ball_prediction", ())),
        )
    except ValueError as err:
        return f"its observation cannot be built: {err}"
    env = config.env
    if view["team_size"] > env.team_size or (view["opponents"] and not env.opponents):
        theirs = f"{view['team_size']}v{view['team_size']}" if view["opponents"] else "alone"
        ours = f"{env.team_size}v{env.team_size}" if env.opponents else "alone"
        return (
            f"it learned to see games {theirs} and this bot plays {ours}, which shows it less than it needs"
        )
    return None


def view_of(specialist: Specialist, config: NitroConfig) -> dict[str, Any] | None:
    """The view of the game `specialist` needs (the core's `views` entry), or None when it sees the game as
    the run's own observation does. A save that did not record a setting saw the run's."""
    mine = _game_of(config)
    theirs = {path: specialist.game.get(path, mine[path]) for path in _VIEW}
    if theirs == {path: mine[path] for path in _VIEW}:
        return None
    times = [float(t) for t in theirs["env.ball_prediction"]]
    return {
        "observation": theirs["env.observation"],
        "team_size": int(theirs["env.team_size"]),
        "opponents": bool(theirs["env.opponents"]),
        "obs_team_size": int(theirs["env.obs_team_size"]),
        "action_masks": theirs["env.action_masks"],
        **({"ball_prediction": times} if times else {}),  # its own ball prediction
    }


def _label(name: str) -> str:
    return re.sub(r"[^a-z0-9]+", "_", name.lower()).strip("_") or "bot"
