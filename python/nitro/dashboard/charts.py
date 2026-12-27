"""The Overview's charts: every column a bot's metrics.csv records, sorted into folders with a plain title,
what it means and its unit, and each chart's points over all of the training or its newest part, thinned on
this side so the page draws a few hundred points whatever the length of the run.

The folders are worked out from the file's own columns: a column this catalog does not know (one a newer
version adds) lands in "Other" under its name in words, so nothing recorded is ever left out."""

from __future__ import annotations

import bisect
import functools
import inspect
import itertools
import math
import operator
import re
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from typing import Any, cast

from nitro import timeline
from nitro.config.rewards import custom_kinds
from nitro.dashboard import bots, describe
from nitro.dashboard.rewards import KINDS, decisions_a_minute
from nitro.runs import RunFolder

# The folders in the order the page shows them: (id, title, colour, what it holds). Folders of one kind share
# a colour (the page's categorical colours 1 to 7, in this order; "other" is neutral).
FOLDERS = (
    (
        "rewards",
        "Rewards",
        1,
        "Each reward before its weight, per step: rising means the bot does more of it.",
    ),
    ("shares", "Reward shares", 1, "Each reward's part of all the reward paid."),
    ("fires", "How often rewards pay", 1, "How many times a minute each reward pays one car."),
    ("reward_details", "Reward details", 1, "Each reward after its weight, before and after zero-sum."),
    ("play", "Game play", 2, "How the bots play: touches, speed, boost, time in the air."),
    ("mechanics", "Mechanics", 2, "Shots, saves, aerials, dribbles, flicks, flip resets, demos."),
    ("starts", "Kickoffs and starts", 2, "How the games each way of starting them go."),
    ("sizes", "Game sizes", 2, "Each game size of a bot that plays several (1v1, 2v2, 3v3)."),
    ("learning", "Learning", 3, "How the policy learns: its randomness and the size of each update."),
    ("network", "Network health", 3, "The size of the networks' weights and of each change to them."),
    ("value", "Value and critic", 4, "How well the bot predicts what a situation is worth."),
    ("speed", "Speed and hardware", 5, "How fast it trains, and where each round's time goes."),
    ("selfplay", "Self-play", 6, "Games against saved past versions of the bot, and its skill rating."),
    ("exploiters", "Exploiters", 6, "Games against copies trained to beat the bot (Exploiters)."),
    ("opponents", "Other bots", 6, "Games against an RLBot bot and your own bots (Other bots)."),
    ("replays", "Learning from replays", 7, "Copying replays while it trains (Replays in training)."),
    ("other", "Other", 0, "Numbers this list has no folder for, under their names in metrics.csv."),
)
FOLDER_IDS = tuple(folder[0] for folder in FOLDERS)
# The charts of "Your charts" until it is changed: the ones the bot records, in this order.
DEFAULT_PINNED = (
    "reward_per_step",
    "steps_per_second",
    "touches_per_minute",
    "fired_goal",
    "episode_seconds",
    "rating_mu",
    "strength",
    "entropy",
)
# Columns that are the charts' own axis or count, never charts.
_NOT_CHARTS = {"agent_steps", "iteration"}
_PER_MIN = "a minute, per car"


@dataclass(frozen=True)
class Chart:
    """One chart: its id (its column, or `share_<label>` for a reward's share), folder, plain title, what it
    means, the unit after its numbers, and the factor its column's numbers are shown multiplied by."""

    id: str
    folder: str
    title: str
    about: str
    unit: str = ""
    scale: float = 1.0
    nerd: str = ""

    def view(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "folder": self.folder,
            "title": self.title,
            "about": self.about,
            "unit": self.unit,
            "nerd": self.nerd,
        }


# Column -> (folder, title, what it means, unit, factor shown, nerd explanation).
_FIXED: dict[str, tuple[str, str, str, str, float, str]] = {
    "reward_per_step": (
        "rewards",
        "All rewards together",
        "What the bot is paid per step, all rewards added up: going up is good, but it also moves when "
        "rewards change.",
        "",
        1,
        "reward_per_step: the weighted reward per agent step after zero-sum, summed over every reward.",
    ),
    "episode_seconds": (
        "play",
        "Game length",
        "Seconds until a goal or a reset. Neither way is better on its own.",
        "s",
        1,
        "episode_seconds: mean length of the episodes that ended this iteration.",
    ),
    "touches_per_minute": (
        "play",
        "Ball touches",
        "Touches a minute per car. Going up is good early on.",
        "/min",
        1,
        "",
    ),
    "in_air_share": (
        "play",
        "Time in the air",
        "Share of the time the cars are off the ground.",
        "%",
        100,
        "",
    ),
    "speed_kmh": (
        "play",
        "Car speed",
        "The cars' average speed.",
        "km/h",
        1,
        "",
    ),
    "speed_to_ball_kmh": (
        "play",
        "Speed toward the ball",
        "High when the cars chase the ball.",
        "km/h",
        1,
        "",
    ),
    "boost_held": (
        "play",
        "Boost in the tank",
        "Average boost held, 0 to 100.",
        "",
        1,
        "",
    ),
    "supersonic_share": (
        "play",
        "Supersonic",
        "Share of the time at full speed.",
        "%",
        100,
        "",
    ),
    "demolished_share": (
        "play",
        "Time demolished",
        "Share of the time cars wait to respawn.",
        "%",
        100,
        "",
    ),
    "ball_on_car_share": (
        "play",
        "Ball on the car",
        "Share of the time the ball rests on a car (dribbling).",
        "%",
        100,
        "",
    ),
    "shots_per_minute": (
        "mechanics",
        "Shots",
        "Touches that send the ball toward the goal, a minute, per car.",
        "/min",
        1,
        "",
    ),
    "saves_per_minute": (
        "mechanics",
        "Saves",
        "Touches that turn the ball away from its own goal, a minute, per car.",
        "/min",
        1,
        "",
    ),
    "aerial_touches_per_minute": (
        "mechanics",
        "Aerial touches",
        "Touches in the air, a minute, per car.",
        "/min",
        1,
        "Touches with the car above 300 units.",
    ),
    "dribbles_per_minute": (
        "mechanics",
        "Dribbles",
        "The ball carried on the car for 0.75 s or more, a minute, per car.",
        "/min",
        1,
        "",
    ),
    "flicks_per_minute": (
        "mechanics",
        "Flicks",
        "A carried ball fired off by the car's own flip, a minute, per car.",
        "/min",
        1,
        "",
    ),
    "double_taps_per_minute": (
        "mechanics",
        "Double taps",
        "Aerial, off the backboard, the same car again, a minute, per car.",
        "/min",
        1,
        "",
    ),
    "flip_resets_per_minute": (
        "mechanics",
        "Flip resets",
        "The flip won back by touching the ball with the wheels, a minute, per car.",
        "/min",
        1,
        "",
    ),
    "flip_reset_height": (
        "mechanics",
        "Flip reset height",
        "How high the ball is at the flip resets (the ceiling is 2044).",
        "uu",
        1,
        "Mean ball height in Unreal units.",
    ),
    "flip_reset_goal_dist": (
        "mechanics",
        "Flip reset distance from the net",
        "How far the ball is from the opponents' goal line at the flip resets (midfield is 5120).",
        "uu",
        1,
        "",
    ),
    "reset_musty_goals_per_hour": (
        "mechanics",
        "Reset musty goals",
        "Goals within 6 s of a flip reset with a back flip between, per car and hour.",
        "/h",
        1,
        "",
    ),
    "reset_musty_goal_speed_kmh": (
        "mechanics",
        "Reset musty goal speed",
        "How fast the ball goes into the net at those goals.",
        "km/h",
        1,
        "",
    ),
    "demos_per_minute": (
        "mechanics",
        "Demolitions",
        "Cars demolished, a minute, per car.",
        "/min",
        1,
        "",
    ),
    "kickoff_touch_s_diagonal": (
        "starts",
        "Kickoff first touch, diagonal",
        "Seconds until a car first touches the ball from the diagonal spots. Lower is faster.",
        "s",
        1,
        "",
    ),
    "kickoff_touch_s_offcenter": (
        "starts",
        "Kickoff first touch, off-centre",
        "Seconds until a car first touches the ball from the spots back and to the side.",
        "s",
        1,
        "",
    ),
    "kickoff_touch_s_back": (
        "starts",
        "Kickoff first touch, straight back",
        "Seconds until a car first touches the ball from the spot straight back.",
        "s",
        1,
        "",
    ),
    "kickoff_count_diagonal": (
        "starts",
        "Diagonal kickoffs",
        "Diagonal kickoffs touched each round.",
        "",
        1,
        "",
    ),
    "kickoff_count_offcenter": (
        "starts",
        "Off-centre kickoffs",
        "Off-centre kickoffs touched each round.",
        "",
        1,
        "",
    ),
    "kickoff_count_back": (
        "starts",
        "Straight-back kickoffs",
        "Straight-back kickoffs touched each round.",
        "",
        1,
        "",
    ),
    "entropy": (
        "learning",
        "Randomness of its choices",
        "Falls slowly as it gets sure of itself. 1 is picking at random.",
        "",
        1,
        "entropy: the policy's mean entropy, scaled to 1 for uniform.",
    ),
    "policy_change": (
        "learning",
        "How far each update moved it",
        "How much the choices changed in one update. Small and steady is healthy.",
        "",
        1,
        "policy_change: exact KL divergence of the policy before and after the iteration's update, on "
        "sampled states.",
    ),
    "approx_kl": (
        "learning",
        "Change per learning step",
        "How much each learning step changed the choices.",
        "",
        1,
        "approx_kl: PPO's approximate KL divergence per minibatch.",
    ),
    "clip_fraction": (
        "learning",
        "Clipped updates",
        "Share of samples where the learning step was held back for being too large.",
        "%",
        100,
        "clip_fraction: share of samples PPO's ratio clip cut.",
    ),
    "policy_loss": (
        "learning",
        "Policy loss",
        "The policy's training loss. It moves around zero; its trend says little on its own.",
        "",
        1,
        "policy_loss: PPO's clipped surrogate loss.",
    ),
    "policy_lr": (
        "learning",
        "Policy learning rate",
        "How big the policy's learning steps are (ppo.policy_lr).",
        "",
        1,
        "",
    ),
    "update_size": (
        "learning",
        "Size of each update",
        "How far an update moved the networks' weights, relative to their size.",
        "",
        1,
        "update_size: |θ after - θ before| / |θ before|.",
    ),
    "skipped_updates": (
        "learning",
        "Skipped updates",
        "Updates dropped because a number overflowed. Zero is normal.",
        "",
        1,
        "",
    ),
    "grad_scale": (
        "learning",
        "Loss scale",
        "With FP16 precision: how far the numbers are scaled up to stay precise. It is 1 with FP32.",
        "",
        1,
        "grad_scale: the mixed-precision loss scale.",
    ),
    "reward_scale": (
        "learning",
        "Reward scale",
        "What the rewards are divided by before learning, so their size stays steady.",
        "",
        1,
        "reward_scale: the running return scale of the reward normaliser.",
    ),
    "entropy_coef": (
        "learning",
        "Exploration bonus",
        "The bonus moved to hold the randomness near its target (ppo.entropy_target).",
        "",
        1,
        "",
    ),
    "advantage_kept": (
        "learning",
        "Samples it learns from",
        "Share of the samples the policy learns from (ppo.advantage_keep).",
        "%",
        100,
        "",
    ),
    "advantage_kept_size": (
        "learning",
        "Advantage it learns from",
        "Share of the advantages' total size in the samples kept.",
        "%",
        100,
        "",
    ),
    "advantage_rows": (
        "learning",
        "Samples the learning steps run on",
        "Kept samples plus a random share of the others (ppo.advantage_keep_rest).",
        "%",
        100,
        "",
    ),
    "explained_variance": (
        "value",
        "Value prediction",
        "1 is perfect; near 0 it is still guessing.",
        "",
        1,
        "explained_variance of the value network's predictions of the returns.",
    ),
    "value_loss": (
        "value",
        "Value loss",
        "How wrong the value predictions are. Lower is better.",
        "",
        1,
        "",
    ),
    "start_value": (
        "value",
        "Value of a fresh start",
        "What the bot thinks a new game is worth, in reward.",
        "",
        1,
        "start_value: the critic's mean value of the fresh starts learned from, raw reward units.",
    ),
    "start_value_share": (
        "value",
        "Value of a fresh start, per goal",
        "The same as a share of the goal reward's weight.",
        "",
        1,
        "",
    ),
    "goal_explained_variance": (
        "value",
        "Goal critic's prediction",
        "How well the long-range goal critic predicts. 1 is perfect.",
        "",
        1,
        "",
    ),
    "goal_loss": (
        "value",
        "Goal critic's loss",
        "How wrong the goal critic is. Lower is better.",
        "",
        1,
        "",
    ),
    "vdag_loss": (
        "value",
        "Twin critics' loss",
        "The optimistic twin critics' loss.",
        "",
        1,
        "vdag_loss: the twin critics' expectile loss, per twin.",
    ),
    "vdag_dose": (
        "value",
        "Twin critics' push",
        "How much the twin critics add to what the policy learns.",
        "",
        1,
        "Spread of the twin critics' addition to the advantages, as a share of theirs.",
    ),
    "vdag_headroom": (
        "value",
        "Twin critics' headroom",
        "How much more the twin critics think the bot could get than the value expects.",
        "",
        1,
        "",
    ),
    "vdag_clamped": (
        "value",
        "Twin critics' clamped share",
        "Share of samples whose push was cut.",
        "%",
        100,
        "",
    ),
    "head_loss_weight": (
        "value",
        "Extra critics' loss weight",
        "What the goal and twin critics' losses are multiplied by.",
        "",
        1,
        "1 / PopArt's variance (ppo.head_loss_scale = 'popart').",
    ),
    "steps_per_second": (
        "speed",
        "Training speed",
        "Steps a second while it trains. Higher is better.",
        "steps/s",
        1,
        "",
    ),
    "wall_steps_per_second": (
        "speed",
        "Speed, saves included",
        "Steps a second by the clock, with saves and bookkeeping counted.",
        "steps/s",
        1,
        "",
    ),
    "playing_steps_per_second": (
        "speed",
        "Playing speed",
        "Steps a second while the games play.",
        "steps/s",
        1,
        "",
    ),
    "playing_seconds": (
        "speed",
        "Time playing",
        "Seconds each round spends playing the games.",
        "s",
        1,
        "",
    ),
    "learning_seconds": (
        "speed",
        "Time learning",
        "Seconds each round spends learning from them.",
        "s",
        1,
        "",
    ),
    "env_wait_seconds": (
        "speed",
        "Waiting for the games",
        "Seconds each round waits for the game physics.",
        "s",
        1,
        "",
    ),
    "inference_seconds": (
        "speed",
        "Choosing actions",
        "Seconds each round the network spends choosing the cars' actions.",
        "s",
        1,
        "",
    ),
    "launch_seconds": (
        "speed",
        "Handing work to the card",
        "Seconds each round spends handing the network's work to the graphics card.",
        "s",
        1,
        "",
    ),
    "submit_seconds": (
        "speed",
        "Handing steps to the games",
        "Seconds each round spends handing the actions to the game workers.",
        "s",
        1,
        "",
    ),
    "other_seconds": (
        "speed",
        "Other playing time",
        "The rest of the playing time.",
        "s",
        1,
        "",
    ),
    "ball_prediction_fresh_share": (
        "speed",
        "Ball predicted afresh",
        "Share of decisions whose ball prediction started over (after a touch or a reset).",
        "%",
        100,
        "env.ball_prediction: each game keeps the ball's predicted path and carries it on while the ball "
        "moves as predicted; a fresh prediction costs far more time than carrying one on.",
    ),
    "ball_prediction_time_share": (
        "speed",
        "Time predicting the ball",
        "Share of the games' time spent predicting where the ball will be.",
        "%",
        100,
        "",
    ),
    "rating_mu": (
        "selfplay",
        "Skill rating",
        "Its rating from games against its past versions. Higher is better.",
        "",
        1,
        "",
    ),
    "rating_sigma": (
        "selfplay",
        "Rating uncertainty",
        "How unsure the rating is. It shrinks as games are played.",
        "",
        1,
        "",
    ),
    "pool_size": (
        "selfplay",
        "Past versions kept",
        "How many saved past versions it can play against.",
        "",
        1,
        "",
    ),
    "pool_goal_share": (
        "selfplay",
        "Goals against past versions",
        "Its share of the goals in those games. Over 50% means it beats them.",
        "%",
        100,
        "",
    ),
    "matchmaking": (
        "selfplay",
        "Match evenness",
        "How far the predicted win chance was from 50%. 0 is even.",
        "",
        1,
        "",
    ),
    "pool_goal_share_even": (
        "selfplay",
        "Goals against past versions, even starts",
        "The same, from starts that place every car alike.",
        "%",
        100,
        "",
    ),
    "pool_games_even": (
        "selfplay",
        "Games against past versions, even starts",
        "How many each round.",
        "",
        1,
        "",
    ),
    "start_edge": (
        "selfplay",
        "Blue's goals from practice starts",
        "Blue's share of the goals from the practice starts, the bot against itself.",
        "%",
        100,
        "",
    ),
    "rlbot_games": (
        "opponents",
        "Games against the RLBot bot",
        "Games against the RLBot bot (opponents.bot) that ended in a goal, each round.",
        "",
        1,
        "",
    ),
    "rlbot_goal_share": (
        "opponents",
        "Goals against the RLBot bot",
        "Its share of the goals in those games. Over 50% means it beats the RLBot bot.",
        "%",
        100,
        "",
    ),
    "rlbot_late_share": (
        "opponents",
        "RLBot bot's late answers",
        "The share of physics ticks the RLBot bot did not answer within opponents.answer_ms: each one held "
        "its games and their group. Near 0 is good; a high share is what slows the run.",
        "%",
        100,
        "",
    ),
    "my_bots_games": (
        "opponents",
        "Games against your bots",
        "Games against your bots (opponents.my_bots) that ended in a goal, each round.",
        "",
        1,
        "",
    ),
    "my_bots_goal_share": (
        "opponents",
        "Goals against your bots",
        "Its share of the goals in those games. Over 50% means it beats them.",
        "%",
        100,
        "",
    ),
    "exploiter_games": (
        "exploiters",
        "Games against its exploiters",
        "Games against its exploiters that ended in a goal, each round.",
        "",
        1,
        "",
    ),
    "exploiter_goal_share": (
        "exploiters",
        "Goals against its exploiters",
        "Its share of the goals in those games. Over 50% means it beats them.",
        "%",
        100,
        "",
    ),
    "exploiters_retired": (
        "exploiters",
        "Exploiters retired",
        "How many of its exploiters it beat clearly enough to stop playing them (exploiters.retire_share).",
        "",
        1,
        "",
    ),
    "vs_main_games": (
        "exploiters",
        "Games against the bot",
        "An exploiter's games against the frozen bot that ended in a goal, each round.",
        "",
        1,
        "",
    ),
    "vs_main_goal_share": (
        "exploiters",
        "Goals against the bot",
        "The exploiter's share of the goals against the frozen bot: high means the bot was easy to beat.",
        "%",
        100,
        "",
    ),
    "vs_main_recent_games": (
        "exploiters",
        "Games in its window",
        "How many of its latest games against the bot its recent share is measured over "
        "(exploiters.window_games at most).",
        "",
        1,
        "",
    ),
    "vs_main_recent_share": (
        "exploiters",
        "Recent goals against the bot",
        "The exploiter's share of the goals in its latest games against the bot.",
        "%",
        100,
        "",
    ),
    "vs_main_recent_low": (
        "exploiters",
        "Recent goals against the bot, low end",
        "The low end of the 95% range of that share: its phase ends early once this reaches "
        "exploiters.target_share.",
        "%",
        100,
        "Wilson's 95% score interval of the share over the window.",
    ),
    "vs_main_recent_high": (
        "exploiters",
        "Recent goals against the bot, high end",
        "The high end of the 95% range of that share.",
        "%",
        100,
        "Wilson's 95% score interval of the share over the window.",
    ),
    "replay_mix_steps": (
        "replays",
        "Copying steps",
        "Learning steps on replays each round.",
        "",
        1,
        "",
    ),
    "replay_mix_loss": (
        "replays",
        "Copying loss",
        "How far its choices are from the players'. Lower is closer.",
        "",
        1,
        "",
    ),
    "replay_mix_agreement": (
        "replays",
        "Chooses as the players did",
        "Share of the replays' decisions where its first choice is the player's.",
        "%",
        100,
        "",
    ),
    "replay_mix_wait_seconds": (
        "replays",
        "Waiting for replays",
        "Seconds each round waits for replays to be made ready.",
        "s",
        1,
        "",
    ),
    "replay_mix_rows_kept": (
        "replays",
        "Replay moments kept",
        "Moments of the replays used each round (kickoffs only).",
        "",
        1,
        "",
    ),
    "replay_mix_rows_left_out": (
        "replays",
        "Replay moments left out",
        "Moments left out each round (kickoffs only).",
        "",
        1,
        "",
    ),
}

# Per network (policy, value, shared trunk): (column prefix, title, what it means).
_NETWORK = (
    ("grad_norm_", "Gradient size", "How strongly each learning step pulls on the {net}'s weights."),
    ("update_norm_", "Update size", "How far each round moved the {net}'s weights."),
    ("weight_norm_", "Weight size", "The overall size of the {net}'s weights."),
    ("turn_", "Weight turn", "How far the {net}'s weights turned in a round, over their size."),
    ("growth_", "Weight growth", "The size of the {net}'s weights over their size at the start."),
)
_NETWORK_NAMES = {"policy": "policy", "value": "value network", "shared": "shared trunk"}
# Per way of starting games (several state setters): (column prefix, title, what it means, unit, factor).
_SETTER = (
    ("episodes_", "games", "Games it started each round.", "", 1.0),
    ("goal_share_", "goals", "Share of the goals the team of its first car scored.", "%", 100.0),
    ("episode_seconds_", "game length", "Seconds until a goal or a reset.", "s", 1.0),
    ("touch_share_", "touched", "Share of its games where the first car touched the ball.", "%", 100.0),
)
# Per game size of a bot that plays several (`<n>v<n>_<name>`).
_SIZES = {
    "car_step_share": ("share of play", "Its share of all the cars' steps.", "%", 100.0),
    "episode_seconds": ("game length", "Seconds until a goal or a reset.", "s", 1.0),
    "goals_per_minute": ("goals", "Goals a minute of its games.", "/min", 1.0),
    "touches_per_minute": ("ball touches", "Touches a minute per car.", "/min", 1.0),
    "aerial_touches_per_minute": ("aerial touches", "Touches in the air a minute per car.", "/min", 1.0),
}
_SIZE = re.compile(r"^(\d+)v\1_(.+)$")
# The bot's games against each exploiter it plays (`exploiter_<n>_<part>`, with exploiters.retire_share).
_EXPLOITER = re.compile(r"^exploiter_(\d+)_(games|share|low)$")
_MY_BOT = re.compile(r"^my_bots_(\w+?)_(games|goal_share)$")
_EXPLOITER_PARTS = {
    "games": ("games", "Its latest games against this exploiter (exploiters.window_games at most).", "", 1.0),
    "share": ("goal share", "Its share of the goals in those games.", "%", 100.0),
    "low": (
        "goal share, low end",
        "The low end of the 95% range of that share: the exploiter retires once it reaches "
        "exploiters.retire_share.",
        "%",
        100.0,
    ),
}
# Per reward (`<prefix><label>`): (prefix, folder, title after the reward's name, what it means, unit).
_REWARD = (
    (
        "raw_",
        "rewards",
        "",
        "What it gives per step before its weight: going up means the bot does more of it (less, for a "
        "penalty).",
        "",
        "raw_{label}: the reward's mean value per agent step, before weight and zero-sum.",
    ),
    (
        "paid_abs_",
        "reward_details",
        "size paid",
        "Its size per step after its weight, a penalty counted as positive.",
        "",
        "paid_abs_{label}: mean |weighted value after zero-sum| per agent step.",
    ),
    (
        "paid_",
        "reward_details",
        "paid",
        "What it pays per step after its weight, opponents' share taken off (zero-sum).",
        "",
        "paid_{label}: mean weighted value after zero-sum per agent step.",
    ),
    (
        "own_abs_",
        "reward_details",
        "earned itself",
        "Its size per step after its weight, before the teammates' and opponents' share is mixed in.",
        "",
        "own_abs_{label}: mean |weighted value before zero-sum| per agent step.",
    ),
    (
        "fired_",
        "fires",
        "times a minute",
        "How many times a minute it pays one car.",
        "/min",
        "fired_{label}: share of agent steps on which it was not zero, times one car's decisions a minute.",
    ),
)


def reward_labels(header: list[str]) -> list[str]:
    """The rewards a metrics header records, by their label (`raw_<label>`), in its order."""
    return [column[4:] for column in header if column.startswith("raw_")]


def catalog(header: list[str], per_minute: float) -> list[Chart]:
    """A chart for every column in `header` (and a share chart per reward), in the folders' order. A
    reward's `fired_` count is shown a minute of one car's play: `per_minute` decisions."""
    labels = set(reward_labels(header)) | {c[9:] for c in header if c.startswith("paid_abs_")}
    found: list[Chart] = []
    for column in header:
        if column in _NOT_CHARTS:
            continue
        found.append(_chart(column, labels, per_minute))
        if column.startswith("paid_abs_"):
            label = column[9:]
            found.append(
                Chart(
                    f"share_{label}",
                    "shares",
                    _reward_title(label) + ": share",
                    "Its part of all the reward paid, a penalty counted by its size.",
                    "%",
                    100,
                    f"paid_abs_{label} over the sum of every reward's paid_abs_.",
                )
            )
    order = {folder: i for i, folder in enumerate(FOLDER_IDS)}
    return sorted(found, key=lambda chart: order[chart.folder])  # stable: each folder keeps the file's order


def _reward_title(label: str) -> str:
    return describe.label(label)


def _reward_about(label: str) -> str:
    """The first sentence of what the reward `label` (a second copy's label ends in its number) pays for."""
    own = custom_kinds()
    name = next((n for n in (label, re.sub(r"_\d+$", "", label)) if n in KINDS or n in own), "")
    text = inspect.cleandoc(KINDS[name].__doc__ or "") if name in KINDS else own[name].about if name else ""
    first = re.split(r"(?<=[.!?])\s", " ".join(text.split()), maxsplit=1)[0]
    return first.replace("`", "")


def _chart(column: str, labels: set[str], per_minute: float) -> Chart:
    fixed = _FIXED.get(column)
    if fixed is not None:
        folder, title, about, unit, scale, nerd = fixed
        return Chart(column, folder, title, about, unit, scale, nerd or column)
    for prefix, folder, words, about, unit, nerd in _REWARD:
        label = column[len(prefix) :]
        if column.startswith(prefix) and label in labels:
            title = _reward_title(label) + (f": {words}" if words else "")
            scale = per_minute if prefix == "fired_" else 1.0
            nerd = nerd.format(label=label)
            if prefix == "raw_" and (own := _reward_about(label)):  # what it pays for, in its own words
                about, nerd = own, f"{about} {nerd}"
            return Chart(column, folder, title, about, unit, scale, nerd)
    for prefix, words, about in _NETWORK:
        net = column[len(prefix) :]
        if column.startswith(prefix) and net:
            name = _NETWORK_NAMES.get(net, describe.label(net).lower())
            return Chart(column, "network", f"{words}: {name}", about.format(net=name), "", 1.0, column)
    bot = _MY_BOT.match(column)
    if bot is not None:
        if bot.group(2) == "games":
            return Chart(column, "opponents", f"Games against {bot.group(1)}", "Games against your bot "
                         f"{bot.group(1)} that ended in a goal, each round.", "", 1.0, column)  # fmt: skip
        return Chart(column, "opponents", f"Goals against {bot.group(1)}", "Its share of the goals in "
                     f"those games. Over 50% means it beats {bot.group(1)}.", "%", 100.0, column)  # fmt: skip
    mine = _EXPLOITER.match(column)
    if mine is not None:
        words, about, unit, scale = _EXPLOITER_PARTS[mine.group(2)]
        return Chart(column, "exploiters", f"Exploiter {mine.group(1)}: {words}", about, unit, scale, column)
    size = _SIZE.match(column)
    if size is not None and size.group(2) in _SIZES:
        words, about, unit, scale = _SIZES[size.group(2)]
        n = size.group(1)
        return Chart(column, "sizes", f"{n}v{n} {words}", about, unit, scale, column)
    for prefix, words, about, unit, scale in _SETTER:
        setter = column[len(prefix) :]
        if column.startswith(prefix) and setter:
            return Chart(
                column, "starts", f"{describe.label(setter)} starts: {words}", about, unit, scale, column
            )
    return Chart(column, "other", describe.label(column), "Recorded in metrics.csv.", "", 1.0, column)


def folders() -> list[dict[str, Any]]:
    return [
        {"id": i, "title": title, "colour": colour, "about": about} for i, title, colour, about in FOLDERS
    ]


# ---------- the points ----------
_SERIES: dict[Any, tuple[tuple[Any, ...], dict[str, list[list[float]]]]] = {}


def made_from(folder: RunFolder, m: bots.Metrics, first: int, ids: list[str] | None) -> tuple[Any, ...]:
    """Everything `view` works its answer out from, as it is now."""
    from nitro.strength import FILE

    try:
        stat = (folder.root / FILE).stat()
        strength: tuple[int, ...] = (stat.st_mtime_ns, stat.st_size)
    except OSError:
        strength = ()
    wanted = None if ids is None else tuple(map(str, ids))
    return m.identity, m.count, first, wanted, decisions_a_minute(folder), strength


def view(
    folder: RunFolder, first: int, ids: list[str] | None, points: int = 240, m: bots.Metrics | None = None
) -> dict[str, Any]:
    """The bot's charts (folders, every chart, the default "Your charts") and the points of the charts `ids`
    (every chart when None) over the metrics rows from `first` on (of `m`, the bot's metrics when None), at
    most `points` (2 or more) each: the rows' means in equal stretches of agent steps, so a spike in a long
    run still moves its stretch, and last the mean of the newest `bots.latest_rounds` rows (the chart's "now":
    one round alone jumps about)."""
    m = m or bots.metrics(folder)
    per_minute = decisions_a_minute(folder)
    charts = catalog(m.header, per_minute) if m.header else []
    strength = _strength(folder, m, first)
    if strength is not None:
        charts.append(strength[0])
    by_id = {chart.id: chart for chart in charts}
    wanted = list(by_id) if ids is None else [i for i in ids if i in by_id]
    done = _series(folder, m, first, [by_id[i] for i in wanted if i != STRENGTH], points, per_minute)
    if strength is not None:
        done = {**done, STRENGTH: strength[1]}
    return {
        "folders": folders(),
        "charts": [chart.view() for chart in charts],
        "default": [i for i in DEFAULT_PINNED if i in by_id],
        "series": {i: done[i] for i in wanted},
        "rows": m.count,
        # The strength chart's 95% range per rating, drawn under its line.
        "bands": {STRENGTH: strength[2]} if strength is not None and STRENGTH in wanted else {},
    }


def _series(
    folder: RunFolder, m: bots.Metrics, first: int, charts: list[Chart], points: int, per_minute: float
) -> dict[str, list[list[float]]]:
    """The points of at least `charts` over the rows from `first` on, kept until the file or range changes."""
    # The file as read (a resume writes it anew, maybe with as many rows), and what the points depend on.
    key = (m.identity, m.count, first, points, per_minute)
    cached = _SERIES.get(folder.metrics)
    done = cached[1] if cached is not None and cached[0] == key else {}
    missing = [chart for chart in charts if chart.id not in done]
    if missing:
        done = {**done, **_points(m, first, missing, points, begun_anew(folder))}
        _SERIES[folder.metrics] = (key, done)
    return done


_PART_POINTS = 600  # the most points of a part of a chart, and the most of its rows read for them
_PART_ROWS = 2400


def large(
    folder: RunFolder, m: bots.Metrics, first: int, chart_id: str, part: list[float | None] | None = None
) -> dict[str, Any]:
    """One chart for the large window: its `points` (and `band`) over the rows from `first` on, the same ones
    `view` gives. With `part` (two agent steps, the second None for the newest) also `detail`: the points
    between them from the part's own rows, those a long run's chart leaves out too, with a neighbour on each
    side so the line reaches the edges, `detail_band`, and `every`: whether each point is one round. Nothing
    but empty lists for a bot without this chart."""
    out: dict[str, Any] = {"points": [], "band": [], "detail": None, "detail_band": [], "every": False}
    if chart_id == STRENGTH:
        strength = _strength(folder, m, first)
        if strength is not None:
            out |= {"points": strength[1], "band": strength[2]}
        if part is not None:
            steps = [p[0] for p in out["points"]]
            start = max(0, bisect.bisect_left(steps, part[0] or 0) - 1)
            end = len(steps) if part[1] is None else bisect.bisect_right(steps, part[1]) + 1
            out |= {"detail": out["points"][start:end], "detail_band": out["band"][start:end], "every": True}
        return out
    per_minute = decisions_a_minute(folder)
    chart = next((c for c in catalog(m.header, per_minute) if c.id == chart_id), None)
    if chart is None:
        return out | {"detail": None if part is None else []}
    out["points"] = _series(folder, m, first, [chart], 240, per_minute)[chart_id]
    if part is not None:
        start = max(0, m.after(part[0] or 0) - 1)
        end = m.count if part[1] is None else min(m.count, m.after(part[1]) + 1)
        out |= {"detail": _part(m, start, end, chart), "every": end - start <= _PART_POINTS}
    return out


STRENGTH = "strength"


def _strength(
    folder: RunFolder, m: bots.Metrics, first: int
) -> tuple[Chart, list[list[float]], list[list[float]]] | None:
    """The strength chart against the pinned anchors (`nitro.strength`), from its own file: the ratings of
    the saves made from metrics row `first` on, and their 95% ranges."""
    from nitro.strength import FILE, read

    ratings = read(folder.root / FILE)["ratings"]
    if not ratings:
        return None
    since = m.value("agent_steps", first) if first and first < m.count else None
    kept = [r for r in ratings if since is None or r["agent_steps"] >= since]
    shown = [[r["agent_steps"], r["rating"]] for r in kept]
    band = [[r["agent_steps"], r["low"], r["high"]] for r in kept]
    chart = Chart(
        STRENGTH,
        "selfplay",
        "Strength against the pinned anchors",
        "The bot's rating after each save against a few saves pinned as fixed points (strength.anchors): the "
        "first anchor is 0, 400 more means about ten goals for every one against. The shade around the line "
        "is each rating's 95% range. For your own reading of the run.",
        nerd="strength.json",
    )
    return chart, shown, band


def _added(values: Iterable[float], so_far: float = 0.0) -> float:
    """`values` added to `so_far` one after the other (`sum`'s last digit depends on the version of
    Python)."""
    return functools.reduce(operator.add, values, so_far)


WAVE = 15.0  # seconds of play after all games begin anew in which the counts of play jump
_PLAYED = ("play", "mechanics", "fires")  # the folders whose charts leave those rounds out


def begun_anew(folder: RunFolder) -> tuple[list[int], float]:
    """The agent steps at which all its games began anew together (every start and save), and how many steps
    after it that shows: nobody has reached the ball yet, then everybody does at once."""
    config = bots.listed_settings(folder)[0]
    if config is None:
        return [], 0.0
    cars = config.env.num_arenas * config.env.team_size * (2 if config.env.opponents else 1)
    begun = sorted({point.steps for point in timeline.points(folder)})
    return begun, WAVE * cars * 120 / config.env.tick_skip


def settled(steps: Sequence[float | None], begun: list[int], after: float) -> list[bool]:
    """For each round, by its agent steps, whether it is past the jump after its games began anew; every one
    when that would leave out more than half."""
    kept = [
        at is not None and not ((i := bisect.bisect_left(begun, at)) and at - begun[i - 1] <= after)
        for at in steps
    ]
    return kept if sum(kept) >= max(30, len(kept) // 2) else [True] * len(kept)


def _points(
    m: bots.Metrics,
    first: int,
    charts: list[Chart],
    points: int,
    anew: tuple[list[int], float] = ([], 0.0),
) -> dict[str, list[list[float]]]:
    rows = m.rows_from(first)
    m.prefetch(rows)  # every chart reads these rows: their numbers read once, in one pass
    steps = m.values(["agent_steps"], rows)["agent_steps"]
    kept = [(row, x) for row, x in zip(rows, steps, strict=True) if x is not None]
    if not kept:
        return {chart.id: [] for chart in charts}
    # Equal stretches of steps, and a last point of its own: the chart's "now", at the newest row.
    x0, x1 = kept[0][1], kept[-1][1]
    width = (x1 - x0) / (points - 1) if x1 > x0 else 1.0
    buckets = [min(points - 2, max(0, int((x - x0) / width))) for _, x in kept[:-1]] + [points - 1]
    kept_rows = [row for row, _ in kept]
    columns = ["paid_abs_" + c.id[6:] if c.id.startswith("share_") else c.id for c in charts]
    table = m.values(columns, kept_rows)
    shares = _share_sums(m, kept_rows) if any(c.id.startswith("share_") for c in charts) else []
    newest = bots.latest_rounds(len(kept))
    out: dict[str, list[list[float]]] = {}
    xs = [x for _, x in kept]
    # The rows of each stretch: (stretch, its first row, the row after its last, its steps added up).
    runs = []
    for bucket, same in itertools.groupby(range(len(buckets)), key=buckets.__getitem__):
        at = list(same)
        runs.append((bucket, at[0], at[-1] + 1, _added(xs[at[0] : at[-1] + 1])))
    calm = settled(xs, *anew)
    for chart in charts:
        share = chart.id.startswith("share_")
        numbers = table["paid_abs_" + chart.id[6:] if share else chart.id]
        if share:
            numbers = [v / shares[k] if v is not None and shares[k] else None for k, v in enumerate(numbers)]
        if chart.folder in _PLAYED and not all(calm):
            numbers = [v if ok else None for v, ok in zip(numbers, calm, strict=True)]
        # The newest row holding a number goes alone into the last stretch; each stretch's sums are added in
        # row order.
        last = next((k for k in range(len(numbers) - 1, -1, -1) if numbers[k] is not None), None)
        if last is None:
            out[chart.id] = []
            continue
        sx, sy, n = [0.0] * points, [0.0] * points, [0] * points
        blanks = None in numbers
        for bucket, start, end, whole in runs:
            if start >= last:
                break
            part = numbers[start : min(end, last)]
            held = [v for v in part if v is not None] if blanks else cast(list[float], part)
            if not blanks and end <= last and not n[bucket]:
                sx[bucket] = whole
            else:
                there = [x for x, v in zip(xs[start:end], part, strict=False) if v is not None]
                sx[bucket] = _added(there, sx[bucket])
            sy[bucket] = _added(held, sy[bucket])
            n[bucket] += len(held)
        sx[-1] += xs[last]
        sy[-1] += numbers[last] or 0.0
        n[-1] += 1
        # Its number: the mean of the newest rounds (as it is, for a column blank in all of them).
        latest = [v for v in numbers[-newest:] if v is not None]
        if latest:
            sy[-1] = sum(latest) / len(latest)
        out[chart.id] = [
            [round(sx[b] / n[b]), _round(sy[b] / n[b] * chart.scale)] for b in range(points) if n[b]
        ]
    return out


def _part(m: bots.Metrics, start: int, end: int, chart: Chart) -> list[list[float]]:
    """The points of `chart` over the rows from `start` up to `end`: each round's own number, or the means of
    equal stretches when there are more than `_PART_POINTS`."""
    rows = list(range(start, end))
    if len(rows) > _PART_ROWS:
        # Spread over the part but not in step with anything: a column written every tenth round is found too.
        gap = len(rows) / _PART_ROWS
        spread = {start + int((k + k * 0.618034 % 1) * gap) for k in range(_PART_ROWS)}
        rows = sorted({start, *spread, end - 1})
    column = "paid_abs_" + chart.id[6:] if chart.id.startswith("share_") else chart.id
    table = m.values(["agent_steps", column], rows, every=True)
    numbers = table[column]
    if column != chart.id:
        sums = _share_sums(m, rows, every=True)
        numbers = [
            v / total if v is not None and total else None for v, total in zip(numbers, sums, strict=True)
        ]
    points = min(len(rows), _PART_POINTS)
    held: list[list[tuple[float, float]]] = [[] for _ in range(points)]
    for k, (x, value) in enumerate(zip(table["agent_steps"], numbers, strict=True)):
        if x is not None and value is not None:
            held[k * points // len(rows)].append((x, value))
    return [
        [round(sum(x for x, _ in h) / len(h)), _round(sum(v for _, v in h) / len(h) * chart.scale)]
        for h in held
        if h
    ]


def _share_sums(m: bots.Metrics, rows: list[int], every: bool = False) -> list[float]:
    """Each row's sum of every reward's `paid_abs_`: what its shares are of."""
    columns = [c for c in m.header if c.startswith("paid_abs_")]
    each = m.values(columns, rows, every)
    return [sum(each[c][k] or 0.0 for c in columns) for k in range(len(rows))]


def _round(value: float) -> float:
    """Six significant figures: enough for any chart, a third of the text."""
    if value == 0 or not math.isfinite(value):
        return value
    return round(value, 5 - math.floor(math.log10(abs(value))))
