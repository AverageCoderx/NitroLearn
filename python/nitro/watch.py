"""`nitro watch`: plays a game with a run's saved bot and records it for the match viewer (`nitro.viewer`).

One arena with the run's own settings (start states, game endings), every car driven by the saved policy,
sampled as in training. The core captures the game every few physics ticks (`nitro_core::capture`), so
the picture moves as smoothly as the simulation does; at every decision the recording also gets each car's
value estimate, how sure the bot was of the action it took and how random its choice was. A recorded game
becomes one page (`watch.html` in the run folder) that opens from a file and works offline; a live game
(`Live`) is played without end and written line by line for the viewer's feed. Nothing listens on a port
but the RLBot bot's of `--vs-bot` (on 127.0.0.1 while its game plays).
"""

from __future__ import annotations

import dataclasses
import math
import threading
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np
import torch

from nitro import _core, selector, viewer
from nitro.config import NitroConfig
from nitro.config.schema import OpponentsConfig
from nitro.envs import EnvPool, probe_config
from nitro.model import attention_encoder, build_networks
from nitro.outside import OutsideGames
from nitro.ppo import masked_log_probs
from nitro.runs import actions_problem, numbered
from nitro.viewer import feed
from nitro.viewer import recording as layouts

if TYPE_CHECKING:
    from nitro.eval import Side

# A match to watch: nobody touching the ball for this long starts a new kick-off (seconds), or two bots that
# cannot reach the ball would stand on one for good.
IDLE = 30.0
KICKOFF_FUZZ = 120.0  # uu, about a car length: each kick-off is a little different

# The frame layout the core writes (nitro_core::capture): a head, then one block per car.
LAYOUT = layouts.FORMAT
HEAD, CAR = layouts.HEAD, layouts.CAR
MOMENT = layouts.MOMENT  # numbers in a car's moment (nitro_core::snapshots::COLUMNS)


@dataclass
class Recording:
    frames: np.ndarray  # [frames, HEAD + cars * CAR] float32
    pads: list[list[float]]  # per boost pad: x, y, z, 1 if big
    every: int  # physics ticks per frame
    tick_skip: int
    # per decision: [frame, [value, sure, randomness, action(, looks | driving model)] per car]
    decisions: list[list[Any]]
    attention: dict[str, Any] | None = None  # with an attention network: {"labels": what each share is}
    rewards: Rewards | None = None  # with `rewards`: what each reward paid each car in every step
    moments: np.ndarray | None = None  # with `moments`: [decisions, cars, 41] each car's moment at a decision
    models: list[str] | None = None  # a multi-model bot's models, which the decisions' last figure names

    @property
    def cars(self) -> int:
        return int(self.frames.shape[1] - HEAD) // CAR

    def data(
        self, title: str = "", subtitle: str = "", short: str = "", names: list[str] | None = None
    ) -> dict[str, Any]:
        """The recording as the viewer's page data (what a page shows and a recording file holds)."""
        return layouts.data(
            self.frames,
            fps=120 / self.every,
            pads=self.pads,
            decisions=self.decisions,
            decisions_per_second=120 / self.tick_skip,
            title=title,
            subtitle=subtitle,
            attention=self.attention,
            rewards=self.rewards.data() if self.rewards is not None else None,
            moments=self.moments,
            models=self.models,
            short=short,
            names=names,
        )


@dataclass
class Rewards:
    """What each of the run's rewards paid each car in every step of a watched game (after zero-sum and
    weight, as the learner is paid): `pay[step, reward, car]`, the step ending at frame `frames[step]`."""

    labels: list[str]
    frames: list[int]
    pay: np.ndarray  # [steps, rewards, cars] float32
    total: np.ndarray  # [steps, cars] float32: each car's reward for the step, as the learner got it

    def data(self) -> dict[str, Any]:
        return {"labels": self.labels, "frames": self.frames, "pay": layouts.pack_floats(self.pay)}


class WatchError(Exception):
    """A game cannot be recorded; the message says why."""


def match_games(config: NitroConfig) -> NitroConfig:
    """`config`'s games as a match to watch: every point from a kick-off, played until a goal (or `IDLE`
    seconds without a touch), instead of the run's own starts and endings."""
    from nitro.config.schema import TerminalsConfig
    from nitro.config.state_setters import Kickoff

    return dataclasses.replace(
        config,
        terminals=TerminalsConfig(no_touch_seconds=IDLE),
        state_setters=(Kickoff(fuzz_uu=KICKOFF_FUZZ),),
    )


class _Rival:
    """Two saves in one game: `blue`'s plays the Blue cars and `orange`'s the Orange ones, each with its own
    networks and at its own rhythm (`nitro.eval.meet`)."""

    def __init__(self, blue: Side, orange: Side) -> None:
        from nitro import eval as matches

        try:
            size = blue.config.env.team_size
            same = orange.config.env.team_size == size
            blue, orange, tick_skip, self.every = matches.meet(blue, orange, None if same else size)
            if not blue.config.env.opponents:
                raise WatchError(f"{blue.label} trains alone, so it has nobody to play against.")
            base = blue.config
            self.config = dataclasses.replace(base, env=dataclasses.replace(base.env, tick_skip=tick_skip))
            cpu, sizes = torch.device("cpu"), matches._sizes(self.config)
            self.sides = [matches._player(side, self.config, *sizes, cpu) for side in (blue, orange)]
        except matches.DifferentGames as err:
            raise WatchError(
                f"{blue.name} and {orange.name} learned different games, so they cannot play each other. "
                f"They differ in {', '.join(err.settings)}."
            ) from None
        except matches.EvalError as err:
            raise WatchError(str(err)) from None
        self.players: list[Any] = []

    @property
    def bundles(self) -> list[selector.Saved]:
        return [side for side in self.sides if isinstance(side, selector.Saved)]

    def join(self, envs: Any, views: Any, seed: int) -> None:
        cpu = torch.device("cpu")
        self.players = [
            selector.Player(side, self.config, envs, views, cpu, False, seed + index)
            if isinstance(side, selector.Saved)
            else side.eval()
            for index, side in enumerate(self.sides)
        ]


class Game:
    """One arena played on the CPU by the policy in `state` (a checkpoint), one decision at a time; captured
    `fps` times per second of game time (at most 120, the physics rate). `start` holds the first frame."""

    def __init__(
        self,
        config: NitroConfig,
        state: dict[str, Any],
        seed: int,
        fps: int = 60,
        rewards: bool = False,
        rival: Side | None = None,
        kickoffs: bool = False,
        bot: Path | None = None,
        name: str = "this bot",
    ) -> None:
        self.rival: _Rival | None = None
        if rival is not None:
            from nitro.eval import Side

            self.rival = _Rival(Side(name, int(state["agent_steps"]), state, config), rival)
            config = self.rival.config
        if kickoffs:
            config = match_games(config)
        if bot is not None:  # its one game, and none against past versions or other bots
            config = dataclasses.replace(
                config,
                opponents=OpponentsConfig(games=1, bot=bot.resolve(), one_thread=True),
                selfplay=dataclasses.replace(config.selfplay, enabled=False),
                exploiters=dataclasses.replace(config.exploiters, enabled=False),
            )
        bundle = None
        if rival is None and config.selector.specialists:
            try:
                bundle = selector.saved(state, config, _core.num_actions(), torch.device("cpu"))
            except selector.SelectorError as err:
                raise WatchError(str(err)) from None
        elif rival is None and (problem := actions_problem(state["learner"]["model"])):
            raise ValueError(f"{problem}.")
        bundles = self.rival.bundles if self.rival is not None else [bundle] if bundle is not None else []
        views = selector.distinct_views(bundles)
        config_of_one = probe_config(config, seed)
        self.envs = EnvPool(config_of_one, pin_memory=False, views=views)
        self.tensors = self.envs.groups[0]
        self.outside: OutsideGames | None = None
        if bot is not None:
            self.outside = OutsideGames(config_of_one)
            self.outside.start()
            try:
                self.outside.attach(self.envs)
            except Exception:
                self.outside.stop()
                raise
        self.player: selector.Player | None = None
        self.models: list[str] | None = None
        self.held: list[list[Any]] = []  # each car's last figures, for a side that decides less often
        self.model: Any
        if self.rival is not None:
            self.rival.join(self.envs, views, seed)
            self.model = self.rival.players[0]
        elif bundle is not None:
            self.player = selector.Player(bundle, config, self.envs, views, torch.device("cpu"), False, seed)
            self.models = bundle.labels
            self.model = bundle.selector
        else:
            self.model = build_networks(config, self.tensors.obs.shape[1], self.tensors.mask.shape[1])
            self.model.load_state_dict(state["learner"]["model"])
        if self.rival is None:
            self.model.eval()
        # The attention view shows a plain bot's choices; a multi-model bot's figures name the model instead.
        encoder: Any = attention_encoder(self.model) if not bundles and self.rival is None else None
        if encoder is not None:
            encoder.keep_weights = True  # what the policy paid attention to at each decision
        self.encoder: Any = encoder
        self.generator = torch.Generator().manual_seed(seed)
        # Ticks per frame: the divisor of the tick skip nearest to what `fps` asks, so every decision falls on
        # a frame.
        wanted = 120 / min(max(fps, 1), 120)
        self.tick_skip = config.env.tick_skip
        self.every = min(
            (d for d in range(1, self.tick_skip + 1) if self.tick_skip % d == 0),
            key=lambda d: abs(d - wanted),
        )
        self.cars = int(self.tensors.obs.shape[0])
        self.width = layouts.width(self.cars)
        self.pads = self.envs.start_capture(0, self.every)
        self.start: list[float] = self.envs.take_capture(0)
        if len(self.start) != self.width:
            self.close()
            raise WatchError(
                f"the core wrote {len(self.start)} numbers for the first frame where frame layout {LAYOUT} "
                f"has {self.width}: the core and the Python package are from different versions (install "
                "NitroLearn again to rebuild the core)."
            )
        self.frames = 1  # captured so far
        self.reward_labels = numbered(self.envs.reward_labels) if rewards else None
        if rewards:
            self.envs.keep_reward_parts(0)
        self.attention: dict[str, Any] | None = None
        if encoder is not None:
            labels = encoder.attention_labels()
            teams = [int(self.start[HEAD + c * CAR]) for c in range(self.cars)]
            self.attention = {
                "labels": labels,
                "talk": hasattr(encoder, "talk_weights"),
                "targets": [attention_targets(labels, teams, c) for c in range(self.cars)],
            }

    def close(self) -> None:
        """Ends the RLBot bot's programs, if any (safe to call twice)."""
        if self.outside is not None:
            self.outside.stop()

    def moments(self) -> list[list[float]]:
        """Every car's moment now (`EnvPool.moments`): call before `decide` for the moment it decides in."""
        return self.envs.moments(0)

    def step_pay(self) -> tuple[np.ndarray, np.ndarray]:
        """What each reward paid each car in the step `decide` just played, [rewards, cars], and each car's
        reward as the learner got it, [cars]."""
        parts = np.asarray(self.envs.reward_parts(0), dtype=np.float32)
        return parts.reshape(-1, self.cars), self.tensors.reward.numpy().copy()

    @torch.no_grad()
    def decide(self) -> tuple[list[Any], list[float]]:
        """One decision and the step it starts: [frame looked at, figures per car] and the frames captured
        during the step, flat."""
        if self.rival is not None:
            return self._decide_match(self.rival)
        if self.player is not None:
            return self._decide_multi(self.player)
        tensors = self.tensors
        logits, value = self.model(tensors.obs)
        log_probs = masked_log_probs(logits, tensors.mask)
        probs = log_probs.exp()
        actions = torch.multinomial(probs, 1, generator=self.generator).squeeze(1)
        allowed = tensors.mask.sum(1).clamp(min=2).float()
        randomness = -(probs * log_probs.clamp(min=-1e9)).nan_to_num().sum(1) / allowed.log()
        sure = probs.gather(1, actions[:, None]).squeeze(1)
        figures: list[list[Any]] = [
            [_round(v), _round(p), _round(r), int(a)]
            for v, p, r, a in zip(value, sure, randomness, actions, strict=True)
        ]
        encoder = self.encoder
        if encoder is not None and encoder.attention_weights is not None:
            for car, shares in zip(figures, encoder.attention_weights.mean(1).tolist(), strict=True):
                car.append([round(share, 2) for share in shares])  # averaged over the heads
            if getattr(encoder, "talk_weights", None) is not None:
                for car, heard in zip(figures, _loudest(encoder.talk_weights), strict=True):
                    car.append(heard)
        decision = [self.frames - 1, *figures]  # the frame the bot is looking at
        tensors.actions.copy_(actions)
        self.envs.step(0)
        self.envs.wait(0)
        new = self.envs.take_capture(0)
        self.frames += len(new) // self.width
        return decision, new

    def _decide_match(self, rival: _Rival) -> tuple[list[Any], list[float]]:
        """`decide` for two saves: each works out every car and plays its own, every `rival.every` steps."""
        tensors = self.tensors
        orange = torch.arange(self.cars) % 2 == 1  # as the core seats them (nitro.evaluate.other_rows)
        figures: list[list[Any]] = [[] for _ in range(self.cars)]
        actions = tensors.actions.clone()
        for side, player in enumerate(rival.players):
            mine = orange if side else ~orange
            decides = mine & (tensors.step.long() % rival.every[side] == 0)
            if isinstance(player, selector.Player):
                now = player.decide(0)
                value, sure, randomness, chosen = now.values, now.sure, now.randomness, now.actions
            else:
                logits, value = player(tensors.obs)
                log_probs = masked_log_probs(logits, tensors.mask)
                probs = log_probs.exp()
                chosen = torch.multinomial(probs, 1, generator=self.generator).squeeze(1)
                allowed = tensors.mask.sum(1).clamp(min=2).float()
                randomness = -(probs * log_probs.clamp(min=-1e9)).nan_to_num().sum(1) / allowed.log()
                sure = probs.gather(1, chosen[:, None]).squeeze(1)
            for car in mine.nonzero().flatten().tolist():
                if self.held and not bool(decides[car]):
                    figures[car] = self.held[car]
                    continue
                actions[car] = chosen[car]
                figures[car] = [
                    _round(value[car]),
                    _round(sure[car]),
                    _round(randomness[car]),
                    int(chosen[car]),
                ]
        self.held = figures
        decision = [self.frames - 1, *figures]
        tensors.actions.copy_(actions)
        self.envs.step(0)
        self.envs.wait(0)
        for player in rival.players:
            if isinstance(player, selector.Player):
                player.after_step(0)
        new = self.envs.take_capture(0)
        self.frames += len(new) // self.width
        return decision, new

    def _decide_multi(self, player: selector.Player) -> tuple[list[Any], list[float]]:
        """`decide` for a multi-model bot: the selector's value, the played action's probability and its
        model's randomness, the action, and which model drove."""
        decision = player.decide(0)
        figures: list[list[Any]] = [
            [_round(v), _round(p), _round(r), int(a), int(d)]
            for v, p, r, a, d in zip(
                decision.values,
                decision.sure,
                decision.randomness,
                decision.actions,
                decision.drivers,
                strict=True,
            )
        ]
        self.tensors.actions.copy_(decision.actions)
        self.envs.step(0)
        self.envs.wait(0)
        player.after_step(0)
        new = self.envs.take_capture(0)
        self.frames += len(new) // self.width
        return [self.frames - 1 - len(new) // self.width, *figures], new


def record(
    config: NitroConfig,
    state: dict[str, Any],
    seconds: float,
    seed: int,
    fps: int = 60,
    rewards: bool = False,
    moments: bool = False,
    rival: Side | None = None,
    kickoffs: bool = False,
    bot: Path | None = None,
    name: str = "this bot",
) -> Recording:
    """One game of `seconds`, played on the CPU with the policy in `state` (a checkpoint), captured `fps`
    times per second of game time (at most 120, the physics rate). With `rewards`, the recording keeps what
    each reward paid each car in every step; with `moments`, each car's whole moment at every decision (what
    a `snapshots` start holds). Neither changes the game played. With `rival`, another save drives the Orange
    cars; with `kickoffs`, it is a match (`match_games`). With `bot`, an RLBot v5 bot (its bot.toml or folder)
    drives the Orange cars (`nitro watch --vs-bot`)."""
    game = Game(config, state, seed, fps, rewards, rival, kickoffs, bot, name)
    flat = list(game.start)
    decisions = []
    pay: list[np.ndarray] = []
    totals: list[np.ndarray] = []
    ends: list[int] = []
    kept: list[list[list[float]]] = []
    try:
        for _ in range(round(seconds * 120 / game.tick_skip)):
            if moments:
                kept.append(game.moments())
            decision, frames = game.decide()
            decisions.append(decision)
            flat += frames
            if rewards:
                parts, total = game.step_pay()
                pay.append(parts)
                totals.append(total)
                ends.append(game.frames - 1)
    finally:
        game.close()
    frames_array = np.asarray(flat, dtype=np.float32).reshape(-1, game.width)
    timeline = None
    if game.reward_labels is not None:
        timeline = Rewards(
            game.reward_labels,
            ends,
            np.asarray(pay, dtype=np.float32).reshape(len(ends), len(game.reward_labels), game.cars),
            np.asarray(totals, dtype=np.float32).reshape(len(ends), game.cars),
        )
    return Recording(
        frames_array,
        game.pads,
        game.every,
        game.tick_skip,
        decisions,
        game.attention,
        timeline,
        np.asarray(kept, dtype=np.float32).reshape(-1, game.cars, MOMENT) if moments else None,
        game.models,
    )


class Live:
    """A game played without end in real time, as lines for the viewer's feed (`nitro.viewer.feed`):
    `header` is the first line (the page's data), `play` writes a line per decision."""

    def __init__(
        self,
        config: NitroConfig,
        state: dict[str, Any],
        title: str,
        subtitle: str,
        seed: int,
        fps: int = 60,
        short: str = "",
        rival: Side | None = None,
        kickoffs: bool = False,
        names: list[str] | None = None,
        name: str = "this bot",
    ) -> None:
        self.seed, self.fps, self.rival, self.kickoffs = seed, fps, rival, kickoffs
        self.name = name
        self.game = game = Game(config, state, seed, fps, rival=rival, kickoffs=kickoffs, name=name)
        nothing = np.zeros((0, game.width), np.float32)
        empty = Recording(
            nothing, game.pads, game.every, game.tick_skip, [], game.attention, models=game.models
        )
        self.header = feed.header(empty.data(title, subtitle, short, names))

    def play(
        self,
        write: Callable[[str], None],
        stop: threading.Event,
        newer: Callable[[], tuple[NitroConfig, dict[str, Any], str] | None] | None = None,
        check_seconds: float = 20.0,
    ) -> None:
        """Plays until `stop`. With `newer`, asked every `check_seconds`, a newer save (its settings, state
        and title) takes over with a new game, if its games have the same cars and timing."""
        game = self.game

        def newer_game() -> tuple[feed.Playing, str] | None:
            found = newer() if newer is not None else None
            if found is None:
                return None
            config, state, title = found
            other = Game(
                config, state, self.seed, self.fps, rival=self.rival, kickoffs=self.kickoffs, name=self.name
            )
            if (other.width, other.every, other.tick_skip) != (game.width, game.every, game.tick_skip):
                return None  # the page was built for this game's frames
            return other, title

        # One thread is plenty for one arena's decisions, and more would take time from the picture.
        threads = torch.get_num_threads()
        torch.set_num_threads(1)
        try:
            feed.play(
                game,
                write,
                cars=game.cars,
                seconds_per_decision=game.tick_skip / 120,
                stop=stop,
                newer=newer_game if newer is not None else None,
                check_seconds=check_seconds,
            )
        finally:
            torch.set_num_threads(threads)


def attention_targets(labels: list[str], teams: list[int], car: int) -> list[int | str | None]:
    """What each attention place of `car` is: another car's index, "ball", "itself" or "nothing", or None for
    an empty place. The other cars fill their places as the core writes them (nitro_core::obs
    `write_others`): teammates, then opponents, each in car order."""
    mates = [c for c in range(len(teams)) if c != car and teams[c] == teams[car]]
    opponents = [c for c in range(len(teams)) if teams[c] != teams[car]]
    queues = {"teammate": iter(mates), "opponent": iter(opponents)}
    return [next(queues[label], None) if label in queues else label for label in labels]


def _loudest(talk: torch.Tensor) -> list[list[list[float]]]:
    """Per car, for each token after the null token, the other token it listened to most in the last round
    of talk (not itself, not the null token) and how much: [[token, share], ...]."""
    mean = talk.mean(1)  # over the heads: [cars, tokens, tokens]
    tokens = mean.shape[-1]
    others = mean.masked_fill(torch.eye(tokens, dtype=torch.bool), -1.0)
    others[..., 0] = -1.0
    share, token = others.max(-1)
    return [
        [[int(j), round(float(w), 2)] for j, w in zip(js[1:], ws[1:], strict=True)]
        for js, ws in zip(token.tolist(), share.tolist(), strict=True)
    ]


def page(
    recording: Recording,
    title: str,
    subtitle: str = "",
    follow: bool = False,
    arena: str | None = None,
    arena_src: str | None = None,
    run: str | None = None,
    short: str = "",
    names: list[str] | None = None,
) -> str:
    """The viewer's page for `recording`; with `follow`, the page loads itself again at the end of each
    game so it picks up the newest recording (`nitro watch --follow`). `arena` and `arena_src` are
    `nitro.viewer.page`'s: the arena's meshes inside the page, or the address of their script file.
    `run`: the run's name, for the practice command the page offers; `short`: the subtitle in a few words."""
    data = recording.data(title, subtitle, short, names)
    if follow:
        data["follow"] = True
    if run:
        data["run"] = run  # for the practice command the page offers
    return viewer.page(data, arena=arena, arena_src=arena_src)


def _round(value: torch.Tensor) -> float:
    number = float(value)
    return round(number, 3) if math.isfinite(number) else 0.0
