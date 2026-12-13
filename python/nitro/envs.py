"""Simulated games, stepped by the Rust core, read and written through PyTorch CPU tensors."""

from __future__ import annotations

import dataclasses
import json
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

import torch

from nitro import _core
from nitro.build_info import check_core
from nitro.config.rewards import AllOf, Built, Custom, Reward, ZeroSum
from nitro.config.schema import NitroConfig
from nitro.config.state_setters import Replay, Snapshots, StateSetter
from nitro.model import observation_room
from nitro.recordings import replay_files


@dataclass(frozen=True)
class GroupTensors:
    """Everything one group of arenas reads and writes; row i always belongs to the same car."""

    obs: torch.Tensor  # [agents, obs_size] float32: what each car sees now
    mask: torch.Tensor  # [agents, num_actions] bool: actions allowed now
    reward: torch.Tensor  # [agents] float32: reward for the last step
    terminal: torch.Tensor  # [agents] bool: the last step ended the episode with a goal
    truncated: torch.Tensor  # [agents] bool: the episode was cut short; see final_obs
    episode: torch.Tensor  # [agents] int64: episode the observation in obs belongs to
    step: torch.Tensor  # [agents] int32: step number of that observation within its episode
    final_obs: torch.Tensor  # [agents, obs_size] float32: where a truncated episode ended
    actions: torch.Tensor  # [agents] int32: chosen by the caller before each step
    # Lessons from specialist bots: 0, or 1 + the lesson whose learning car this row is now; a lesson game's
    # dummy player -(1 + the lesson). The learning car's row also holds the specialist's view of the game.
    lesson: torch.Tensor  # [agents] int32
    lesson_obs: torch.Tensor  # [agents, lesson_obs_size] float32
    lesson_mask: torch.Tensor  # [agents, lesson_actions] bool

    @classmethod
    def allocate(
        cls,
        agents: int,
        obs_size: int,
        num_actions: int,
        *,
        pin_memory: bool,
        lesson_obs_size: int = 0,
        lesson_actions: int = 0,
    ) -> GroupTensors:
        def empty(*shape: int, dtype: torch.dtype) -> torch.Tensor:
            return torch.zeros(shape, dtype=dtype, pin_memory=pin_memory)

        return cls(
            obs=empty(agents, obs_size, dtype=torch.float32),
            mask=empty(agents, num_actions, dtype=torch.bool),
            reward=empty(agents, dtype=torch.float32),
            terminal=empty(agents, dtype=torch.bool),
            truncated=empty(agents, dtype=torch.bool),
            episode=empty(agents, dtype=torch.int64),
            step=empty(agents, dtype=torch.int32),
            final_obs=empty(agents, obs_size, dtype=torch.float32),
            actions=empty(agents, dtype=torch.int32),
            lesson=empty(agents, dtype=torch.int32),
            lesson_obs=empty(agents, lesson_obs_size, dtype=torch.float32),
            lesson_mask=empty(agents, lesson_actions, dtype=torch.bool),
        )


def tagged(item: Any) -> dict[str, Any]:
    """A reward or a state setter as the core names it: its name and its own settings."""
    if isinstance(item, Replay):
        # The core gets the concrete files; the patterns and the bundled flag are the Python side's.
        return {"name": item.name, "files": replay_files(item), "air_bias": item.air_bias}
    if isinstance(item, Snapshots):
        return {"name": item.name, "file": str(item.file)}
    if isinstance(item, AllOf):
        return {"name": item.name, "parts": [tagged(part) for part in item.parts]}
    if isinstance(item, Built):  # a reward built from blocks: its title and terms, as written
        built = {"name": "built", "title": item.title, "terms": [dict(term) for term in item.terms]}
        if item.vars:
            built["vars"] = [dict(var) for var in item.vars]
        return built
    if isinstance(item, Custom):  # a reward of one's own: its name and its own settings
        return {"name": "custom", "kind": item.name, "settings": dict(item.settings)}
    params = dataclasses.asdict(item)
    del params["weight"]
    for kept_beside in ("zero_sum", "enabled"):
        params.pop(kept_beside, None)
    return params


def core_zero_sum(item: ZeroSum | None) -> dict[str, Any] | None:
    if item is None:
        return None
    return {"team_spirit": item.team_spirit, "opponent_scale": item.opponent_scale}


def core_reward(reward: Reward, *, weight: float | None = None, plain: bool = False) -> dict[str, Any]:
    """A `[[rewards]]` block as the core takes it; `plain`: paid to the car alone, as written (no zero-sum),
    as a lesson's rewards are."""
    return {
        "kind": tagged(reward),
        "weight": reward.weight if weight is None else weight,
        "zero_sum": None if plain else core_zero_sum(reward.zero_sum),
    }


def core_setter(setter: StateSetter) -> dict[str, Any]:
    return {"kind": tagged(setter), "weight": setter.weight}


def core_settings(
    config: NitroConfig,
    views: Sequence[dict[str, Any]] = (),
    lessons: tuple[list[dict[str, Any]], list[float]] | None = None,
) -> str:
    """The JSON the Rust core expects (it re-checks everything). `views`: other bots' views of the games
    (a multi-model bot's models; `nitro.selector.views`). `lessons`: the core's lessons and their state
    setters' weights (`nitro.lessons.core_lessons`); worked out here from `config` when not given."""
    env = config.env
    if lessons is None and config.active_lessons:
        from nitro import lessons as lesson_games  # loads the specialist packages; only runs with lessons

        lessons = lesson_games.core_lessons(config)
    games, weights = lessons or ([], [])
    setters = [core_setter(setter) for setter in config.state_setters] + [
        {"kind": {"name": "lesson", "lesson": k}, "weight": weight} for k, weight in enumerate(weights)
    ]
    return json.dumps(
        {
            "collision_meshes": str(config.paths.collision_meshes),
            "seed": config.run.seed,
            "team_size": env.team_size,
            "opponents": env.opponents,
            "num_arenas": env.num_arenas,
            "groups": env.groups,
            "threads": env.threads,
            "tick_skip": env.tick_skip,
            "action_delay": env.action_delay,
            "observation": env.observation,
            "obs_team_size": observation_room(config),
            **({"ball_prediction": list(env.ball_prediction)} if env.ball_prediction else {}),
            "action_masks": env.action_masks,
            "terminals": dataclasses.asdict(config.terminals),
            "rewards": [core_reward(reward) for reward in config.active_rewards],
            "state_setters": setters,
            # Several game sizes and shuffled car places, sent only when set.
            **({"team_sizes": list(env.team_sizes)} if env.team_sizes else {}),
            **({"team_size_shares": list(env.team_size_shares)} if env.team_size_shares else {}),
            **({"shuffle_slots": True} if env.shuffle_slots else {}),
            **({"views": list(views)} if views else {}),
            **({"lessons": games} if games else {}),
        }
    )


def probe_config(config: NitroConfig, seed: int | None = None) -> NitroConfig:
    """`config` cut down to one arena on one thread, for a shape probe (`nitro eval`) or a single game to
    watch: without lesson games and several game sizes with shuffled car places (the one game is team_size
    a side), which belong to training, not to a look at the bot."""
    env = dataclasses.replace(config.env.one_size(), num_arenas=1, groups=1, threads=1)
    run = config.run if seed is None else dataclasses.replace(config.run, seed=seed)
    return dataclasses.replace(config, env=env, run=run, lessons=())


class EnvPool:
    """All simulated arenas, split into groups that are stepped independently.

    Usage per group: fill `groups[g].actions`, call `step(g)`, do other work, then `wait(g)`; only after
    `wait` may the group's tensors be read or written again. The tensors are pinned when CUDA is
    available, so copies to and from the GPU may be asynchronous (`non_blocking=True`): such copies must
    have finished (synchronise a CUDA event recorded after them) before `step(g)` is called, or the
    workers would overwrite observations still being copied and read actions not yet written.
    """

    def __init__(
        self,
        config: NitroConfig,
        *,
        pin_memory: bool | None = None,
        views: Sequence[dict[str, Any]] = (),
        lessons: tuple[list[dict[str, Any]], list[float]] | None = None,
    ) -> None:
        """`views`, `lessons`: see `core_settings`."""
        if pin_memory is None:
            pin_memory = torch.cuda.is_available()
        check_core()  # an old core with new settings fails in confusing ways
        self._core = _core.EnvPool(core_settings(config, views, lessons))
        self.groups = tuple(
            GroupTensors.allocate(
                self._core.group_agents(group),
                self._core.obs_size,
                self._core.num_actions,
                pin_memory=pin_memory,
                lesson_obs_size=self._core.lesson_obs_size,
                lesson_actions=self._core.lesson_actions,
            )
            for group in range(self._core.num_groups)
        )
        for group, tensors in enumerate(self.groups):
            self._core.attach(group, tensors)
            self._core.observe(group)
        for group in range(self.num_groups):
            self._core.wait(group)
        self.arena_team_sizes: list[int] = self._core.arena_team_sizes  # each arena's size

    @property
    def num_groups(self) -> int:
        return self._core.num_groups

    @property
    def num_workers(self) -> int:
        return self._core.num_workers

    @property
    def obs_layout(self) -> _core.ObsLayout:
        return self._core.obs_layout

    @property
    def reward_labels(self) -> list[str]:
        return self._core.reward_labels

    def step(self, group: int) -> None:
        """Starts one step of `group` using `groups[group].actions`; returns immediately."""
        self._core.step(group)

    def wait(self, group: int) -> None:
        """Blocks until `group` has finished its step."""
        self._core.wait(group)

    def game_states(self, group: int, arenas: int) -> torch.Tensor:
        """`group`'s `arenas` arenas' whole game states, one row each (the layout of the core's
        `Env::write_state`; arenas of one game size), for checks made outside the core. Call between steps."""
        values = torch.tensor(self._core.game_states(group), dtype=torch.float32)
        return values.reshape(arenas, -1)

    def card_start(self, group: int) -> tuple[int, int]:
        """The addresses of a C function and its argument that start one step of `group` as `step` does,
        for a CUDA host node to call (`env.card_starts_games`). Keep this pool alive while anything may
        call it; wait for the card before `wait`ing for the group."""
        return self._core.card_start(group)

    def view_size(self, view: int) -> int:
        """Numbers in view `view`'s observation (the pool's `views`)."""
        return self._core.view_size(view)

    def views_into(self, group: int, view: int, obs: torch.Tensor, mask: torch.Tensor) -> None:
        """Every car of `group` as view `view` sees it now, into `obs` ([agents, view_size] float32) and
        `mask` ([agents, num_actions] bool), contiguous CPU tensors. Call between steps."""
        self._core.views_into(group, view, obs, mask)

    def goals_into(self, group: int, out: torch.Tensor) -> None:
        """Per car of `group`, how its last step ended for its team (1 scored, -1 conceded, 0 no goal), into
        `out` (int8 [agents], contiguous on the CPU). Call between steps."""
        self._core.goals_into(group, out)

    def take_stats(self) -> _core.EnvStats:
        """Reward and timing totals since the previous call."""
        return self._core.take_stats()

    def set_counted(self, arena: int, counted: list[bool]) -> None:
        """Which of `arena`'s cars (Blue, Orange, Blue, Orange...) count in `take_stats`; self-play leaves
        its frozen opponents out so the logged rewards are the learner's alone."""
        self._core.set_counted(arena, counted)

    def attach_outside(
        self,
        arena: int,
        bots: _core.OutsideBots,
        slots: list[int],
        bot_name: str,
        answer_ms: int,
        start_s: int,
        ticks_per_packet: int,
    ) -> None:
        """Gives `arena`'s Orange cars to the RLBot bot programs `slots` of `bots` (`nitro.outside`); the
        actions chosen for them are ignored from the next step. Call again after every rebuild."""
        self._core.attach_outside(arena, bots, slots, bot_name, answer_ms, start_s, ticks_per_packet)

    def set_scripted(self, arena: int, team: int, script: str | None) -> None:
        """Gives `arena`'s cars of `team` (0 Blue, 1 Orange) to a scripted benchmark opponent
        (`nitro.gauntlet`), or back to the policy with None; the actions chosen for them are ignored."""
        self._core.set_scripted(arena, team, script)

    @property
    def num_actions(self) -> int:
        return self._core.num_actions

    @property
    def lesson_stages(self) -> list[int]:
        """Number of stages of each lesson."""
        return self._core.lesson_stages()

    def set_lesson_stage(self, lesson: int, stage: int) -> None:
        """The stage new games of `lesson` start at (0 = closest to the move); call between steps."""
        self._core.set_lesson_stage(lesson, stage)

    def set_setter_scale(self, index: int, scale: float) -> None:
        """A factor on state setter `index`'s weight (lesson setters follow the settings' own)."""
        self._core.set_setter_scale(index, scale)

    def lesson_moments(self, group: int) -> list[tuple[int, int, list[float]]]:
        """Each lesson game of `group` now: (episode, step, the 41 numbers of a snapshot)."""
        return self._core.lesson_moments(group)

    def frame(self, arena: int) -> list[float]:
        """Arena `arena`'s current state for viewing (layout: `_core.EnvPool.frame`)."""
        return self._core.frame(arena)

    def start_capture(self, arena: int, every_ticks: int) -> list[list[float]]:
        """Starts writing viewer frames for `arena` every `every_ticks` ticks; returns the boost pads
        as [x, y, z, big]. Frame layout: `nitro_core::capture`."""
        return self._core.start_capture(arena, every_ticks)

    def take_capture(self, arena: int) -> list[float]:
        """The viewer frames `arena` wrote since the last call, flat."""
        return self._core.take_capture(arena)

    def moments(self, arena: int) -> list[list[float]]:
        """Every car's moment in `arena` now, in car order: the 41 numbers of a `snapshots` start
        (`nitro_core::snapshots::COLUMNS`), as Blue sees the field."""
        return self._core.moments(arena)

    def keep_reward_parts(self, arena: int, on: bool = True) -> None:
        """Keeps what each reward pays each car of `arena` in every step (`reward_parts`), or stops."""
        self._core.keep_reward_parts(arena, on)

    def reward_parts(self, arena: int) -> list[float]:
        """What each reward paid each car of `arena` in its last step, after zero-sum and weight, flat
        `[reward * cars + car]` (rewards in `reward_labels` order); each car's add up, in order, to its
        reward. Empty unless kept."""
        return self._core.reward_parts(arena)
