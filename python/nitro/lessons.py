"""Lessons from specialist bots (`[[lessons]]` in a settings file).

A specialist is a small NitroLearn bot trained for one move, packaged (`nitro.specialist`). A share of the
learning bot's games are its lesson games: they start from the specialist's starts and are given to one of
the bot's Blue cars, the learning car (the core: `nitro_core::lessons`). In them the learning car is paid
the package's recommended rewards on top of the bot's own, and its choices are pulled toward the
specialist's (a KL divergence in the learning loss, `Learner`). The coach here follows how often the bot
does the move: the pull fades as the bot's success rate nears its target (a fraction of the specialist's
own rate from that stage, measured by the check), and once the target is reached over enough games the
lesson moves one stage further back from the move. After the last stage the lesson graduates and its games
become rarer.

The check (`check`) plays the specialist from every stage of its package inside NitroLearn, measures its
success rate from each, records its successful attempts from the first stage and makes the automatic
stages from them: starts a moment before the move was done, closer than any stage of the package.
"""

from __future__ import annotations

import collections
import contextlib
import dataclasses
import json
import logging
import math
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import torch

from nitro import __version__, specialist
from nitro.config.schema import LessonConfig, NitroConfig
from nitro.config.state_setters import Kickoff
from nitro.envs import EnvPool, GroupTensors, core_reward, core_setter
from nitro.model import ActorCritic, observation_room
from nitro.ppo import masked_log_probs
from nitro.runs import numbered
from nitro.specialist import Package, PackageError

log = logging.getLogger("nitro")

# An automatic stage the specialist itself passes less often than this is left out: the success reward
# probably needs the move from its beginning.
AUTO_MIN_RATE = 0.1


def packages(config: NitroConfig) -> list[Package]:
    """The checked packages of `config`'s lessons; raises PackageError when one cannot teach."""
    found = []
    for lesson in config.active_lessons:
        package = specialist.load(lesson.specialist)
        if package.check is None:
            again = " again: its files changed since" if specialist.has_stale_check(package) else ""
            raise PackageError(
                f"lesson '{lesson.specialist}': the specialist must be checked{again} before it can teach "
                f"(specialist '{package.name}': press Check this specialist on the Lessons tab, or "
                f"nitro specialist check {package.name})"
            )
        if package.settings.env.team_size > config.env.team_size or (
            package.settings.env.opponents and not config.env.opponents
        ):
            raise PackageError(
                f"lesson '{lesson.specialist}': the specialist played {package.settings.env.team_size} a side"
                f"{' with opponents' if package.settings.env.opponents else ''}; this bot's games are smaller"
            )
        found.append(package)
    return found


def core_lesson(
    package: Package,
    lesson: LessonConfig,
    stages: Sequence[specialist.Stage] | None = None,
    stage: int = 0,
    share_scale: float = 1.0,
) -> dict[str, Any]:
    """The lesson as the core takes it (`nitro_core::lessons::LessonConfig`); its games start at `stage`,
    with `share_scale` times its share (the coach's, so a rebuild of the games carries on where it was)."""
    env = package.settings.env
    success = package.success
    assert success.reward is not None
    return {
        "name": package.name,
        "observation": env.observation,
        "obs_team_size": observation_room(package.settings),
        # Its own ball prediction at its own tick skip, only when it has one.
        **(
            {"ball_prediction": list(env.ball_prediction), "tick_skip": env.tick_skip}
            if env.ball_prediction
            else {}
        ),
        "team_size": env.team_size,
        "opponents": env.opponents,
        "action_masks": env.action_masks,
        "rewards": [
            core_reward(reward, weight=reward.weight * lesson.reward_weight, plain=True)
            for reward in package.rewards
        ]
        if lesson.reward_weight > 0
        else [],
        "success": core_reward(success.reward, weight=1.0, plain=True),
        "min_pay": success.min_pay,
        "max_seconds": success.max_seconds,
        "stages": [core_stage(each) for each in (stages or package.lesson_stages(lesson.auto_stages))],
        "stage": stage,
        "share_scale": share_scale,
        "dummy_players": lesson.dummy_players,
        "terminals": dataclasses.asdict(package.settings.terminals) if lesson.specialist_endings else None,
    }


def core_stage(stage: specialist.Stage) -> dict[str, Any]:
    """A stage as the core takes it (`nitro_core::lessons::StageConfig`)."""
    if stage.snapshots is None:
        return {"setters": [core_setter(setter) for setter in stage.setters]}
    return {
        "snapshots": str(stage.snapshots),
        "area": list(stage.area) if stage.area else None,
        "nudge": stage.nudge,
        "within": list(stage.within) if stage.within else None,
    }


def core_lessons(
    config: NitroConfig, found: Sequence[Package] = (), coach: LessonCoach | None = None
) -> tuple[list[dict[str, Any]], list[float]]:
    """`config`'s lessons for the core and the weights of their state setters: lesson `k` gets
    `share_k` of all games. `found`: its packages, when already loaded; `coach`: where each lesson
    stands (from stage 1 at full share without one)."""
    lessons = config.active_lessons
    found = found or packages(config)
    total = sum(setter.weight for setter in config.state_setters)
    rest = 1.0 - sum(lesson.share for lesson in lessons)
    weights = [lesson.share / rest * total for lesson in lessons]
    games = [
        core_lesson(
            package,
            lesson,
            stage=coach.progress[k].stage if coach else 0,
            share_scale=coach.setter_scale(k) if coach else 1.0,
        )
        for k, (package, lesson) in enumerate(zip(found, lessons, strict=True))
    ]
    return games, weights


def setter_index(config: NitroConfig, lesson: int) -> int:
    """Where lesson `lesson`'s state setter is among the core's setters (after the settings' own)."""
    return len(config.state_setters) + lesson


def labels(config: NitroConfig) -> list[str]:
    """One metrics label per lesson: its specialist's name."""
    return numbered([Path(lesson.specialist).name for lesson in config.active_lessons])


def tick_skip_notes(config: NitroConfig, found: Sequence[Package]) -> list[str]:
    skips = [
        f"Lesson '{p.name}': the specialist plays at tick skip {p.tick_skip} and this bot at "
        f"{config.env.tick_skip}. It can teach, but a specialist with the bot's own tick skip teaches best."
        for p in found
        if p.tick_skip != config.env.tick_skip
    ]
    delays = [
        f"Lesson '{p.name}': the specialist learned with action delay {p.settings.env.action_delay} and "
        f"this bot uses {config.env.action_delay}, so in its lessons it acts at the bot's delay. It can "
        "teach; one trained at the bot's own delay teaches best."
        for p in found
        if p.tick_skip == config.env.tick_skip and p.settings.env.action_delay != config.env.action_delay
    ]
    return skips + delays


# Training: what the learner gets.


@dataclass(frozen=True)
class LessonTargets:
    """The specialists' choices for every lesson row of a rollout, on the learner's device."""

    step: torch.Tensor  # [n] int64: rollout step
    agent: torch.Tensor  # [n] int64: rollout agent (row)
    lesson: torch.Tensor  # [n] int64
    log_probs: torch.Tensor  # [n, actions] float32: the specialist's, -inf where it or the bot may not choose
    pulls: torch.Tensor  # [lessons] float32: the pull now, per lesson
    # [lessons] float32: per lesson, the most its copying may move the networks in a step, as a multiple of
    # the bot's own learning (lesson pull_cap); None: no cap.
    caps: torch.Tensor | None = None
    # The rollout step and agent of every row a lesson game's dummy player drove: the action recorded
    # there was not taken, so the learner leaves those rows out. None: none.
    dummy_step: torch.Tensor | None = None
    dummy_agent: torch.Tensor | None = None
    # [lessons] bool: per lesson, its rows' advantages are standardised among themselves (lesson
    # scale_apart). None: with all the others.
    apart: torch.Tensor | None = None


class _Column:
    """One recorded column: its rows one after another in a buffer that grows as needed and is kept for later
    rollouts."""

    def __init__(self, dtype: torch.dtype) -> None:
        self.dtype = dtype
        self.used = 0
        self.tensor = torch.empty(0, dtype=dtype)
        self.array: np.ndarray = self.tensor.numpy()

    def extend(self, rows: int, width: tuple[int, ...] = ()) -> np.ndarray:
        """Room for `rows` more rows, to be written: the buffer grows (keeping what it holds) if needed."""
        start, self.used = self.used, self.used + rows
        if self.used > self.tensor.shape[0] or tuple(self.tensor.shape[1:]) != width:
            assert start == 0 or tuple(self.tensor.shape[1:]) == width, "a column's width is fixed"
            size = max(self.used, 2 * self.tensor.shape[0], 1024)
            grown = torch.empty((size, *width), dtype=self.dtype)
            if start > 0:
                grown.numpy()[:start] = self.array[:start]
            self.tensor, self.array = grown, grown.numpy()
        return self.array[start : self.used]

    @property
    def kept(self) -> np.ndarray:
        return self.array[: self.used]

    def sent(self, device: torch.device) -> torch.Tensor:
        """The rows on `device` (a copy of their own: the buffer is written again)."""
        return self.tensor[: self.used].to(device, copy=True)


class _Rows:
    """The rows of lesson games recorded over one rollout."""

    def __init__(self) -> None:
        self.steps = _Column(torch.int64)
        self.agents = _Column(torch.int64)
        self.lessons = _Column(torch.int64)  # from 0
        self.obs = _Column(torch.float32)
        self.masks = _Column(torch.bool)
        self.dummy_steps = _Column(torch.int64)
        self.dummy_agents = _Column(torch.int64)

    def reset(self) -> None:
        for column in (
            self.steps,
            self.agents,
            self.lessons,
            self.obs,
            self.masks,
            self.dummy_steps,
            self.dummy_agents,
        ):
            column.used = 0


class Teachers:
    """The lessons' specialists, frozen on the learner's device, and the rows of lesson games the trainer
    records while it collects."""

    def __init__(
        self,
        found: Sequence[Package],
        pulls: Sequence[float],
        device: torch.device,
        fp16: bool,
        caps: Sequence[float] | None = None,
        apart: Sequence[bool] | None = None,
    ) -> None:
        self.networks: list[ActorCritic] = [specialist.teacher(p, device) for p in found]
        self.obs_sizes = [p.obs_size for p in found]
        self.device = device
        self.fp16 = fp16
        self.pulls = list(pulls)  # set by the coach every iteration
        self.caps = None if caps is None else list(caps)
        self.apart = None if apart is None or not any(apart) else list(apart)
        self.rows = _Rows()

    def _logits(self, k: int, obs: torch.Tensor) -> torch.Tensor:
        with torch.autocast(self.device.type, dtype=torch.float16, enabled=self.fp16):
            return self.networks[k].logits(obs)

    def start(self) -> None:
        self.rows.reset()

    def record(self, t: int, offset: int, tensors: GroupTensors) -> None:
        """Keeps the lesson rows of one group's observation at rollout step `t` (before they are overwritten
        by its next step)."""
        rows = self.rows
        lesson = tensors.lesson.numpy()
        dummies = np.flatnonzero(lesson < 0)  # a dummy player's rows
        if dummies.size > 0:
            rows.dummy_steps.extend(dummies.size)[:] = t
            rows.dummy_agents.extend(dummies.size)[:] = dummies + offset
        local = np.flatnonzero(lesson > 0)
        if local.size == 0:
            return
        rows.steps.extend(local.size)[:] = t
        rows.agents.extend(local.size)[:] = local + offset
        rows.lessons.extend(local.size)[:] = lesson[local] - 1
        for column, group in ((rows.obs, tensors.lesson_obs), (rows.masks, tensors.lesson_mask)):
            values = group.numpy()
            np.take(values, local, axis=0, out=column.extend(local.size, values.shape[1:]), mode="clip")

    def _constant(self, values: list[Any] | None, dtype: torch.dtype) -> torch.Tensor | None:
        return None if values is None else torch.tensor(values, dtype=dtype, device=self.device)

    @torch.no_grad()
    def targets(self, student_mask: torch.Tensor) -> LessonTargets | None:
        """The specialists' choices for the recorded rows; `student_mask` is the rollout's [steps, agents,
        actions] mask: the specialist's choice is kept to what the bot may choose too. None without any
        rows."""
        rows = self.rows
        if not rows.steps.used and not rows.dummy_steps.used:
            return None
        device = self.device
        dummy_step = rows.dummy_steps.sent(device) if rows.dummy_steps.used else None
        dummy_agent = rows.dummy_agents.sent(device) if rows.dummy_agents.used else None
        caps = self._constant(self.caps, torch.float32)
        apart = self._constant(self.apart, torch.bool)
        pulls = torch.tensor(self.pulls, dtype=torch.float32, device=device)
        actions = student_mask.shape[-1]
        if not rows.steps.used:
            empty = torch.zeros(0, dtype=torch.int64, device=device)
            log_probs = torch.zeros(0, actions, device=device)
            return LessonTargets(empty, empty, empty, log_probs, pulls, caps, dummy_step, dummy_agent, apart)
        step, agent, lesson, masks, obs = (
            column.sent(device) for column in (rows.steps, rows.agents, rows.lessons, rows.masks, rows.obs)
        )
        allowed = masks & student_mask[step, agent]
        shared = allowed.any(1)
        if not bool(shared.all()):  # rows where the bot and the specialist share no action
            step, agent, lesson, obs, allowed = (t[shared] for t in (step, agent, lesson, obs, allowed))
        log_probs = torch.full(allowed.shape, -math.inf, device=device)
        for k in range(len(self.networks)):
            mine = torch.nonzero(lesson == k).squeeze(1)
            if mine.numel() == 0:
                continue
            logits = self._logits(k, obs.index_select(0, mine)[:, : self.obs_sizes[k]])
            log_probs[mine] = masked_log_probs(logits.float(), allowed.index_select(0, mine))
        return LessonTargets(step, agent, lesson, log_probs, pulls, caps, dummy_step, dummy_agent, apart)


# The coach.

# Per lesson from a specialist: its stage (1 = the closest to the move), the bot's success rate in its latest
# games there, the target that passes it, the pull toward copying now, the lesson games that ended this
# iteration, how far the bot's choices are from the specialist's in them (KL) and the factor the copying was
# scaled by to stay within the lesson's pull_cap (1 = not scaled).
COLUMNS = ("stage", "success", "target", "pull", "games", "copy_kl", "pull_scale")


@dataclass
class _Progress:
    stage: int = 0
    recent: collections.deque[bool] = field(default_factory=collections.deque)
    games: int = 0  # at this stage
    graduated: bool = False
    passed: list[dict[str, Any]] = field(default_factory=list)  # when each stage was passed
    # A lesson that stops gaining: when this stage started (or this run first saw it), the best success rate
    # at it so far and when, and when it was last called stuck.
    since: int | None = None
    best: float = 0.0
    best_at: int | None = None
    warned_at: int | None = None


# A stage whose success rate has not risen by STALL_GAIN for STALL_STEPS agent steps is called stuck.
STALL_STEPS = 500_000_000
STALL_GAIN = 0.05


class LessonCoach:
    """Follows each lesson's success rate and moves its stages, its pull and its share."""

    def __init__(
        self, config: NitroConfig, found: Sequence[Package], state: dict[str, Any] | None = None
    ) -> None:
        self.config = config
        self.lessons = config.active_lessons
        self.packages = list(found)
        self.labels = labels(config)
        self.stage_names = [
            [stage.name for stage in p.lesson_stages(lesson.auto_stages)]
            for p, lesson in zip(self.packages, self.lessons, strict=True)
        ]
        self.rates = [
            p.stage_rates(lesson.auto_stages) for p, lesson in zip(self.packages, self.lessons, strict=True)
        ]
        self.progress = [
            _Progress(recent=collections.deque(maxlen=lesson.min_games)) for lesson in self.lessons
        ]
        self.games_now = [0] * len(self.lessons)
        self.copy_kl: list[float] = [math.nan] * len(self.lessons)
        self.copy_scale: list[float] = [math.nan] * len(self.lessons)
        self.notices: list[str] = []
        if state:
            self._load(state)

    def _load(self, state: dict[str, Any]) -> None:
        for k, (package, lesson) in enumerate(zip(self.packages, self.lessons, strict=True)):
            saved = state.get(package.name)
            if saved is None:
                continue
            if saved.get("fingerprint") != package.fingerprint or saved.get("stages") != self.stage_names[k]:
                log.warning(
                    "Lesson '%s': the package changed since the save (other files or stages); its lesson "
                    "starts again at stage 1.",
                    package.name,
                )
                continue
            progress = self.progress[k]
            progress.stage = min(int(saved["stage"]), len(self.stage_names[k]) - 1)
            progress.recent.extend(bool(x) for x in saved["recent"][-lesson.min_games :])
            progress.games = int(saved["games"])
            progress.graduated = bool(saved["graduated"])
            progress.passed = list(saved.get("passed", []))
            progress.since = saved.get("since")
            progress.best = float(saved.get("best", 0.0))
            progress.best_at = saved.get("best_at")
            progress.warned_at = saved.get("warned_at")

    def state_dict(self) -> dict[str, Any]:
        return {
            package.name: {
                "fingerprint": package.fingerprint,
                "stages": self.stage_names[k],
                "stage": progress.stage,
                "recent": [int(x) for x in progress.recent],
                "games": progress.games,
                "graduated": progress.graduated,
                "passed": progress.passed,
                "since": progress.since,
                "best": progress.best,
                "best_at": progress.best_at,
                "warned_at": progress.warned_at,
            }
            for k, (package, progress) in enumerate(zip(self.packages, self.progress, strict=True))
        }

    def rate(self, k: int) -> float:
        recent = self.progress[k].recent
        return sum(recent) / len(recent) if recent else 0.0

    def target(self, k: int) -> float:
        """The success rate that passes the current stage, never above 100% (graduate_at may be above 1)."""
        return min(1.0, self.lessons[k].graduate_at * self.rates[k][self.progress[k].stage])

    def pull(self, k: int) -> float:
        """The pull toward the specialist now: full while the bot never does the move, fading as it gets
        closer to the target but never below pull_floor of it until the target is reached, then 0; once
        graduated, no floor (it is there to pass stages). The rate it fades with counts at least a quarter of
        min_games games, so a few lucky games right after a stage was passed do not switch the copying off."""
        target = self.target(k)
        if target <= 0:
            return 0.0
        lesson = self.lessons[k]
        recent = self.progress[k].recent
        rate = sum(recent) / max(len(recent), lesson.min_games // 4, 1)
        if rate >= target:
            return 0.0
        floor = 0.0 if self.progress[k].graduated else lesson.pull_floor
        return lesson.pull * max(floor, 1.0 - rate / target)

    def pulls(self) -> list[float]:
        return [self.pull(k) for k in range(len(self.lessons))]

    def setter_scale(self, k: int) -> float:
        return self.lessons[k].after_graduating if self.progress[k].graduated else 1.0

    def update(self, records: Sequence[Any], agent_steps: int) -> None:
        """Takes the lesson games that ended (`EnvStats.lessons`); moves stages as earned."""
        self.games_now = [0] * len(self.lessons)
        for record in records:
            k = int(record.lesson)
            progress = self.progress[k]
            self.games_now[k] += 1
            if int(record.stage) != progress.stage:
                continue  # started before the stage moved
            progress.recent.append(not math.isnan(record.success_seconds))
            progress.games += 1
        for k, (lesson, progress) in enumerate(zip(self.lessons, self.progress, strict=True)):
            if progress.since is None:
                progress.since = agent_steps
            if progress.games < lesson.min_games or len(progress.recent) < lesson.min_games:
                continue
            if progress.graduated:
                self._watch_relapse(k, agent_steps)
                continue
            if self.rate(k) < self.target(k):
                self._watch_stall(k, agent_steps)
                continue
            names = self.stage_names[k]
            last = len(names) - 1
            progress.passed.append(
                {
                    "stage": progress.stage,
                    "agent_steps": agent_steps,
                    "rate": self.rate(k),
                    "games": progress.games,
                }
            )
            label = self.packages[k].title
            progress.since, progress.best, progress.best_at, progress.warned_at = agent_steps, 0.0, None, None
            if progress.stage < last:
                progress.stage += 1
                progress.recent.clear()
                progress.games = 0
                self.notices.append(
                    f"Lesson '{label}': passed stage {progress.stage} of {len(names)} "
                    f"({names[progress.stage - 1]}); now stage {progress.stage + 1} "
                    f"({names[progress.stage]})."
                )
            else:
                progress.graduated = True
                self.notices.append(
                    f"Lesson '{label}': passed the last stage and graduated; its games are now "
                    f"{lesson.after_graduating:g} of their share."
                )

    def _watch_relapse(self, k: int, agent_steps: int) -> None:
        """Opens a graduated lesson again once the bot has lost the move (lesson reopen_below): its success
        in the lesson games that go on after graduating fell under that fraction of the target."""
        lesson, progress = self.lessons[k], self.progress[k]
        rate = self.rate(k)
        if lesson.reopen_below <= 0 or rate >= lesson.reopen_below * self.target(k):
            return
        progress.graduated = False
        progress.recent.clear()
        progress.games = 0
        progress.since, progress.best, progress.best_at, progress.warned_at = agent_steps, 0.0, None, None
        self.notices.append(
            f"Lesson '{self.packages[k].title}': after graduating, its success fell to {rate:.0%} "
            f"(under {lesson.reopen_below:g} of the {self.target(k):.0%} target): the bot is losing the "
            "move, so the lesson is open again (full share and pull) until it passes the last stage again."
        )

    def _watch_stall(self, k: int, agent_steps: int) -> None:
        """Tells when a stage's success rate has stopped rising for STALL_STEPS agent steps, so a lesson that
        sits at one stage for billions of steps does not go unnoticed."""
        progress, lesson = self.progress[k], self.lessons[k]
        if progress.graduated or progress.since is None:
            return
        rate = self.rate(k)
        if progress.best_at is None or rate >= progress.best + STALL_GAIN:
            progress.best, progress.best_at = rate, agent_steps
        flat_since = max(progress.since, progress.best_at)
        if agent_steps - flat_since < STALL_STEPS:
            return
        if progress.warned_at is not None and agent_steps - progress.warned_at < STALL_STEPS:
            return
        progress.warned_at = agent_steps
        stuck = (agent_steps - progress.since) / 1e6
        self.notices.append(
            f"Lesson '{self.packages[k].title}': stage {progress.stage + 1} of {len(self.stage_names[k])} "
            f"has not passed in {stuck:,.0f}M agent steps (success {rate:.0%}, target "
            f"{self.target(k):.0%}, no real gain for {(agent_steps - flat_since) / 1e6:,.0f}M). The bot "
            "may not be learning the move from this lesson. Ways to help: give the lesson more games "
            f"(share {lesson.share:g}), a stronger pull (pull {lesson.pull:g}), or check the specialist "
            "itself on the Lessons tab."
        )

    def apply(self, envs: EnvPool) -> None:
        """Puts the current stages and shares into the games (after every rebuild too)."""
        for k in range(len(self.lessons)):
            envs.set_lesson_stage(k, self.progress[k].stage)
            envs.set_setter_scale(setter_index(self.config, k), self.setter_scale(k))

    def column_names(self) -> list[str]:
        """The metrics columns `columns` fills."""
        return [f"lesson_{label}_{name}" for label in self.labels for name in COLUMNS]

    def columns(self) -> dict[str, Any]:
        row: dict[str, Any] = {}
        for k, label in enumerate(self.labels):
            row |= {
                f"lesson_{label}_stage": self.progress[k].stage + 1,
                f"lesson_{label}_success": self.rate(k) if self.progress[k].recent else "",
                f"lesson_{label}_target": self.target(k),
                f"lesson_{label}_pull": self.pull(k),
                f"lesson_{label}_games": self.games_now[k],
                f"lesson_{label}_copy_kl": self.copy_kl[k] if math.isfinite(self.copy_kl[k]) else "",
                f"lesson_{label}_pull_scale": self.copy_scale[k] if math.isfinite(self.copy_scale[k]) else "",
            }
        return row

    def report(self, agent_steps: int) -> dict[str, Any]:
        """Where every lesson stands, for the dashboard (the run folder's lesson_progress.json)."""
        out = []
        for k, (package, lesson, progress) in enumerate(
            zip(self.packages, self.lessons, self.progress, strict=True)
        ):
            out.append(
                {
                    "name": package.name,
                    "title": package.title,
                    "tick_skip": package.tick_skip,
                    "stage": progress.stage,
                    "stages": [
                        {"name": name, "specialist_rate": rate, "target": min(1.0, lesson.graduate_at * rate)}
                        for name, rate in zip(self.stage_names[k], self.rates[k], strict=True)
                    ],
                    "success": self.rate(k),
                    "games_at_stage": progress.games,
                    "min_games": lesson.min_games,
                    "pull": self.pull(k),
                    "pull_full": lesson.pull,
                    "graduated": progress.graduated,
                    "passed": progress.passed,
                    "copy_kl": self.copy_kl[k] if math.isfinite(self.copy_kl[k]) else None,
                    "copy_kl_is_kl": True,
                }
            )
        return {"agent_steps": agent_steps, "updated": time.time(), "lessons": out}


def write_progress(folder: Path, report: dict[str, Any]) -> bool:
    """Writes the run's lesson_progress.json whole; says whether it did. Windows refuses the swap while the
    dashboard is reading the file; that update is skipped (the next iteration writes it again), never the run
    stopped."""
    path = folder / specialist.PROGRESS
    partial = path.with_suffix(".json.partial")
    with contextlib.suppress(OSError):
        partial.write_text(json.dumps(report), encoding="utf-8")
        partial.replace(path)
        return True
    return False


# The check.


def check_config(package: Package, arenas: int, seed: int, meshes: Path) -> NitroConfig:
    """The specialist's own game in `arenas` arenas as one group, every game a lesson game (its setters
    keep weight 0 beside the lesson's); this NitroLearn's collision meshes."""
    settings = package.settings
    env = dataclasses.replace(
        settings.env.one_size(),
        num_arenas=arenas,
        groups=1,
        pipelined_inference=False,
    )
    return dataclasses.replace(
        settings,
        env=env,
        run=dataclasses.replace(settings.run, seed=seed),
        paths=dataclasses.replace(settings.paths, collision_meshes=meshes),
        state_setters=(Kickoff(weight=0.0),),
        lessons=(),
    )


@dataclass
class _StageResult:
    games: int = 0
    successes: int = 0
    seconds: list[float] = field(default_factory=list)

    @property
    def rate(self) -> float:
        return self.successes / self.games if self.games else 0.0


@torch.no_grad()
def _play(
    package: Package,
    stages: Sequence[specialist.Stage],
    games: int,
    *,
    arenas: int,
    seed: int,
    meshes: Path,
    device: torch.device,
    record_first: bool,
    progress: Callable[[str], None],
) -> tuple[list[_StageResult], list[tuple[int, float, list[float]]]]:
    """The specialist plays `games` lesson games from each of `stages`; with `record_first`, the moments
    of its successful attempts from the first stage are kept: (attempt, seconds to success, moment)."""
    config = check_config(package, arenas, seed, meshes)
    # The specialist's own game, as it trained (no dummy players; its own endings are the game's), so a check
    # means what it always did.
    lesson = LessonConfig(
        specialist=package.name, reward_weight=0.0, dummy_players=False, specialist_endings=False
    )
    envs = EnvPool(config, pin_memory=False, lessons=([core_lesson(package, lesson, stages)], [1.0]))
    network = specialist.teacher(package, device)
    tensors = envs.groups[0]
    results = [_StageResult() for _ in stages]
    attempts: list[tuple[int, float, list[float]]] = []
    playing: dict[int, list[tuple[int, list[float]]]] = {}
    seconds_per_step = package.tick_skip / 120
    generator = torch.Generator(device=device).manual_seed(seed)
    attempt = 0
    for number, stage in enumerate(stages):
        progress(f"stage {number + 1} of {len(stages)}: {stage.name}")
        envs.set_lesson_stage(0, number)
        result = results[number]
        recording = record_first and number == 0
        # Enough steps for every game to run to its time limit three times over.
        limit = 3 * games * math.ceil(package.success.max_seconds / seconds_per_step) // arenas + 200
        if recording:  # the moments the first games start from
            for episode, at, values in envs.lesson_moments(0):
                playing.setdefault(episode, []).append((at, values))
        for step in range(limit):
            logits = network.logits(tensors.obs.to(device))
            probs = masked_log_probs(logits, tensors.mask.to(device)).exp()
            tensors.actions.copy_(torch.multinomial(probs, 1, generator=generator).squeeze(1).cpu())
            envs.step(0)
            envs.wait(0)
            if recording:
                for episode, at, values in envs.lesson_moments(0):
                    playing.setdefault(episode, []).append((at, values))
            if step % 4 and step != limit - 1:
                continue
            for record in envs.take_stats().lessons:
                moments = playing.pop(record.episode, [])
                if record.stage != number:
                    continue
                result.games += 1
                if math.isnan(record.success_seconds):
                    continue
                result.successes += 1
                result.seconds.append(record.success_seconds)
                if recording:
                    attempt += 1
                    attempts += [
                        (attempt, record.success_seconds - at * seconds_per_step, values)
                        for at, values in moments
                        if record.success_seconds - at * seconds_per_step > 0
                    ]
            if result.games >= games:
                break
        playing.clear()
    return results, attempts


def write_attempts(path: Path, attempts: Sequence[tuple[int, float, list[float]]]) -> None:
    from nitro import _core

    path.parent.mkdir(parents=True, exist_ok=True)
    lines = [",".join(["attempt", "seconds_to_success", *_core.SNAPSHOT_COLUMNS])]
    lines += [
        ",".join([str(number), f"{seconds:.4f}", *(f"{v:.6g}" for v in values)])
        for number, seconds, values in attempts
    ]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def check(
    package: Package,
    *,
    games: int = 200,
    arenas: int = 64,
    seed: int = 0,
    meshes: Path | None = None,
    device: torch.device | None = None,
    progress: Callable[[str], None] = lambda _: None,
) -> dict[str, Any]:
    """Checks `package` inside NitroLearn and writes its check.json (see the module's description);
    returns what it wrote."""
    meshes = meshes or specialist.ROOT / "collision_meshes"
    device = device or torch.device("cpu")
    specialist.teacher(package, device)  # refuses a policy that does not fit, before any game
    own, attempts = _play(
        package, package.stages, games, arenas=arenas, seed=seed, meshes=meshes, device=device,
        record_first=True, progress=progress,
    )  # fmt: skip
    notes = []
    if own[0].successes == 0:
        notes.append(
            f"The specialist did the move in none of {own[0].games} games from its first stage: check the "
            "success reward and min_pay, and that the first stage starts close to the move."
        )
    write_attempts(package.folder / specialist.ATTEMPTS, attempts)
    windows = [(lo, hi, sum(1 for _, s, _ in attempts if lo <= s < hi)) for lo, hi in specialist.AUTO_WINDOWS]
    candidates = [
        specialist.auto_stage(
            package,
            f"The last {hi:g} s before the move" if lo == 0 else f"{lo:g} to {hi:g} s before the move",
            (lo, hi),
        )
        for lo, hi, count in windows
        if count >= specialist.AUTO_MIN_MOMENTS
    ]
    auto_results = (
        _play(
            package, candidates, games, arenas=arenas, seed=seed + 1, meshes=meshes, device=device,
            record_first=False, progress=lambda text: progress(f"automatic {text}"),
        )[0]
        if candidates
        else []
    )  # fmt: skip
    auto = []
    for stage, result in zip(candidates, auto_results, strict=True):
        assert stage.within is not None
        moments = next(count for lo, hi, count in windows if (lo, hi) == stage.within)
        entry = {
            "name": stage.name,
            "within": list(stage.within),
            "moments": moments,
            "rate": result.rate,
            "games": result.games,
        }
        if result.rate < AUTO_MIN_RATE:
            notes.append(
                f"Left out the automatic stage '{stage.name}': the specialist did the move from there in "
                f"only {result.rate:.0%} of {result.games} games (its success reward probably needs the move "
                "from its beginning)."
            )
            continue
        auto.append(entry)
    for stage, result in zip(package.stages, own, strict=True):
        if result.games < games:
            notes.append(f"Stage '{stage.name}': only {result.games} of {games} games finished in time.")
        elif result.rate < AUTO_MIN_RATE:
            notes.append(
                f"Stage '{stage.name}': the specialist did the move in only {result.rate:.0%} of the games "
                "from there, so a lesson passes it after its min games with little or no copying. Fine for a "
                "last stage the specialist was never trained from; otherwise check the stage."
            )
    report = {
        "format": specialist.FORMAT,
        "checked": time.strftime("%Y-%m-%d %H:%M"),
        "nitro_version": __version__,
        "games": games,
        "stages": [
            {
                "name": stage.name,
                "rate": result.rate,
                "games": result.games,
                "seconds": sum(result.seconds) / len(result.seconds) if result.seconds else None,
            }
            for stage, result in zip(package.stages, own, strict=True)
        ],
        "auto": auto,
        "attempts": len({number for number, _, _ in attempts}),
        "notes": notes,
    }
    specialist.write_check(package, report)
    return report
