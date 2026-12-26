"""Specialist packages: a NitroLearn bot trained for one move, packaged so that lessons
(`nitro.lessons`, `[[lessons]]` in a settings file) can teach the move to a full-game bot. The format is
docs/guide/lessons.md describes the format and how to make one.

This module reads, checks and writes packages without PyTorch (the dashboard lists them); the networks are
loaded where training needs them (`teacher`)."""

from __future__ import annotations

import dataclasses
import hashlib
import json
import re
import shutil
import tempfile
import time
import tomllib
import zipfile
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any

from nitro.config.loader import ConfigError, load_toml, section, setting
from nitro.config.rewards import Custom, Reward, custom_kinds
from nitro.config.schema import NitroConfig
from nitro.config.state_setters import Replay, Snapshots, StateSetter

if TYPE_CHECKING:
    import torch

    from nitro.model import ActorCritic

ROOT = Path(__file__).resolve().parents[2]
FOLDER = ROOT / "specialists"
# Checked packages that come with NitroLearn, one zip each (`<name>.zip` holding the folder `<name>/`). They
# are unpacked into the specialists folder (never in git) only where no package of that name is, so a copy
# trained further or packaged again is never overwritten; a newer shipped version replaces an untouched
# earlier one only when asked (`update_shipped`).
SHIPPED = ROOT / "shipped-specialists"
# In the specialists folder: packages replaced by a new packaging of that name or a newer shipped version.
REPLACED = ".replaced"
# In SHIPPED: {name: [fingerprints of the earlier shipped versions of that package]}: a package here with one
# of them is an untouched earlier version that `update_shipped` may update.
EARLIER = "earlier.json"
FORMAT = 1
TICK_SKIPS = (4, 8)
BASE_ACTIONS = 90
# The check's automatic stages: moments of the specialist's successful attempts this many seconds
# before the move was done, closest first; a window needs this many moments to become a stage.
AUTO_WINDOWS = ((0.0, 0.5), (0.5, 1.0), (1.0, 2.0), (2.0, 4.0))
AUTO_MIN_MOMENTS = 20
ATTEMPTS = "attempts/checked.csv"
CHECK = "check.json"
PROGRESS = "lesson_progress.json"  # in a run folder: where its lessons stand (nitro.lessons writes it)
# Rewards compiled into every NitroLearn (the example and the library).
BUILT_IN = ROOT / "crates" / "nitro_core" / "src" / "custom"
_NAME = re.compile(r"^[a-z][a-z0-9_]{0,39}$")
# What a package's fingerprint covers: what the check's measurements depend on.
_CHECKED_FILES = ("specialist.toml", "settings.toml", "policy.pt", "starts.toml")


class PackageError(ValueError):
    """A package cannot be used; the message says why, in plain words."""


@dataclass(frozen=True)
class About:
    name: str = setting("", "The package's name, the same as its folder's: lowercase letters, digits and _.")
    title: str = setting("", 'What people call the move, such as "Mawkzy flick".')
    about: str = setting("", "One or two sentences: what the specialist does, and from where.")
    made_by: str = setting("", "Who trained it: a person or an AI agent.")

    def problems(self) -> list[tuple[str, str]]:
        if not _NAME.match(self.name):
            return [("name", "must be lowercase letters, digits and _, starting with a letter (at most 40)")]
        return []


@dataclass(frozen=True)
class Success:
    reward: Reward | None = setting(
        None,
        "The reward that pays when the move is done, written as a [[rewards]] block is but without weight, "
        'such as { name = "mawkzy_flick" }. What it pays the learning car in a lesson game is added up.',
    )
    min_pay: float = setting(
        1.0,
        "A lesson game counts as a success once that reward has paid this much in it (before any weight).",
    )
    max_seconds: float = setting(
        6.0, "A lesson game ends after this many seconds.", minimum=0.5, maximum=60.0
    )

    def problems(self) -> list[tuple[str, str]]:
        if self.reward is None:
            return [("reward", "is needed: the reward that tells NitroLearn the move was done")]
        if not self.min_pay > 0:
            return [("min_pay", "must be above 0")]
        return []


@dataclass(frozen=True)
class LessonDefaults:
    share: float = setting(
        0.2, "Recommended share of a bot's games that are lesson games.", minimum=0.0, maximum=0.9
    )
    pull: float = setting(1.0, "Recommended pull toward copying the specialist.", minimum=0.0, maximum=10.0)
    graduate_at: float = setting(
        0.8,
        "Recommended fraction of the specialist's success rate that passes a stage.",
        minimum=0.05,
        maximum=1.5,
    )
    reward_weight: float = setting(1.0, "Recommended factor on the package's rewards.", minimum=0.0)


@dataclass(frozen=True)
class SpecialistFile:
    """specialist.toml."""

    format: int = setting(FORMAT, "The package format: 1.", minimum=1)
    specialist: About = section(About, "Who the specialist is.")
    success: Success = section(Success, "How NitroLearn tells that the move was done.")
    lesson: LessonDefaults = section(
        LessonDefaults, "Recommended lesson settings; each bot's [[lessons]] block can change them."
    )

    def problems(self) -> list[tuple[str, str]]:
        if self.format > FORMAT:
            return [
                (
                    "format",
                    f"is {self.format}, newer than this NitroLearn reads ({FORMAT}): update NitroLearn",
                )
            ]
        return []


@dataclass(frozen=True)
class StageFile:
    """One `[[stages]]` block of starts.toml."""

    name: str = setting("", 'What the stage is, such as "Mid-flick".')
    snapshots: Path | None = setting(
        None, 'Recorded moments (a CSV in the snapshot format) in the package, such as "starts/v2.csv".'
    )
    state_setters: tuple[StateSetter, ...] = setting(
        (), 'NitroLearn\'s built-in starts, written as [[state_setters]] are: [{ name = "kickoff" }].'
    )
    area_x: tuple[float, ...] = setting(
        (),
        "With snapshots: moves the car and the ball together to a random x in [low, high], so the ball keeps "
        "its place on the car.",
    )
    area_y: tuple[float, ...] = setting((), "The same for y (as Blue sees the field: it attacks toward +y).")
    nudge: float = setting(
        0.0,
        "With snapshots: the same random sideways speed, up to this many units per second, for the car and "
        "the ball.",
        minimum=0.0,
        maximum=500.0,
    )

    def problems(self) -> list[tuple[str, str]]:
        found = []
        if (self.snapshots is None) == (not self.state_setters):
            found.append(("snapshots", "a stage has snapshots or state_setters: one of the two"))
        if (
            len(self.area_x) not in (0, 2)
            or len(self.area_y) not in (0, 2)
            or bool(self.area_x) != bool(self.area_y)
        ):
            found.append(("area_x", "area_x and area_y go together, each [low, high]"))
        elif self.area_x and (self.area_x[0] > self.area_x[1] or self.area_y[0] > self.area_y[1]):
            found.append(("area_x", "each area is [low, high], low first"))
        if self.state_setters and (self.area_x or self.nudge):
            found.append(("area_x", "area_x, area_y and nudge are for snapshots only"))
        if self.state_setters and sum(setter.weight for setter in self.state_setters) <= 0:
            found.append(("state_setters", "needs a start with a weight above 0"))
        if any(isinstance(setter, Replay) for setter in self.state_setters):
            found.append(
                (
                    "state_setters",
                    "a recorded-replay start cannot be in a package (its files are not); put those moments "
                    "in a snapshot CSV instead",
                )
            )
        return found


@dataclass(frozen=True)
class StartsFile:
    """starts.toml."""

    stages: tuple[StageFile, ...] = setting((), "The stages, the closest to the move first.")

    def problems(self) -> list[tuple[str, str]]:
        return [("stages", "needs at least one [[stages]] block")] if not self.stages else []


@dataclass(frozen=True)
class RewardsFile:
    """rewards.toml."""

    rewards: tuple[Reward, ...] = setting((), "The recommended rewards for lesson games.")


@dataclass(frozen=True)
class Stage:
    """A stage as a lesson plays it (`nitro.lessons.core_stage` gives the core's description): built-in
    starts, or recorded moments (only those `within` [low, high) seconds of the move, from an attempts file),
    moved within `area` ([x0, x1, y0, y1]) and nudged."""

    name: str
    setters: tuple[StateSetter, ...] = ()
    snapshots: Path | None = None
    area: tuple[float, float, float, float] | None = None
    nudge: float = 0.0
    within: tuple[float, float] | None = None
    auto: bool = False


@dataclass(frozen=True)
class Package:
    folder: Path
    file: SpecialistFile
    settings: NitroConfig  # the specialist's own run's settings
    rewards: tuple[Reward, ...]  # recommended for lesson games
    stages: tuple[Stage, ...]  # the package's own, the closest to the move first
    fingerprint: str
    check: dict[str, Any] | None  # check.json, when it was written for the files as they are now

    @property
    def name(self) -> str:
        return self.file.specialist.name

    @property
    def title(self) -> str:
        return self.file.specialist.title or self.name.replace("_", " ")

    @property
    def tick_skip(self) -> int:
        return self.settings.env.tick_skip

    @property
    def success(self) -> Success:
        return self.file.success

    @property
    def obs_size(self) -> int:
        return observation_size(self.settings)

    def auto_stages(self) -> list[Stage]:
        """The check's automatic stages, the closest first (none before a check)."""
        if self.check is None:
            return []
        return [
            auto_stage(self, entry["name"], (entry["within"][0], entry["within"][1]))
            for entry in self.check.get("auto", [])
        ]

    def lesson_stages(self, auto: bool) -> list[Stage]:
        """Every stage a lesson plays, the closest first: the automatic ones (with `auto`), then the
        package's."""
        return [*(self.auto_stages() if auto else []), *self.stages]

    def stage_rates(self, auto: bool) -> list[float]:
        """The specialist's own success rate from each of `lesson_stages(auto)`, as the check measured."""
        if self.check is None:
            raise PackageError(f"{self.name} has not been checked yet")
        own = [entry["rate"] for entry in self.check["stages"]]
        return [*([entry["rate"] for entry in self.check.get("auto", [])] if auto else []), *own]


def auto_stage(package: Package, name: str, within: tuple[float, float]) -> Stage:
    """An automatic stage: the check's recorded moments `within` [low, high) seconds before the move."""
    return Stage(name, snapshots=package.folder / ATTEMPTS, within=within, auto=True)


def observation_size(settings: NitroConfig) -> int:
    from nitro import _core
    from nitro.model import observation_room

    env = settings.env
    room = observation_room(settings)
    size, *_ = _core.observation_layout_of(
        env.observation, env.team_size, env.opponents, room, len(env.ball_prediction)
    )
    return int(size)


def install_shipped(folder: Path | None = None, shipped: Path | None = None) -> list[str]:
    """Unpacks the packages that come with NitroLearn (`SHIPPED`) into `folder`, each only where no package
    of its name is (a package here always stays as it is; `update_shipped` replaces an untouched earlier
    version when asked). Returns the names unpacked."""
    folder, shipped = folder or FOLDER, shipped or SHIPPED
    return [
        archive.stem
        for archive in (sorted(shipped.glob("*.zip")) if shipped.is_dir() else [])
        if _NAME.match(archive.stem) and not (folder / archive.stem).exists() and _unzip(archive, folder)
    ]


def updates(folder: Path | None = None, shipped: Path | None = None) -> list[str]:
    """The packages here that are exactly an earlier shipped version (their files' fingerprint listed in
    `EARLIER`) of a package NitroLearn now ships newer: `update_shipped` updates them."""
    folder, shipped = folder or FOLDER, shipped or SHIPPED
    try:
        earlier = json.loads((shipped / EARLIER).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return []
    return [
        name
        for name, prints in sorted(earlier.items())
        if (shipped / f"{name}.zip").is_file()
        and (folder / name / "specialist.toml").is_file()
        and _fingerprint(folder / name) in prints
    ]


def update_shipped(
    name: str, folder: Path | None = None, shipped: Path | None = None, runs: Path | None = None
) -> Path:
    """Replaces package `name`, an untouched earlier shipped version, with the one NitroLearn ships now; the
    old one is kept in `REPLACED`. Bots learning from it start its lesson from the first stage again. Refused
    while a bot in `runs` trains with it (its games would read the new package's moments at its next save)."""
    folder, shipped = folder or FOLDER, shipped or SHIPPED
    if name not in updates(folder, shipped):
        raise PackageError(f"{name}: no newer version to update to (or it was changed here, so it stays)")
    busy = learning_from(name, runs or ROOT / "runs")
    if busy:
        raise PackageError(f"{busy[0]} is training with {name}: stop it first, then update")
    kept = folder / REPLACED / f"{name}-{time.strftime('%Y-%m-%d-%H%M%S')}"
    if not _unzip(shipped / f"{name}.zip", folder, aside=kept):
        raise PackageError(f"{name}: the shipped package could not be unpacked")
    return kept


def learning_from(name: str, runs: Path) -> list[str]:
    """The bots in `runs` that are training now with a lesson from package `name`."""
    from nitro.dashboard.bots import bot_folders, running

    found = []
    for folder in bot_folders(runs):
        if running(folder) is None:
            continue
        try:
            raw = tomllib.loads(folder.settings.read_text(encoding="utf-8-sig"))
        except (OSError, ValueError):
            continue
        lessons = raw.get("lessons", [])
        if isinstance(lessons, list) and any(
            isinstance(lesson, dict) and Path(str(lesson.get("specialist", ""))).name == name
            for lesson in lessons
        ):
            found.append(folder.root.name)
    return found


def _unzip(archive: Path, folder: Path, aside: Path | None = None) -> bool:
    """Unpacks `<name>.zip` (only the folder `<name>/`) into `folder` through a scratch folder of its own,
    so another program doing the same never sees half a package; with `aside`, the package there first
    moves to `aside`. False when the zip is unreadable or another program got there first."""
    name = archive.stem
    (folder / ".partial").mkdir(parents=True, exist_ok=True)
    scratch = Path(tempfile.mkdtemp(prefix=f"shipped-{name}-", dir=folder / ".partial"))
    try:
        with zipfile.ZipFile(archive) as zipped:
            members = zipped.namelist()
            # Only the folder `<name>/`, and nothing that would land outside it.
            if any(not m.startswith(f"{name}/") or ".." in Path(m).parts or ":" in m for m in members):
                return False
            zipped.extractall(scratch)
        if aside is not None:
            aside.parent.mkdir(parents=True, exist_ok=True)
            (folder / name).rename(aside)
        (scratch / name).rename(folder / name)
        return True
    except (OSError, zipfile.BadZipFile):
        return False  # unreadable, or another program unpacked it at the same moment
    finally:
        shutil.rmtree(scratch, ignore_errors=True)


def find(name: str, folder: Path | None = None) -> Path:
    """The folder of package `name` (a name in `folder`, or a path)."""
    if folder is None:
        install_shipped()
    folder = folder or FOLDER
    given = Path(name)
    for path in [given] if given.is_absolute() else [folder / given, Path.cwd() / given]:
        if (path / "specialist.toml").is_file():
            return path.resolve()
    raise PackageError(
        f"there is no specialist package called '{name}' in {folder} (a package is a folder with a "
        "specialist.toml). Add one or make one on a bot's Lessons tab"
    )


def move_reward(name: str, folder: Path | None = None) -> str | None:
    """The name of package `name`'s success reward, read straight from its specialist.toml (the settings check
    uses it: nothing else of the package is loaded); None when there is no such package or it has none."""
    given = Path(name)
    path = given if given.is_absolute() else (folder or FOLDER) / given
    try:
        data = tomllib.loads((path / "specialist.toml").read_text(encoding="utf-8-sig"))
    except (OSError, UnicodeDecodeError, tomllib.TOMLDecodeError):
        return None
    success = data.get("success")
    reward = success.get("reward") if isinstance(success, dict) else None
    named = reward.get("name") if isinstance(reward, dict) else None
    return named if isinstance(named, str) and named else None


def load(name: str, folder: Path | None = None) -> Package:
    """Reads and checks package `name` (see `find`); raises PackageError saying what is wrong."""
    root = find(name, folder)
    folder = folder or FOLDER
    for needed in ("settings.toml", "policy.pt"):
        if not (root / needed).is_file():
            raise PackageError(f"{root.name}: the package has no {needed}")
    try:
        file = load_toml(root / "specialist.toml", SpecialistFile)
        settings = load_toml(root / "settings.toml", NitroConfig)
        rewards = (
            load_toml(root / "rewards.toml", RewardsFile).rewards
            if (root / "rewards.toml").is_file()
            else settings.active_rewards
        )
        starts = load_toml(root / "starts.toml", StartsFile) if (root / "starts.toml").is_file() else None
    except ConfigError as err:
        hint = ""
        if any((root / "rewards").glob("*.rs")) and "not a known name" in str(err):
            hint = (
                "\nThis package brings Rust rewards of its own (its rewards folder). Add them on the "
                "Resources page and press Build, then try again."
            )
        raise PackageError(f"{root.name}: {err}{hint}") from None
    if file.specialist.name != root.name:
        raise PackageError(
            f"{root.name}: specialist.toml names it '{file.specialist.name}', but its folder is "
            f"'{root.name}' (the two must be the same)"
        )
    if problem := game_problem(settings):
        raise PackageError(f"{root.name}: {problem}")
    if settings.model.input_map and not _has_input_map(root):
        raise PackageError(
            f"{root.name}: it was made from a bot brought over from another framework, by an earlier version "
            "of NitroLearn that left out how that bot reads the game, so it would teach nonsense. Make the "
            "specialist again from that bot, under a new name, and choose the new one in your lessons"
        )
    stages = tuple(_stages(root, starts, settings))
    # The snapshots starts' files too (the settings' own, which the default stage plays, and a stage's)
    setters = [
        *settings.state_setters,
        *(s for stage in (starts.stages if starts else ()) for s in stage.state_setters),
    ]
    files = [setter.file for setter in setters if isinstance(setter, Snapshots)]
    if outside := [file for file in files if not file.resolve().is_relative_to(root.resolve())]:
        raise PackageError(f"{root.name}: a snapshots start reads {outside[0]}, outside the package")
    fingerprint = _fingerprint(root, [*(stage.snapshots for stage in stages if stage.snapshots), *files])
    check = _read_check(root, fingerprint)
    return Package(root, file, settings, tuple(r for r in rewards if r.enabled), stages, fingerprint, check)


def _has_input_map(root: Path) -> bool:
    import torch

    from nitro.runs import UNREADABLE

    try:
        saved = torch.load(root / "policy.pt", map_location="cpu", weights_only=True)
    except UNREADABLE:  # a damaged file, which `teacher` meets as with any package
        return True
    if not isinstance(saved, dict) or "policy" not in saved:  # as damaged
        return True
    return "input_map.index" in saved["policy"]


def game_problem(settings: NitroConfig) -> str | None:
    """Why a specialist trained with `settings` cannot teach (None when it can)."""
    env = settings.env
    if env.tick_skip not in TICK_SKIPS:
        return f"its tick skip is {env.tick_skip}; lessons take specialists with tick skip 4 or 8 for now"
    if settings.selector.specialists:
        return "it is a multi-model bot, not one bot"
    try:
        observation_size(settings)
    except ValueError as err:
        return f"its observation settings do not fit: {err}"
    return None


def _stages(root: Path, starts: StartsFile | None, settings: NitroConfig) -> list[Stage]:
    if starts is None:  # one stage: the starts the specialist trained from
        if any(isinstance(setter, Replay) for setter in settings.state_setters):
            raise PackageError(
                f"{root.name}: it trained from recorded replays, which a package cannot carry: write a "
                "starts.toml with its stages"
            )
        return [Stage("Its own training starts", _weighted(settings.state_setters))]
    out = []
    for number, stage in enumerate(starts.stages, start=1):
        name = stage.name or f"Stage {number}"
        if stage.snapshots is None:
            out.append(Stage(name, _weighted(stage.state_setters)))
            continue
        path = stage.snapshots.resolve()
        if not path.is_relative_to(root):
            raise PackageError(f"{root.name}, stage {number}: {stage.snapshots} is not inside the package")
        moments = read_snapshots(path, f"{root.name}, stage {number}")
        if not moments:
            raise PackageError(f"{root.name}, stage {number}: {path.name} has no moments")
        x0, x1, y0, y1 = (*stage.area_x, *stage.area_y) if stage.area_x else (0.0, 0.0, 0.0, 0.0)
        area = (x0, x1, y0, y1) if stage.area_x else None
        out.append(Stage(name, snapshots=path, area=area, nudge=stage.nudge))
    return out


def _weighted(setters: tuple[StateSetter, ...]) -> tuple[StateSetter, ...]:
    return tuple(setter for setter in setters if setter.weight > 0)


def read_snapshots(path: Path, where: str) -> list[tuple[str, int, float]]:
    """The moments of a snapshot CSV: (group, attempt, seconds to success)."""
    from nitro import _core

    try:
        return _core.read_snapshots(path.read_text(encoding="utf-8-sig"))
    except OSError as err:
        raise PackageError(f"{where}: {path.name} cannot be read ({err.strerror})") from None
    except ValueError as err:
        raise PackageError(f"{where}: {path.name}: {err}") from None


def _fingerprint(root: Path, snapshots: Sequence[Path] = ()) -> str:
    """A hash of every file the check's measurements depend on: the package's own, its starts folder and
    any other snapshot file a stage reads."""
    digest = hashlib.sha256()
    files = [root / name for name in _CHECKED_FILES if (root / name).is_file()]
    files += (
        sorted(
            (p for p in (root / "starts").rglob("*") if p.is_file()), key=lambda p: p.relative_to(root).parts
        )
        if (root / "starts").is_dir()
        else []
    )
    files += sorted({path.resolve() for path in snapshots} - {path.resolve() for path in files})
    for path in files:
        digest.update(path.relative_to(root).as_posix().encode())
        with path.open("rb") as handle:
            for block in iter(lambda: handle.read(1 << 20), b""):
                digest.update(block)
    return digest.hexdigest()


def _read_check(root: Path, fingerprint: str) -> dict[str, Any] | None:
    try:
        check: dict[str, Any] = json.loads((root / CHECK).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    return check if check.get("fingerprint") == fingerprint else None


def has_stale_check(package: Package) -> bool:
    """A check.json was written, but for other files than the package has now."""
    return package.check is None and (package.folder / CHECK).is_file()


def write_check(package: Package, check: dict[str, Any]) -> Path:
    path = package.folder / CHECK
    path.write_text(json.dumps({**check, "fingerprint": package.fingerprint}, indent=1), encoding="utf-8")
    return path


def teacher(package: Package, device: torch.device) -> ActorCritic:
    """The specialist's policy network, frozen, on `device`."""
    import torch

    from nitro.model import build_networks

    saved = torch.load(package.folder / "policy.pt", map_location="cpu", weights_only=True)
    from nitro import _core

    model = build_networks(package.settings, package.obs_size, _core.num_actions())
    try:
        model.load_policy_state_dict(saved["policy"])
    except (KeyError, RuntimeError, ValueError) as err:
        raise PackageError(
            f"{package.name}: policy.pt does not fit the networks its settings.toml describes ({err})"
        ) from None
    return model.eval().requires_grad_(False).to(device)


def summary(package: Package) -> dict[str, Any]:
    """What the dashboard shows of a package (plain values)."""
    env = package.settings.env
    check = package.check
    return {
        "name": package.name,
        "title": package.title,
        "about": package.file.specialist.about,
        "made_by": package.file.specialist.made_by,
        "folder": str(package.folder),
        "tick_skip": env.tick_skip,
        "team_size": env.team_size,
        "opponents": env.opponents,
        "observation": env.observation,
        "shared_trunk": bool(package.settings.model.shared),
        "success": {
            "reward": getattr(package.success.reward, "name", ""),
            "min_pay": package.success.min_pay,
            "max_seconds": package.success.max_seconds,
        },
        "lesson": dataclasses.asdict(package.file.lesson),
        "rewards": [{"name": reward.name, "weight": reward.weight} for reward in package.rewards],
        "stages": [stage.name for stage in package.stages],
        "checked": check is not None,
        "stale_check": has_stale_check(package),
        "check": check,
        "rust_rewards": sorted(p.name for p in (package.folder / "rewards").glob("*.rs")),
    }


def listing(folder: Path | None = None) -> list[dict[str, Any]]:
    """Every package in `folder`: its summary, or its name and what is wrong with it."""
    if folder is None:
        install_shipped()
    folder = folder or FOLDER
    out = []
    for path in sorted(folder.iterdir()) if folder.is_dir() else []:
        if not (path / "specialist.toml").is_file():
            continue
        try:
            out.append(summary(load(str(path), folder)))
        except PackageError as err:
            out.append({"name": path.name, "folder": str(path), "problem": str(err)})
    return out


# Making a package from a NitroLearn run.

SPECIALIST_TEMPLATE = """\
# A specialist package (the format: docs/guide/lessons.md).
format = 1

[specialist]
name = "{name}"
title = "{title}"
about = "{about}"
made_by = "{made_by}"

[success]                 # how NitroLearn tells that the move was done
reward = {reward}
min_pay = {min_pay:g}     # a lesson game is a success once that reward has paid this much in it
max_seconds = {max_seconds:g}   # a lesson game ends after this long

[lesson]                  # recommended lesson settings; each bot can change them
share = 0.2
pull = 1.0
graduate_at = 0.8
reward_weight = 1.0
"""


def package_run(
    run: Path,
    name: str,
    *,
    success: str,
    min_pay: float,
    max_seconds: float,
    title: str = "",
    about: str = "",
    made_by: str = "",
    at: int = 0,
    folder: Path | None = None,
    replace: bool = False,
) -> Path:
    """Packages NitroLearn run `run` (its folder) as specialist `name` in `folder`: its settings, its policy
    at `at` agent steps (0: its newest save), a specialist.toml with the success reward `success` (a TOML
    inline table, such as '{ name = "mawkzy_flick" }') and the source of any Rust rewards of its own. The
    package is made in a scratch folder and only moved into place once it loads; with `replace`, a package
    of that name already there is moved to `REPLACED` first, kept as it was."""
    folder = folder or FOLDER
    import torch

    from nitro.model import policy_weights
    from nitro.runs import RunFolder

    if not _NAME.match(name):
        raise PackageError("a package name is lowercase letters, digits and _, starting with a letter")
    target = folder / name
    if target.exists() and not replace:
        raise PackageError(f"there is already a package called '{name}' in {folder}")
    source = RunFolder(run)
    if not source.info.is_file():
        raise PackageError(f"{run} is not a NitroLearn run folder")
    state = source.load_checkpoint(at) if at else source.load_latest()
    if state is None:
        raise PackageError(f"{run.name} has {'no save at that step' if at else 'no save yet'}")
    config = source.load_settings()
    if problem := game_problem(config):
        raise PackageError(f"{run.name} cannot be a specialist: {problem}")
    weights = state["learner"]["model"]
    policy = policy_weights(weights)
    (folder / ".partial").mkdir(parents=True, exist_ok=True)
    scratch = Path(tempfile.mkdtemp(prefix=f"package-{name}-", dir=folder / ".partial"))  # its own
    work = scratch / name
    work.mkdir()
    try:
        (work / "settings.toml").write_text(source.settings.read_text(encoding="utf-8-sig"), encoding="utf-8")
        torch.save(
            {"format": FORMAT, "policy": policy, "agent_steps": int(state["agent_steps"]), "run": run.name},
            work / "policy.pt",
        )
        texts = {"title": title, "about": about, "made_by": made_by}
        quoted = {key: text.replace("\\", "\\\\").replace('"', '\\"') for key, text in texts.items()}
        (work / "specialist.toml").write_text(
            SPECIALIST_TEMPLATE.format(
                name=name, reward=success, min_pay=min_pay, max_seconds=max_seconds, **quoted
            ),
            encoding="utf-8",
        )
        settings_dir = Path(json.loads(source.info.read_text(encoding="utf-8"))["settings_dir"])
        for file, inside in _snapshot_files(config, settings_dir):
            (work / inside).parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(file, work / inside)
        own = own_rust_files(config)
        if own:
            (work / "rewards").mkdir()
            for path in own:
                shutil.copyfile(path, work / "rewards" / path.name)
        if target.exists():
            _keep_stages(target, work)
        load(str(work), scratch)  # refuses a package that would not load, before it is in place
        if target.exists():
            kept = folder / REPLACED / f"{name}-{time.strftime('%Y-%m-%d-%H%M%S')}"
            while kept.exists():
                kept = kept.with_name(kept.name + "-2")
            kept.parent.mkdir(parents=True, exist_ok=True)
            try:
                target.rename(kept)
            except OSError as err:
                raise PackageError(
                    f"could not move the old package aside ({err}): close what uses {target}, then try again"
                ) from None
        work.rename(target)
    finally:
        shutil.rmtree(scratch, ignore_errors=True)
    return target


def _keep_stages(old: Path, work: Path) -> None:
    """A package made again under its name keeps the old one's stages: starts.toml (written by hand) and
    the starts/ files the new one lacks."""
    if not (old / "starts.toml").is_file():
        return
    shutil.copyfile(old / "starts.toml", work / "starts.toml")
    for file in sorted((old / "starts").rglob("*")) if (old / "starts").is_dir() else []:
        inside = work / file.relative_to(old)
        if file.is_file() and not inside.exists():
            inside.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(file, inside)


def _snapshot_files(config: NitroConfig, settings_dir: Path) -> list[tuple[Path, Path]]:
    """The CSV files of the `snapshots` starts `config` trains from, each with its path relative to the
    settings file, where the package's copy of the settings looks for it. A file outside that folder cannot
    travel."""
    found = []
    for setter in config.state_setters:
        if isinstance(setter, Snapshots):
            if not setter.file.resolve().is_relative_to(settings_dir.resolve()):
                raise PackageError(
                    f"the snapshots start's file {setter.file} is not in the settings file's folder "
                    f"({settings_dir}) or below it, so the package cannot carry it: move it there (such as "
                    "starts/moments.csv next to the settings file)"
                )
            found.append((setter.file, setter.file.resolve().relative_to(settings_dir.resolve())))
    return found


def own_rust_files(config: NitroConfig) -> list[Path]:
    """The source files of the rewards of one's own `config` uses (not the built-in library's)."""
    kinds = custom_kinds()
    files = set()
    for reward in _customs(config.rewards):
        if reward.name in kinds:
            path = Path(kinds[reward.name].file)
            if not path.is_relative_to(BUILT_IN) and path.is_file():
                files.add(path)
    return sorted(files)


def missing_rust_files(config: NitroConfig) -> list[tuple[str, Path]]:
    """The rewards of one's own `config` uses whose source file is gone from where the core was built from
    (each with that path): they still train here, built in, but cannot travel."""
    kinds = custom_kinds()
    missing = {}
    for reward in _customs(config.rewards):
        if reward.name in kinds:
            path = Path(kinds[reward.name].file)
            if not path.is_relative_to(BUILT_IN) and not path.is_file():
                missing[reward.name] = path
    return sorted(missing.items())


def _customs(value: Any) -> list[Custom]:
    """Every reward of one's own in `value`, also those inside all_of and other combinations."""
    if isinstance(value, Custom):
        return [value]
    if isinstance(value, tuple | list):
        return [found for item in value for found in _customs(item)]
    if dataclasses.is_dataclass(value) and not isinstance(value, type):
        return [found for f in dataclasses.fields(value) for found in _customs(getattr(value, f.name))]
    return []


def import_package(source: Path, folder: Path | None = None) -> Path:
    """Copies the package folder `source` into `folder` (refusing to replace one of the same name)."""
    folder = folder or FOLDER
    file = (
        load_toml(source / "specialist.toml", SpecialistFile)
        if (source / "specialist.toml").is_file()
        else None
    )
    if file is None:
        raise PackageError(f"{source} is not a specialist package (it has no specialist.toml)")
    target = folder / file.specialist.name
    if target.exists():
        raise PackageError(f"there is already a package called '{file.specialist.name}' in {folder}")
    folder.mkdir(parents=True, exist_ok=True)
    shutil.copytree(source, target)
    return target
