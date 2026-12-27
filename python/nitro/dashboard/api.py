"""The dashboard's Python side: what the window asks for and the actions its buttons take. Every public method
takes and returns plain JSON-able values (the window calls them through pywebview); a problem comes back as
{"error": "..."} in plain English, never as a crash of the window."""

from __future__ import annotations

import contextlib
import functools
import hashlib
import json
import math
import os
import re
import shutil
import subprocess
import sys
import threading
import time
import webbrowser
from pathlib import Path
from typing import Any

from nitro import (
    awake,
    careful,
    goback,
    keeper,
    pack,
    problems,
    ready_bot,
    rebuild,
    reward_check,
    rlbot_find,
    rlbot_install,
    specialist,
)
from nitro import ending as trainer_ending
from nitro.config.loader import ConfigError, ConfigIssue, load_toml, parse_toml, written_values
from nitro.config.rewards import custom_kinds
from nitro.config.schema import NitroConfig, large_networks
from nitro.dashboard import (
    bot_folders,
    bots,
    checks,
    deleted_bots,
    describe,
    edits,
    first_steps,
    goals,
    guide,
    lesson_tab,
    livery,
    machine,
    multimodel,
    replay_tab,
    resources,
    reward_layout,
    rewards,
    self_check,
    setting_texts,
    settings_kept,
    starts,
    watchouts,
)
from nitro.dashboard.bot_folders import BotFolders
from nitro.dashboard.cut_short import CutShort
from nitro.dashboard.deleted_bots import DeletedBots
from nitro.dashboard.emblem_api import EmblemApi
from nitro.dashboard.fixing import Fixing
from nitro.dashboard.garage import GarageApi, preset_cards
from nitro.dashboard.goals import Goals
from nitro.dashboard.helping import HelpApi
from nitro.dashboard.info import InfoApi
from nitro.dashboard.jobs import CONSOLE, Job, Jobs, ending, read_console
from nitro.dashboard.ladder_page import LadderPage
from nitro.dashboard.lately import LatelyApi
from nitro.dashboard.more_buttons import MoreButtons, plan_view
from nitro.dashboard.pc_tab import PcApi
from nitro.dashboard.python_rewards import PythonRewards
from nitro.dashboard.replay_page import ReplayPage
from nitro.dashboard.reward_play_tab import RewardPlays
from nitro.dashboard.safe import safe as _safe
from nitro.dashboard.safe import told
from nitro.dashboard.saves_tab import SavesApi
from nitro.dashboard.settings_kept import KeptApi
from nitro.dashboard.tools import Tools
from nitro.dashboard.training_pack_tab import TrainingPacks
from nitro.dashboard.updating import Updating
from nitro.dashboard.watching import Watching
from nitro.doctor import find_rlbot
from nitro.runs import NAME, RunFolder, name_problem, new_run_info

# How long a trainer started again after an Apply may take to be training before it counts as failed.
RESTART_GRACE = 10 * 60

_BUILD = ".build"  # the jobs list's name for a build of the core with one's own Rust rewards
_CONVERT = ".convert"  # the jobs list's name for converting replays only
_FULL = 64 * 2**20  # free bytes under which a disk counts as full
_RLBOT = ".rlbot"  # the jobs list's name for installing RLBot v5 (`nitro install-rlbot`)
_DATASET = ".dataset"  # the jobs list's name for downloading replays (nitro get-replays)
PENDING = "pending.json"  # the waiting changes, in the runs folder's .dashboard
FIRST_STEPS_END = 100_000_000  # agent steps: until then its page says what a new bot does by now
NEW_ACTION_DELAY = 1  # ticks, for new bots
# How a bot gets its first save: one copying replays saves when the copy is ready.
_FIRST_SAVE = (
    "a bot that copies replays saves as it goes and when the copy is ready; others after a minute or two of "
    "training"
)
# Where a bot starts from is chosen up to its first save.
_STARTED = (
    "Read when the bot first started. It has its own trained networks now (its saves), so where it started "
    "from can no longer change; New bot from this one makes a bot that starts from somewhere else."
)
# The new-bot form's steps after the name and game size: (title, what it is about, the settings asked).
WIZARD = (
    (
        "How it plays",
        "How often the bot decides, and what it sees of the game.",
        ("env.tick_skip", "env.observation", "env.obs_team_size", "env.ball_prediction"),
    ),
    (
        "Its brain",
        "The networks' kind and sizes. These stay fixed once the bot has saves.",
        (
            "model.encoder",
            "model.shared",
            "model.policy",
            "model.value",
            "model.value_head_layers",
            "model.attention_width",
            "model.attention_blocks",
            "model.attention_heads",
            "model.transformer_layers",
            "model.transformer_width",
            "model.transformer_heads",
            "model.transformer_ff",
        ),
    ),
    (
        "How it learns",
        "Changeable later in the bot's Settings tab.",
        (
            "ppo.policy_lr",
            "ppo.value_lr",
            "ppo.entropy",
            "ppo.discount_half_life",
            "ppo.steps_per_iteration",
            "ppo.epochs",
            "ppo.minibatches",
        ),
    ),
)
# Asked by the new-bot form only of a starting file that sets them to something.
_WIZARD_WHEN_SET = frozenset({"model.value_head_layers"})


_COMMA_NUMBER = re.compile(r"must be .*number.*, but is '[^']*,[^']*'")


def _field_problem(place: str, message: str, names: dict[str, str] | None = None) -> str:
    """A problem of a reward or a start as its card says it: the setting's name, then what to do."""
    if _COMMA_NUMBER.search(message):
        message = "use a dot for the decimal point (0.5, not 0,5)"
    if names and place in names:
        return f"{names[place]}: {message}"
    return f"{describe.label(place.replace('.', ' '))}: {message}" if place else message


_KINDS = ("catalog", "blocks", "help", "guide")  # `rewards`' parts that are the same for every bot


_LISTED_REWARD = ("name", "title", "about", "every_step", "own")  # what Resources says of a kind


def _reward_kinds() -> dict[str, Any]:
    taught = goals.taught()
    return {
        "catalog": [{**k, "taught": taught.get(k["name"])} for k in rewards.catalog()],
        "blocks": rewards.blocks(),
        "help": rewards.help_texts(),
        "guide": guide.under("reward."),
    }


_DESCRIBED: dict[int, tuple[Any, list[dict[str, Any]]]] = {}  # id(config) -> (its key, describe's answer)


def _described(
    config: NitroConfig, text: str, locked: bool, fixed: dict[str, str], presets: Path
) -> list[dict[str, Any]]:
    """`describe.describe` with each setting's value in the bot's starter, when it was made from one
    (`starter`); worked out again only when its inputs changed (a bot's page asks every 5 s)."""
    key = (config, text, locked, tuple(sorted(fixed.items())))
    known = _DESCRIBED.get(id(config))
    if known is None or known[0][0] is not config or known[0][1:] != key[1:]:
        if len(_DESCRIBED) > 64:
            _DESCRIBED.clear()
        sections = describe.describe(config, text, locked=locked, fixed=fixed)
        starter, items = _starter_values(text, presets), _items(sections)
        for path in starter.keys() & items.keys():
            items[path]["starter"] = starter[path]
        known = (key, sections)
        _DESCRIBED[id(config)] = known
    return known[1]  # never changed in place: bot's answer goes out through safe.finite, a copy


_STARTER = re.compile(r"# (?:NitroLearn|GigaLearn Nitro) (?:starter preset: ([123])v\1\b|(GCO) starter\b)")
# Not compared with the starter's: each PC has its own folder, and what the console shows is a taste.
_OWN_TASTE = ("paths.collision_meshes", "run.console")


def _starter_values(text: str, presets: Path) -> dict[str, Any]:
    """The value of every setting in the starter a bot's settings file `text` was made from (setting path ->
    value), told by the comment kept on its first line; {} for a bot from elsewhere."""
    made = _STARTER.match(text)
    if made is None:
        return {}
    file = presets / ("gco_1v1_starter.toml" if made[2] else f"{made[1]}v{made[1]}_starter.toml")
    try:
        return _preset_values(file, file.stat().st_mtime_ns)
    except (ConfigError, OSError):
        return {}


@functools.lru_cache(maxsize=8)
def _preset_values(file: Path, changed: int) -> dict[str, Any]:
    items = _items(describe.describe(load_toml(file, NitroConfig), "", locked=False))
    return {path: item["value"] for path, item in items.items() if path not in _OWN_TASTE}


_DIGESTS: dict[int, tuple[Any, str]] = {}  # id(a settings part `_described` keeps) -> (it, its digest)


def _digest(part: Any) -> str:
    """The digest of a part of an answer; that of the settings `_described` keeps is worked out once."""
    kept = any(part is held for _, held in _DESCRIBED.values())
    if kept and (known := _DIGESTS.get(id(part))) is not None and known[0] is part:
        return known[1]
    text = json.dumps(part, sort_keys=True, default=str).encode()
    digest = hashlib.blake2b(text, digest_size=12).hexdigest()
    if kept:
        if len(_DIGESTS) > 64:
            _DIGESTS.clear()
        _DIGESTS[id(part)] = (part, digest)
    return digest


def _trimmed(out: dict[str, Any], have: dict[str, str] | None, parts: tuple[str, ...]) -> dict[str, Any]:
    """`out` with its `digests` (one per part of `parts` it holds), and each part whose digest is in `have`
    left out and named in `same`: the page keeps what it has."""
    digests, same = {}, []
    for part in parts:
        if part not in out:
            continue
        digests[part] = _digest(out[part])
        if have and have.get(part) == digests[part]:
            del out[part]
            same.append(part)
    out["digests"], out["same"] = digests, same
    return out


def _newest_finished(folder: RunFolder) -> dict[str, Any] | None:
    """The newest finished check of rewards kept in the bot's folder, or None."""
    for path in sorted((folder.root / reward_check.CHECKS).glob("*.json"), reverse=True):
        try:
            data: dict[str, Any] = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            continue
        if data.get("finished"):
            return {**data, "file": path.name}
    return None


class Api(
    DeletedBots,
    BotFolders,
    PythonRewards,
    InfoApi,
    GarageApi,
    Tools,
    Watching,
    Updating,
    HelpApi,
    LadderPage,
    EmblemApi,
    MoreButtons,
    Fixing,
    RewardPlays,
    Goals,
    KeptApi,
    PcApi,
    CutShort,
    ReplayPage,
    TrainingPacks,
    LatelyApi,
    SavesApi,
):
    def __init__(self, project: Path, runs: Path) -> None:
        self._project = project
        self._runs = runs
        self._jobs = Jobs(project)
        self._pending: dict[str, dict[str, Any]] = {}  # bot -> {setting path: value as the file will hold it}
        self._reward_pending: dict[
            str, list[dict[str, Any]]
        ] = {}  # bot -> its rewards as Apply will write them
        self._start_pending: dict[str, list[dict[str, Any]]] = {}  # bot -> its game starts, likewise
        self._lesson_pending: dict[str, list[dict[str, Any]]] = {}  # bot -> its lessons, likewise
        # bot -> its rewards (starts) as its file had them when the waiting ones were edited: those name their
        # places in it, so they fit no other.
        self._reward_base: dict[str, list[Any]] = {}
        self._start_base: dict[str, list[Any]] = {}
        # bot -> its settings file's text before and after an Apply that can still be taken back.
        self._undo: dict[str, tuple[str, str]] = {}
        # Kept in the runs folder, so closing the window loses no waiting change.
        self._pending_file = runs / ".dashboard" / PENDING
        self._load_pending()
        self._applying: dict[str, dict[str, Any]] = {}  # bot -> what an Apply does now, and since when
        self._had_bots = False  # whether the last answer of `home` had any
        self._stopping: dict[str, float] = {}  # bot -> when Stop and save was pressed
        self._films, self._film_jobs = {}, {}  # clips made in windows of their own (nitro.dashboard.watching)
        self._window: Any = None  # set by nitro.dashboard.app, for file dialogs
        self._library = resources.Library(runs, project / "configs" / "reward-sets")
        self._lock = threading.Lock()
        self._start_lock = threading.Lock()  # one Start at a time: each looks first whether one is under way

    def find_lost_bots(self) -> list[str]:
        """Bots with settings and saves that lost their run.json are bots again; their names."""
        from nitro import mending

        return mending.find_bots(self._runs)

    def _load_pending(self) -> None:
        try:
            data = json.loads(self._pending_file.read_text(encoding="utf-8"))
            self._pending = {str(k): dict(v) for k, v in data.get("settings", {}).items()}
            self._reward_pending = {str(k): list(v) for k, v in data.get("rewards", {}).items()}
            self._start_pending = {str(k): list(v) for k, v in data.get("starts", {}).items()}
            self._lesson_pending = {str(k): list(v) for k, v in data.get("lessons", {}).items()}
            self._reward_base = {str(k): list(v) for k, v in data.get("rewards_from", {}).items()}
            self._start_base = {str(k): list(v) for k, v in data.get("starts_from", {}).items()}
        except (OSError, ValueError, AttributeError, TypeError):
            pass

    def _keep_pending(self) -> None:
        data = {
            "settings": self._pending,
            "rewards": self._reward_pending,
            "starts": self._start_pending,
            "lessons": self._lesson_pending,
            "rewards_from": self._reward_base,
            "starts_from": self._start_base,
        }
        try:
            self._pending_file.parent.mkdir(parents=True, exist_ok=True)
            edits.save(self._pending_file, json.dumps(data, indent=1, ensure_ascii=False))
        except OSError:
            pass  # kept in memory; only a closed window loses them then

    def _forget_waiting(self, name: str) -> None:
        """Drops every change waiting for a bot called `name`: one deleted or replaced, or one whose folder
        went outside the dashboard, whose waiting changes a new bot of that name must not take. The same for
        how its commands ended."""
        self._jobs.forget(name)
        self._applying.pop(name, None)
        self._stopping.pop(name, None)
        with self._lock:
            waiting = self._waiting()
            self._undo.pop(name, None)
            if [kept.pop(name, None) for kept in waiting] != [None] * len(waiting):
                self._keep_pending()

    def _file_moved(self, name: str, what: str, now: list[Any]) -> bool:
        """Whether the bot's rewards (`what` "rewards") or starts were changed in its settings file (`now`)
        since the waiting ones were edited here: those then belong to places that are gone."""
        rewards = what == "rewards"
        base = (self._reward_base if rewards else self._start_base).get(name)
        pending = self._reward_pending if rewards else self._start_pending
        return name in pending and base is not None and base != _plain(now)

    @_safe
    def drop_waiting(self, name: str, what: str) -> dict[str, Any]:
        """Drops only the waiting rewards ("rewards") or starts ("starts") of a bot: its file's count."""
        self._folder(name)
        kept = {
            "rewards": (self._reward_pending, self._reward_base),
            "starts": (self._start_pending, self._start_base),
        }[what]
        with self._lock:
            for part in kept:
                part.pop(name, None)
            self._keep_pending()
        return {"dropped": what}

    # ---------- the bots ----------
    @_safe
    def home(self) -> dict[str, Any]:
        dated = bots.dated_folders(self._runs)
        if self._runs_gone():
            return {"error": f"{self._runs} is not there"}
        self._had_bots = bool(dated)
        livery.settle(folder.root for folder, _ in dated)
        return {
            "bots": [self._listed(folder, changed) for folder, changed in dated],
            "runs": str(self._runs),
            "presets": self._presets(),
            "prefs": self._prefs(),
            "folders": bot_folders.read(self._runs),
            "deleted": len(deleted_bots.entries(self._runs)),
            "rlbot_ready": self._rlbot_ready(),
            "machine": machine.facts(),
            "can_stay_awake": awake.available(),
            "ready_bot": ready_bot.view(self._runs, [folder for folder, _ in dated]),
            "ladder": self._playing(),
        }

    def _listed(self, folder: RunFolder, changed: float) -> dict[str, Any]:
        """A bot for the Bots page; one whose files cannot be read at all must not hide the others."""
        try:
            return self._summary(folder, changed)
        except (OSError, ArithmeticError, LookupError, TypeError, ValueError, AttributeError) as err:
            return self._unreadable(folder, err)

    @staticmethod
    def _unreadable(folder: RunFolder, err: Exception) -> dict[str, Any]:
        """What is left to show of a bot whose files cannot be read."""
        try:
            saves = folder.complete_checkpoints()
        except OSError:
            saves = []
        problem = bots.UNREADABLE
        if isinstance(err, OSError):
            problem = bots.locked(err)
        elif saves:
            problem += " Its saves are still in its folder."
        return {
            "name": folder.root.name,
            "status": "problem",
            "problem": problem,
            "damaged": True,
            "saves": len(saves),
            "newest_save": int(saves[-1].name) if saves else None,
            "agent_steps": int(saves[-1].name) if saves else 0,
            "livery": livery.read(folder.root),
        }

    def _runs_gone(self) -> bool:
        """Whether the runs folder went away after bots were seen in it (moved, or its drive unplugged)."""
        return self._had_bots and not self._runs.is_dir()

    def _rlbot_ready(self) -> bool:
        """Whether RLBot v5 is there: the program chosen in the dashboard, else RLBot v5 where its installer
        puts it (as Check this PC finds it). An older RLBot does not run NitroLearn's bots."""
        return find_rlbot([self._runs], rlbot_install.local_app_data()) is not None

    @_safe
    def bot(self, name: str, have: dict[str, str] | None = None) -> dict[str, Any]:
        """Everything the bot's page shows. `have`: the digests of parts the page holds already (`digests`
        of an earlier answer); a part unchanged since is left out and named in `same` (the settings alone are
        about half a megabyte, asked for every few seconds)."""
        folder = self._folder(name)
        try:
            return setting_texts.without_known(_trimmed(self._bot(name), have, ("settings",)), have)
        except (ArithmeticError, LookupError, TypeError, ValueError, AttributeError) as err:
            if have and "settings" in have:  # an open page keeps what it shows: this can be over in a moment
                return {"error": bots.UNREADABLE}
            return self._unreadable(folder, err) | {"settings": [], "settings_file": str(folder.settings)}
        except OSError as err:
            return {"error": bots.locked(err)}

    def _bot(self, name: str) -> dict[str, Any]:
        folder = self._folder(name)
        out = self._summary(folder)
        start = out["start"]
        out["transfer"] = {
            "choices": [] if start["done"] else bots.start_choices(self._runs, name),
            "note": "",
        }
        config = bots.listed_settings(folder)[0]  # the parse kept; None: `problem` says why
        out["settings"], out["settings_file"] = [], str(folder.settings)
        if config is not None:
            text = folder.settings.read_text(encoding="utf-8-sig")
            saved = out["saves"] > 0 and out["copy_so_far"] is None
            out["settings"] = _described(
                config, text, saved, _start_locks(start), self._project / "configs" / "presets"
            )
            out["multi_model"] = multimodel.live(folder, config)
            note = json.loads(folder.info.read_text(encoding="utf-8")).get("start_note", "")
            if not start["done"] and config.start_from.source and config.start_from.parts == "policy":
                out["transfer"]["note"] = note
        out["pending"] = dict(self._pending.get(name, {}))
        out["cautions"] = self._cautions(folder, name, out["pending"])
        # Compared with its settings file, so none while that cannot be read (they are kept).
        readable = config is not None
        out["reward_changes"] = self._reward_changes(folder, name) if readable else []
        out["start_changes"] = self._start_changes(folder, name) if readable else []
        out["lesson_changes"] = self._lesson_changes(folder, name) if readable else []
        out["notes"] = self._notes(folder)
        out["warnings"] = watchouts.view(folder)
        out["newest"] = bots.newest(folder)
        young = start["kind"] == "scratch" and out["agent_steps"] < FIRST_STEPS_END
        speed = float(out["steps_per_second"] or 0)
        out["first_steps"] = first_steps.view(folder, speed) if young else None
        out["wandb"] = bots.wandb_url(folder)
        out["report"] = folder.report.is_file()
        out["copy"] = bots.copy_view(folder)
        return out

    @_safe
    def console_text(self, name: str, after: int = 0) -> dict[str, Any]:
        """The bot's console after byte `after`. Not called `console`: pywebview's WebView2 window takes a
        call of that name as its own console forwarding and prints it, so it never came here."""
        folder = self._folder(name)
        text, end = read_console(folder.root, int(after))
        said = None if bots.running(folder) else bots.unsaid(folder)
        return {"text": text, "next": end} | ({"said": said.text} if said else {})

    # ---------- changes, applied only on Apply ----------
    @_safe
    def stage(self, name: str, path: str, value: Any) -> dict[str, Any]:
        """Keeps a change to setting `path` for Apply (nothing is written yet); refuses a value the setting
        cannot take, saying why."""
        folder = self._folder(name)
        config, problem = bots.listed_settings(folder)
        if config is None and folder.settings.is_file() and not problem.startswith("NitroLearn cannot open"):
            told = "The settings file has a mistake: fix that first (the top of this page says which)"
            return {"error": told}
        item = self._item(folder, path)
        if item is None:
            return {"error": f"there is no setting {path}"}
        if item["fixed"]:
            return {"error": item["why_fixed"]}
        try:
            converted = edits.convert(item, value)
        except edits.EditError as err:
            return {"error": f"{item['title'] or item['label']}: {err}"}
        with self._lock:
            pending = dict(self._pending.get(name, {}))
            if converted == describe.plain(item["value"]) and not path.startswith("start_from."):
                # Back to what the file says: nothing to apply (an Apply would restart a training bot).
                pending.pop(path, None)
            else:
                pending[path] = converted
            text = self._written(folder, name, pending)
            found = edits.issues(text, folder.settings, self._settings_dir(folder))
            mine = [issue for issue in found if path in issue.describe()] or found
            if mine:
                why = "; ".join(edits.said(issue, path) for issue in mine)
                also = self._needed_too(folder, name, path, pending, mine)
                return {"error": why, "pending": self._pending.get(name, {}), "also": also}
            self._pending[name] = pending
            self._keep_pending()
        cautions = self._cautions(folder, name, pending)
        return {"pending": pending} | ({"cautions": cautions} if cautions else {})

    def _needed_too(
        self, folder: RunFolder, name: str, path: str, pending: dict[str, Any], found: list[ConfigIssue]
    ) -> dict[str, Any]:
        """The other settings that make the refused change to `path` fit when they are set with it (path ->
        value); {} when none does, or when one of them cannot be changed."""
        also: dict[str, Any] = {}
        items = self._all_items(folder)
        for _ in range(4):  # what is needed can need something itself
            more = {p: v for p, v in edits.partners(found, path).items() if p not in also}
            if not more or any(p not in items or items[p]["fixed"] for p in more):
                return {}
            also |= more
            text = self._written(folder, name, pending | also)
            found = edits.issues(text, folder.settings, self._settings_dir(folder))
            if not found:
                return also
        return {}

    @_safe
    def stage_together(self, name: str, settings: dict[str, Any]) -> dict[str, Any]:
        """`stage` for settings (path -> value) that only fit together: all of them wait, or none."""
        folder = self._folder(name)
        items, values = self._all_items(folder), {}
        for path, value in settings.items():
            item = items.get(path)
            if item is None or item["fixed"]:
                return {"error": item["why_fixed"] if item else f"there is no setting {path}"}
            try:
                values[path] = edits.convert(item, value)
            except edits.EditError as err:
                return {"error": f"{item['title'] or item['label']}: {err}"}
        with self._lock:
            pending = {**self._pending.get(name, {}), **values}
            text = self._written(folder, name, pending)
            if found := edits.issues(text, folder.settings, self._settings_dir(folder)):
                path = next(iter(settings))
                return {"error": "; ".join(edits.said(issue, path) for issue in found)}
            self._pending[name] = {
                p: v for p, v in pending.items() if v != describe.plain(items[p]["value"]) or p not in values
            }
            self._keep_pending()
            pending = dict(self._pending[name])
        cautions = self._cautions(folder, name, pending)
        return {"pending": pending} | ({"cautions": cautions} if cautions else {})

    def _cautions(self, folder: RunFolder, name: str, pending: dict[str, Any]) -> dict[str, str]:
        """What to look at twice in the setting changes waiting for a bot (`edits.cautions`)."""
        now = bots.listed_settings(folder)[0] if pending else None
        if now is None:
            return {}
        try:
            text = self._written(folder, name, pending)
            then = parse_toml(text, NitroConfig, file=folder.settings, base_dir=self._settings_dir(folder))
        except (ConfigError, OSError, ValueError, KeyError):
            return {}  # Apply says what is wrong
        saves = len(folder.complete_checkpoints())
        return edits.cautions(now, then, pending, saves, machine.graphics_card())

    @_safe
    def unstage(self, name: str, path: str) -> dict[str, Any]:
        with self._lock:
            self._pending.get(name, {}).pop(path, None)
            self._keep_pending()
            pending = dict(self._pending.get(name, {}))
        cautions = self._cautions(self._folder(name), name, pending)
        return {"pending": pending} | ({"cautions": cautions} if cautions else {})

    @_safe
    def discard(self, name: str) -> dict[str, Any]:
        with self._lock:
            self._drop_all(name)
        return {"pending": {}}

    def _drop_all(self, name: str) -> None:
        for kept in self._waiting():
            kept.pop(name, None)
        self._keep_pending()

    def _waiting(self) -> tuple[dict[str, Any], ...]:
        """Everything kept by bot for the changes waiting for Apply."""
        lists = (self._reward_pending, self._start_pending, self._lesson_pending)
        return (self._pending, *lists, self._reward_base, self._start_base)

    # ---------- rewards ----------
    @_safe
    def rewards(self, name: str, seconds: float = 60.0, have: dict[str, str] | None = None) -> dict[str, Any]:
        """The bot's rewards as the editor shows them (with any waiting changes), the kinds of reward there
        are, and each reward's share of all reward paid over the last `seconds` of training. `have` as for
        `bot`: the kinds and their texts (most of the answer) are sent once while they stay the same."""
        folder = self._folder(name)
        out = self._reward_state(folder, name) | _reward_kinds()
        out["shares"] = rewards.shares(folder, float(seconds))
        out["layout"] = reward_layout.read(folder.root, self._reward_keys(folder, name))
        return _trimmed(out, have, _KINDS)

    @_safe
    def reward_kinds(self) -> dict[str, Any]:
        """The kinds of reward and their texts as `rewards` gives them, with their digests: the page asks for
        them in the background once a bot's page is open, so its Rewards tab does not wait for them."""
        return _trimmed(_reward_kinds(), None, _KINDS)

    @_safe
    def stage_rewards(self, name: str, entries: list[dict[str, Any]]) -> dict[str, Any]:
        """Keeps the edited rewards (each {"from": its place in the file or None, "view": ...}) for Apply.
        They are kept even with a problem (a reward is filled in one box at a time); Apply waits until
        fixed."""
        folder = self._folder(name)
        cleaned = [_entry(e) for e in entries]
        before, _ = rewards.read(self._whole(folder))
        if self._file_moved(name, "rewards", before):
            return {"error": f"{_FILE_MOVED['rewards']}. Press Use the file's first", "file_changed": True}
        if copies := rewards.added_copies(before, [e["view"] for e in cleaned]):
            titles = [copy.partition(":")[2] for copy in copies if copy.startswith("built:")]
            if titles:
                raise ValueError(
                    f"Two built rewards are called '{titles[0]}': give each built reward a title of its own"
                )
            listed = ", ".join(f"'{describe.label(copy)}'" for copy in copies)
            verb = "is" if len(copies) == 1 else "are"
            raise ValueError(
                f"{listed} {verb} already in this bot's rewards: a reward can be added only once"
            )
        with self._lock:
            if not rewards.changes(before, cleaned) and len(cleaned) == len(before):
                self._reward_pending.pop(name, None)
                self._reward_base.pop(name, None)
            else:
                self._reward_pending[name] = cleaned
                self._reward_base[name] = _plain(before)
            self._keep_pending()
        return self._reward_state(folder, name)

    @_safe
    def check_built(self, view: dict[str, Any]) -> dict[str, Any]:
        """A built reward as the editor shows it, checked as the settings check and the core will: its
        problems with their places, whether it is paid every step, how many numbers it remembers."""
        if not isinstance(view, dict):
            raise ValueError("a built reward's view is needed")
        return rewards.built_problems(view)

    @_safe
    def score_built(self, name: str, view: dict[str, Any], game: str) -> dict[str, Any]:
        """Tests one reward (as the editor shows it, saved or not) on a recorded game: `nitro score-replay`
        with that reward alone in place of the bot's; the game then opens as the recording
        `scored`, with the reward chart."""
        folder = self._folder(name)
        if not isinstance(view, dict) or not isinstance(view.get("name"), str):
            raise ValueError("a reward's view is needed")
        if view.get("name") == rewards.BUILT and (found := rewards.built_problems(view)["problems"]):
            return {"error": f"fix the reward first: {found[0]['message']}"}
        running = self._jobs.get(name, "watch")
        if running is not None and not running.done:
            return {"error": f"a game of {name} is being recorded already"}
        if not Path(game).is_file():
            return {"error": f"there is no file {game}"}
        tried = folder.root / "reward_test.rewards.toml"
        tried.write_text(rewards.written("", [{"from": None, "view": view}]), encoding="utf-8")
        args = ["score-replay", name, str(Path(game).resolve()), "--runs", str(self._runs), "--no-open"]
        self._jobs.start(name, "watch", [*args, "--rewards", str(tried)], folder.root)
        return {"started": True, "rewards": str(tried)}

    @_safe
    def reward_shares(self, name: str, seconds: float = 60.0) -> dict[str, Any]:
        return rewards.shares(self._folder(name), float(seconds))

    @_safe
    def try_rewards(self, name: str, agent_steps: int = reward_check.DEFAULT_STEPS) -> dict[str, Any]:
        """Plays the bot's newest save, learning nothing, with the rewards as the editor shows them (waiting
        changes in), and keeps what each would pay (`nitro reward-check`)."""
        folder = self._folder(name)
        if bots.running(folder) is not None:
            return {"error": f"{name} is training: stop it first (a check beside training would slow both)"}
        if not folder.complete_checkpoints():
            return {"error": f"{name} has no save yet: start it once ({_FIRST_SAVE})"}
        if busy := self._busy(name) or self._ladder_busy():
            return {"error": busy}
        checks = folder.root / reward_check.CHECKS
        checks.mkdir(parents=True, exist_ok=True)
        tried = checks / f"{time.strftime('%Y%m%d-%H%M%S')}.rewards.toml"
        tried.write_text(self._written(folder, name), encoding="utf-8")
        steps = str(max(1, int(agent_steps)))
        args = ["reward-check", name, "--runs", str(self._runs), "--rewards", str(tried), "--steps", steps]
        args += ["--out", str(self._tried_result(tried))]
        self._jobs.start(name, "check", args, folder.root)
        return {"started": True}

    @staticmethod
    def _tried_result(tried: Path) -> Path:
        """Where the result of a check of the rewards in `tried` is kept: beside them, under their name."""
        return tried.with_name(tried.name.removesuffix(".rewards.toml") + ".json")

    def _rewards_changed(self, folder: RunFolder, name: str, result: dict[str, Any]) -> bool:
        """Whether the rewards (waiting changes in) are others than those `result` tried."""
        for tried in (folder.root / reward_check.CHECKS).glob("*.rewards.toml"):
            if self._tried_result(tried).name == result.get("file"):
                then, _ = rewards.read(tried.read_text(encoding="utf-8-sig"))
                now, _ = rewards.read(self._written(folder, name))
                return bool(rewards.canon(then) != rewards.canon(now))
        return False  # not known: a check from the command line, or of an older NitroLearn

    @_safe
    def reward_check(self, name: str) -> dict[str, Any]:
        """The newest check of rewards on the frozen bot: playing (with its progress), its result, or why the
        last one failed."""
        folder = self._folder(name)
        job = self._jobs.get(name, "check")
        playing = job is not None and not job.done
        newest = reward_check.newest(folder)
        out: dict[str, Any] = {"playing": playing, "result": None, "progress": None, "error": ""}
        if newest is not None and newest.get("finished"):
            out["result"] = newest
        elif newest is not None and playing:
            out["progress"] = newest.get("done", 0) / max(newest.get("rounds", 1), 1)
        elif newest is not None:
            out["result"] = _newest_finished(folder)  # a check stopped part-way leaves the one before
        if out["result"]:
            out["changed"] = self._rewards_changed(folder, name, out["result"])
        if playing and job is not None:
            out["seconds"] = time.time() - job.started
            if out["progress"]:  # the time left, from how long the rounds so far took (setting up included)
                out["seconds_left"] = out["seconds"] * (1 - out["progress"]) / out["progress"]
        if job is not None and job.done and job.stopped:
            out["stopped"] = True
        elif job is not None and job.done and job.code != 0:
            text, _ = read_console(folder.root, 0)
            last = text.rsplit("$ nitro reward-check", 1)[-1].partition("\n")[2]
            out |= ending(job, name, last).view()
        return out

    @staticmethod
    def _whole(folder: RunFolder) -> str:
        """The bot's settings file, refused (ConfigError, naming the line) while it cannot be read as one: its
        rewards and starts are not known then, and nothing may be staged against an empty list."""
        text = folder.settings.read_text(encoding="utf-8-sig")
        written_values(text, folder.settings)
        return text

    def _reward_state(self, folder: RunFolder, name: str) -> dict[str, Any]:
        before, in_file = rewards.read(self._whole(folder))
        entries = self._reward_pending.get(name)
        moved = self._file_moved(name, "rewards", before)
        if entries is None or moved:  # an empty list waiting is every reward removed
            entries = [{"from": i, "view": v} for i, v in enumerate(before)]
        found = edits.issues(self._written(folder, name), folder.settings, self._settings_dir(folder))
        per_reward: dict[int, list[str]] = {}
        general, paths = [], []
        for issue in found:
            match = re.match(r"^rewards\[(\d+)\]\.?(.*)$", issue.path)
            if match:
                i = int(match.group(1))
                view = entries[i]["view"] if i < len(entries) else {}
                kind = str(view.get("name"))
                called = {p: rewards.setting_label(kind, p) for p in view.get("params") or {}}
                per_reward.setdefault(i, []).append(_field_problem(match.group(2), issue.message, called))
            else:
                general.append(problems.about(issue.path, issue.message))
                paths.append(issue.path if describe.title(issue.path) else "")
        labels = rewards.labels([e["view"] for e in entries])
        return {
            "rewards": [
                {**entry, "label": labels[i], "problems": per_reward.get(i, [])}
                for i, entry in enumerate(entries)
            ],
            "original": before,
            "in_file": in_file,
            "changes": rewards.changes(before, entries) if name in self._reward_pending else [],
            "file_changed": _FILE_MOVED["rewards"] if moved else "",
            "general": general,
            "general_paths": paths,
            "pending": name in self._reward_pending,
            "duplicates": rewards.duplicates([e["view"] for e in entries]),
        }

    def _reward_keys(self, folder: RunFolder, name: str) -> list[str]:
        """The keys (reward_layout.keys) of the bot's rewards in its settings file and in its waiting
        changes."""
        before, _ = rewards.read(folder.settings.read_text(encoding="utf-8-sig"))
        waiting = self._reward_pending.get(name) or []
        return reward_layout.keys(rewards.key_name(view) for view in before) + reward_layout.keys(
            rewards.key_name(entry["view"]) for entry in waiting
        )

    @_safe
    def set_reward_layout(self, name: str, layout: Any) -> dict[str, Any]:
        """Keeps how the Rewards tab lays out the bot's rewards (folders and order, reward_layout): a view
        only, kept in the bot's folder, so it needs no Apply and leaves the settings file as it is."""
        folder = self._folder(name)
        return {"layout": reward_layout.write(folder.root, layout, self._reward_keys(folder, name))}

    def _reward_changes(self, folder: RunFolder, name: str) -> list[str]:
        entries = self._reward_pending.get(name)
        if entries is None:
            return []
        before, _ = rewards.read(folder.settings.read_text(encoding="utf-8-sig"))
        if self._file_moved(name, "rewards", before):
            return [_FILE_MOVED["rewards"]]
        return rewards.changes(before, entries) or ["rewards: reordered"]

    def _written(self, folder: RunFolder, name: str, pending: dict[str, Any] | None = None) -> str:
        """The bot's settings file as Apply would write it: the waiting setting and reward changes in."""
        text = in_file = folder.settings.read_text(encoding="utf-8-sig")
        changes = self._pending.get(name, {}) if pending is None else pending
        if changes:
            text = edits.written(text, changes)
        if name in self._reward_pending and not self._file_moved(name, "rewards", rewards.read(in_file)[0]):
            text = rewards.written(text, self._reward_pending[name])
        if name in self._start_pending and not self._file_moved(name, "starts", starts.read(in_file)[0]):
            text = starts.written(text, self._start_pending[name])
        if name in self._lesson_pending:
            text = lesson_tab.written(text, self._lesson_pending[name])
        return text

    # ---------- lessons from specialists ----------
    @_safe
    def lessons(self, name: str) -> dict[str, Any]:
        """The bot's lessons as the editor shows them (waiting changes in), the packages there are and
        whether each can teach this bot, and where its lessons stand in training."""
        folder = self._folder(name)
        out = self._lesson_state(folder, name)
        try:
            config: NitroConfig | None = folder.load_settings()
        except ConfigError:
            config = None
        out["packages"] = lesson_tab.packages(config)
        out["fields"] = lesson_tab.fields()
        out["guide"] = guide.under("lesson.")
        out["progress"] = lesson_tab.progress(folder.root)
        if config is not None:
            env = config.env
            out["game"] = {"tick_skip": env.tick_skip, "team_size": env.team_size, "opponents": env.opponents}
        return out

    @_safe
    def lesson_progress(self, name: str) -> dict[str, Any]:
        """Only where the bot's lessons stand (redrawn while the tab is open)."""
        return {"progress": lesson_tab.progress(self._folder(name).root)}

    @_safe
    def stage_lessons(self, name: str, entries: list[dict[str, Any]]) -> dict[str, Any]:
        """Keeps the edited lessons (each {"from": its place in the file or None, "view": ...}) for Apply."""
        folder = self._folder(name)
        cleaned = [_lesson_entry(e) for e in entries]
        before = lesson_tab.read(folder.settings.read_text(encoding="utf-8-sig"))
        with self._lock:
            if not lesson_tab.changes(before, cleaned) and len(cleaned) == len(before):
                self._lesson_pending.pop(name, None)
            else:
                self._lesson_pending[name] = cleaned
            self._keep_pending()
        return self._lesson_state(folder, name)

    def _lesson_state(self, folder: RunFolder, name: str) -> dict[str, Any]:
        before = lesson_tab.read(folder.settings.read_text(encoding="utf-8-sig"))
        entries = self._lesson_pending.get(name) or [{"from": i, "view": v} for i, v in enumerate(before)]
        text = self._written(folder, name)
        found = edits.issues(text, folder.settings, self._settings_dir(folder))
        per_lesson: dict[int, list[str]] = {}
        try:  # the settings check's warning about copying that can overwrite the bot
            warned = [] if found else folder.load_settings(text=text).lesson_advice()
        except ConfigError:
            warned = []
        for i, note in warned:
            per_lesson.setdefault(i, []).append(f"Warning (Apply still works): {note}")
        general = []
        for issue in found:
            match = re.match(r"^lessons\[(\d+)\]\.?(.*)$", issue.path)
            if match:
                where = describe.label(match.group(2)) if match.group(2) else ""
                per_lesson.setdefault(int(match.group(1)), []).append(
                    f"{where}: {issue.message}" if where else issue.message
                )
            elif issue.path == "lessons":
                general.append(issue.message)
        return {
            "lessons": [{**entry, "problems": per_lesson.get(i, [])} for i, entry in enumerate(entries)],
            "original": before,
            "changes": lesson_tab.changes(before, entries) if name in self._lesson_pending else [],
            "general": general,
            "pending": name in self._lesson_pending,
        }

    def _lesson_changes(self, folder: RunFolder, name: str) -> list[str]:
        entries = self._lesson_pending.get(name)
        if entries is None:
            return []
        before = lesson_tab.read(folder.settings.read_text(encoding="utf-8-sig"))
        return lesson_tab.changes(before, entries) or ["lessons: reordered"]

    def _lesson_problems(self, folder: RunFolder, text: str) -> list[str]:
        """Why a lesson in `text` cannot teach this bot: its package is missing, unchecked or too big."""
        config = parse_toml(text, NitroConfig, file=folder.settings, base_dir=self._settings_dir(folder))
        found = []
        for lesson in config.active_lessons:
            try:
                package = specialist.load(lesson.specialist)
            except specialist.PackageError as err:
                found.append(problems.plain_words(str(err)) or problems.from_error(err).text)
                continue
            found += [f"lesson {package.name}: {p}" for p in lesson_tab.fit(package, config)["problems"]]
        return found

    # ---------- game starts (state setters) ----------
    @_safe
    def starts(self, name: str) -> dict[str, Any]:
        """The bot's game starts as the editor shows them (waiting changes in) and the kinds there are."""
        out = self._start_state(self._folder(name), name)
        out["catalog"] = starts.catalog()
        out["new_share"] = starts.NEW_SHARE
        out["guide"] = guide.under("start.")
        return out

    @_safe
    def stage_starts(self, name: str, entries: list[dict[str, Any]]) -> dict[str, Any]:
        """Keeps the edited starts (each {"from": its place in the file or None, "view": ...}) for Apply."""
        folder = self._folder(name)
        cleaned = [_entry(e) for e in entries]
        before, _ = starts.read(self._whole(folder))
        if self._file_moved(name, "starts", before):
            return {"error": f"{_FILE_MOVED['starts']}. Press Use the file's first", "file_changed": True}
        with self._lock:
            if not starts.changes(before, cleaned) and len(cleaned) == len(before):
                self._start_pending.pop(name, None)
                self._start_base.pop(name, None)
            else:
                self._start_pending[name] = cleaned
                self._start_base[name] = _plain(before)
            self._keep_pending()
        return self._start_state(folder, name)

    def _start_state(self, folder: RunFolder, name: str) -> dict[str, Any]:
        before, in_file = starts.read(self._whole(folder))
        entries = self._start_pending.get(name)
        moved = self._file_moved(name, "starts", before)
        if entries is None or moved:  # an empty list waiting is every start removed
            entries = [{"from": i, "view": v} for i, v in enumerate(before)]
        found = edits.issues(self._written(folder, name), folder.settings, self._settings_dir(folder))
        per_start: dict[int, list[str]] = {}
        general = []
        for issue in found:
            match = re.match(r"^state_setters\[(\d+)\]\.?(.*)$", issue.path)
            if match:
                per_start.setdefault(int(match.group(1)), []).append(
                    _field_problem(match.group(2), issue.message, starts.LABELS)
                )
            elif issue.path.startswith("state_setters"):
                general.append(issue.message)
        shares = starts.shares([e["view"] for e in entries])
        return {
            "starts": [
                {**entry, "share": shares[i], "problems": per_start.get(i, [])}
                for i, entry in enumerate(entries)
            ],
            "original": before,
            "in_file": in_file,
            "changes": starts.changes(before, entries) if name in self._start_pending else [],
            "file_changed": _FILE_MOVED["starts"] if moved else "",
            "general": general,
            "pending": name in self._start_pending,
        }

    def _start_changes(self, folder: RunFolder, name: str) -> list[str]:
        entries = self._start_pending.get(name)
        if entries is None:
            return []
        before, _ = starts.read(folder.settings.read_text(encoding="utf-8-sig"))
        if self._file_moved(name, "starts", before):
            return [_FILE_MOVED["starts"]]
        return starts.changes(before, entries) or ["starts: reordered"]

    @_safe
    def apply(self, name: str) -> dict[str, Any]:
        """Writes the waiting changes into the bot's settings file. A training bot saves, stops and carries on
        with them; a stopped bot just keeps them for its next start. New rewards for a bot not started yet
        that takes everything from another bot switch it to that bot's policy only (`switched` says so)."""
        folder = self._folder(name)
        if goback.going_on(folder.root):  # its settings file may be on its way back too
            return {"error": goback.refusal(folder.root)}
        if why := goback.unfinished(folder.root):
            return {"error": f"{why}: finish that first (Saves, on its Overview tab)"}
        under_way = self._starting(name) or name in self._applying
        if under_way and bots.running(folder) is None:  # it may have read its settings already
            return {
                "error": f"{name} is just starting. Your changes keep waiting: press Apply once it trains"
            }
        with self._lock:
            pending = self._pending.get(name, {})
            reward_changes = (
                self._reward_changes(folder, name)
                + self._start_changes(folder, name)
                + self._lesson_changes(folder, name)
            )
            if not pending and not reward_changes:
                return {"applied": 0}
            if late := self._fixed_meanwhile(folder, pending):
                return {"error": late}
            for what, tab in (("rewards", "Rewards"), ("starts", "Starts")):
                if _FILE_MOVED[what] in reward_changes:
                    return {"error": f"{_FILE_MOVED[what]}. Open the {tab} tab and press Use the file's"}
            switch, switched = self._new_rewards_switch(folder, name, pending)
            changes = {**pending, **switch}
            info = json.loads(folder.info.read_text(encoding="utf-8"))
            moved = "start_from" in info and any(path.startswith("start_from.") for path in changes)
            if moved:
                # A transfer kept in run.json (nitro train --from) moves into the file with
                # the change, so the file alone says where the bot starts from.
                given = {f"start_from.{key}": value for key, value in info.pop("start_from").items()}
                changes = {**given, **changes}
            text = self._written(folder, name, changes)
            issues = edits.issues(text, folder.settings, self._settings_dir(folder))
            found = [problems.about(issue.path, issue.message) for issue in issues]
            if not found and name in self._lesson_pending:
                found = self._lesson_problems(folder, text)
            if found:
                return {"error": "fix these first: " + "; ".join(found)}
            before = folder.settings.read_text(encoding="utf-8-sig")
            changed_at = folder.settings.stat().st_mtime
            edits.save(folder.settings, text)
            self._keep_state(folder, before, text, changed_at)
            if switched:
                info["start_note"] = switched
            if moved or switched:
                edits.save(folder.info, json.dumps(info))
            count = len(pending) + len(reward_changes)
            self._drop_all(name)
        restarting = bots.running(folder) is not None
        self._undo.pop(name, None)
        if not restarting and not moved and not switched:
            self._undo[name] = (before, text)
        if restarting:
            # The trainer starts itself again after its save (nitro.cli._run), so closing this window in
            # between cannot leave it stopped; Stop meanwhile cancels that.
            self._applying[name] = {"text": "Saving, then starting again with the changes", "at": time.time()}
            (folder.root / bots.STOP_REQUEST).write_text("apply\n", encoding="utf-8")
        out: dict[str, Any] = {"applied": count, "restarting": restarting}
        if switched:
            out["switched"] = switched
        if name in self._undo:
            out["undo"] = True
        elif restarting and (back := settings_kept.before_last(folder.root, text)) is not None:
            out["back"] = back
        return out

    def _fixed_meanwhile(self, folder: RunFolder, pending: dict[str, Any]) -> str:
        """Why waiting changes cannot be applied any more: the bot has made its first save since."""
        if not pending or not folder.complete_checkpoints():
            return ""
        items = self._all_items(folder)
        late = [items[path] for path in pending if path in items and items[path]["fixed"]]
        if not late:
            return ""
        names = ", ".join(item["title"] or item["label"] for item in late)
        them = "this change" if len(late) == 1 else "these changes"
        return (
            f"{folder.root.name} has made its first save since, and its network cannot take {them} any more: "
            f"{names}. Press Review, undo {them}, then Apply the rest. A new bot can have them"
        )

    @_safe
    def undo_apply(self, name: str) -> dict[str, Any]:
        """Takes the last Apply of a stopped bot back: its settings file is again as it was, comments and all.
        Refused once the bot started, or the file was changed since."""
        folder = self._folder(name)
        with self._lock:
            before, after = self._undo.get(name, ("", ""))
            if not after:
                return {"error": "There is nothing to take back any more"}
            if bots.running(folder) is not None or self._busy(name):
                return {"error": f"{name} runs with these settings now: change them back and press Apply"}
            if folder.settings.read_text(encoding="utf-8-sig") != after:
                return {"error": "The settings file was changed since, so nothing was taken back"}
            edits.save(folder.settings, before)
            settings_kept.drop_last(folder.root, after)
            self._undo.pop(name)
        return {"undone": name}

    def _new_rewards_switch(
        self, folder: RunFolder, name: str, pending: dict[str, Any]
    ) -> tuple[dict[str, Any], str]:
        """With changed rewards, a bot not started yet that takes everything (or, the matching parts)
        from another bot takes only its policy instead: the other bot's value network learned what its own
        rewards are worth. A "matching" bot whose model.value is not the other's keeps "matching" (the policy
        alone would not fit). Nothing changes when the user set that choice in this same Apply."""
        if not self._reward_changes(folder, name) or "start_from.parts" in pending:
            return {}, ""
        if folder.complete_checkpoints() or bots.running(folder) is not None:
            return {}, ""  # it has its own networks, or took the other bot's already
        try:
            config = folder.load_settings(text=self._written(folder, name, pending))
        except ConfigError:
            return {}, ""  # Apply refuses it and says why
        start = config.start_from
        if not start.source or start.parts not in ("all", "matching") or config.pretrain.enabled:
            return {}, ""
        who = bots.find_source(start.source, start.at, self._runs)["source"]
        after = " Change this in its Settings tab (Start from another bot) if you like."
        if start.parts == "matching":
            theirs = bots.source_setting(start.source, start.at, self._runs, "model.value")
            if theirs is not None and list(theirs) != list(config.model.value):  # "policy" refuses it
                return {}, ""
        note = (
            f"The rewards changed, so {name} will take only {who}'s policy, with a fresh value network "
            f"({who}'s learned what the old rewards are worth)."
        )
        return {"start_from.parts": "policy"}, note + after

    # ---------- copying replays while training ([replay_mix]) ----------
    @_safe
    def replay_mix(self, name: str) -> dict[str, Any]:
        """The Replays in training tab: where the copy steps' replays come from and how many there are (with
        the waiting changes in), the settings check's advice about them, their explanations, and the run's
        newest copy steps. Its settings themselves are the bot's (`bot`), changed with `stage` and Apply."""
        folder = self._folder(name)
        try:
            config = folder.load_settings(text=self._written(folder, name))
        except ConfigError:  # a waiting change with a problem: what the file says
            config = folder.load_settings()
        return {
            "sources": replay_tab.sources(config),
            "advice": [problems.plain_words(note) for note in config.advice() if "replay_mix" in note],
            "guide": guide.under("replay_mix."),
            "progress": replay_tab.progress(folder),
        }

    @_safe
    def replay_mix_progress(self, name: str) -> dict[str, Any]:
        """Only the run's newest copy steps (redrawn while the tab is open)."""
        return {"progress": replay_tab.progress(self._folder(name))}

    @_safe
    def choose_replay_folder(self) -> dict[str, Any]:
        """Asks for a folder of replays (the replay copy's card)."""
        if self._window is None:
            return {"error": "no window to ask from"}
        import webview

        chosen = self._window.create_file_dialog(webview.FileDialog.FOLDER)
        if not chosen:
            return {"cancelled": True}
        return {"folder": str(Path(chosen[0]))}

    @_safe
    def count_replays(self, folders: list[str], converted: bool = False) -> dict[str, Any]:
        """How many replays (.replay files) each folder holds, as the copy looks for them (not in folders
        inside it), and in all, a name in two folders counted once. With `converted`, the converted games a
        download brought count too, as the copy takes them, and `left_out` says how many others are there."""
        from nitro import replays

        default = not folders
        if default:  # none chosen: the game's own folders, as the copy takes them
            folders = [str(f) for f in replays.game_folders(replays.documents())]
        counts, names = [], set()
        for folder in folders:
            path = Path(folder)
            found = {p.stem for p in path.glob("*.replay")} if path.is_dir() else set()
            if converted:
                found |= {replays.game_of(p) for p in replays.downloaded_in(path)}
            counts.append({"folder": folder, "replays": len(found), "missing": not path.is_dir()})
            names.update(found)
        left_out = replays.left_out([Path(f) for f in folders], names) if converted else 0
        return {"folders": counts, "total": len(names), "left_out": left_out, "default": default}

    @_safe
    def start(self, name: str) -> dict[str, Any]:
        with self._start_lock:
            return self._start(name)

    def _start(self, name: str) -> dict[str, Any]:
        folder = self._folder(name)
        if (state := bots.running(folder)) is not None:
            self._note_running(name, state)
            busy = goback.refusal(folder.root) if goback.going_on(folder.root) else ""
            return {"error": busy or f"{name} is already training"}
        if keeper.alive(folder):
            return {"error": f"{name} starts again by itself in a moment (auto restart); Stop stops it"}
        ready_bot.keep_original(folder)  # one added before NitroLearn did this
        if busy := self._busy(name):
            return {"error": busy}
        if busy := self._ladder_busy():
            return {"error": busy, "actions": [{"do": "open_ladder", "label": "Open the Ladder"}]}
        if self._changes_wait(name):
            return {"error": "changes are waiting: press Apply or Discard first"}
        if bots.blank(folder.settings) or bots.lost_info(folder):  # it would train with every default
            parts = bots.problem_parts(folder, bots.damaged(folder))
            return problems.Problem(bots.damaged(folder), "", parts["problem_actions"]).view()
        if (config := bots.listed_settings(folder)[0]) is not None and (stop := _no_arena(config, name)):
            return stop
        self._undo.pop(name, None)
        self._jobs.start(name, "train", ["resume", name, "--runs", str(self._runs)], folder.root)
        return {"started": True}

    def _changes_wait(self, name: str) -> bool:
        waiting = (self._reward_pending, self._start_pending, self._lesson_pending)
        return bool(self._pending.get(name)) or any(name in kind for kind in waiting)

    @staticmethod
    def _restart_problem(folder: RunFolder, since: float) -> str:
        """Why the trainer did not start again after an Apply, once that is known: it stopped with a
        problem instead of saving, or it started again and that start ended before training."""
        try:
            outcome = json.loads((folder.root / bots.APPLY_RESTART).read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return ""
        at = float(outcome.get("at", 0))
        if at < since or bots.running(folder) is not None:
            return ""
        if not outcome.get("restarted"):
            return (
                f"It saved the changes but did not start again: {outcome.get('why', 'see its Console tab')}"
            )
        if time.time() - at > RESTART_GRACE:
            return (
                "It saved and started again with the changes, but that start ended before training (its "
                "Console tab says why); press Start to try again"
            )
        return ""

    def _starting(self, name: str) -> bool:
        """Whether a start made here is under way: its trainer still loads."""
        train = self._jobs.get(name, "train")
        return train is not None and not train.done and not train.seen_running

    def _busy(self, name: str) -> str:
        """Why `name` cannot start now though nothing trains: a start under way (a double click, or a trainer
        still loading), its restart after an Apply, or a check of rewards playing. A trainer seen
        training whose process is only ending (its running.json already gone) does not count."""
        if self._starting(name):
            return f"{name} is starting already"
        check = self._jobs.get(name, "check")
        if check is not None and not check.done:
            return f"{name} is trying rewards; wait until that is done"
        if tool := self._tool_busy(name):
            return tool
        return f"{name} is starting again with the applied changes" if name in self._applying else ""

    def _note_running(self, name: str, state: dict[str, Any] | None) -> None:
        train = self._jobs.get(name, "train")
        if (
            state
            and train is not None
            and (state.get("pid") == train.process.pid or (train.token and state.get("job") == train.token))
        ):
            train.seen_running = True

    @_safe
    def stop(self, name: str) -> dict[str, Any]:
        folder = self._folder(name)
        if (state := bots.running(folder)) is None:
            if keeper.alive(folder):  # waiting to start again after a crash (run.auto_restart)
                (folder.root / bots.STOP_REQUEST).write_text("stop\n", encoding="utf-8")
                return {"stopping": True}
            train = self._jobs.get(name, "train")
            if train is not None and self._starting(name):  # it loads: PyTorch, its save, its replays
                bots.ask_to_stop_start(folder, train.token)
                self._stopping[name] = time.time()
                return {"stopping": True}
            return {"error": f"{name} is not training"}
        self._note_running(name, state)
        self._applying.pop(name, None)  # the trainer then saves and stops, without starting again
        (folder.root / bots.STOP_REQUEST).write_text("stop\n", encoding="utf-8")
        self._stopping[name] = time.time()
        return {"stopping": True}

    # ---------- deleting and renaming a bot ----------
    def _in_use(self, name: str) -> str:
        """Why the files of the bot `name` must stay where they are now: it trains, or a command
        of its runs ("" when nothing uses them)."""
        folder = self._folder(name)
        if busy := self._ladder_busy():
            return busy
        if bots.running(folder) is not None:
            return goback.refusal(folder.root) or f"{name} is training: stop it first"
        if left := self._left_busy(name):
            return left
        if self._jobs.active(name) or self._busy(name):
            return f"{name} is busy with something you started: wait until that is done"
        live = self._live
        if live is not None and live.bot == name and live.process.poll() is None:
            return f"{name} is playing live in the viewer: close the viewer first"
        return ""

    def _held(self, name: str) -> str:
        """Why the bot `name` cannot be deleted or renamed now: it is in use, or another bot needs it by its
        name ("" when nothing holds it)."""
        if used := self._in_use(name):
            return used
        for other in bots.bot_folders(self._runs):
            if other.root.name == name or other.complete_checkpoints():
                continue
            start = bots.summary(other)["start"]
            if start["kind"] == "from" and start["source"] == name:
                return (
                    f"{other.root.name} will start from {name}'s networks and has not started yet: start it "
                    f"first, or switch its transfer learning off in its Settings tab"
                )
        return ""

    def _delete_folder(self, folder: Path) -> None:
        careful.delete_folder(folder, self._runs / ".dashboard", later=True)

    def _clear_deleted(self) -> None:
        """Empties what a delete could not empty before (`_delete_folder`)."""
        careful.clear_deleted(self._runs / ".dashboard", self._project / "bots")

    @_safe
    def rename_bot(self, name: str, new_name: str) -> dict[str, Any]:
        """Renames the bot `name` (its folder in the runs folder) to `new_name` while it is not training.
        Its RLBot bot keeps the folder and name it was made with."""
        folder = self._folder(name)
        new_name = (new_name or "").strip()
        if new_name == name:
            return {"renamed": name}
        same = new_name.lower() == name.lower() and (self._runs / new_name).exists()
        if same and (self._runs / new_name).samefile(folder.root) and not name_problem(new_name):
            pass  # only its capitals change, which Windows takes for the same name
        else:
            self._check_new_name(new_name)
        if held := self._held(name):
            return {"error": held}
        target = self._runs / new_name
        folder.root.rename(target)
        deleted_bots.moved_to(RunFolder(target), folder.root)
        self._forget_waiting(new_name)
        with self._lock:
            for kept in self._waiting():
                if name in kept:
                    kept[new_name] = kept.pop(name)
            self._undo.pop(name, None)
            self._keep_pending()
        self._forget_waiting(name)
        self._folder_renamed(name, new_name)
        note = self._ladder_renamed(name, new_name)
        return {"renamed": new_name} | ({"note": note} if note else {})

    @_safe
    def new_bot(self, name: str, preset: str, start_from: str = "") -> dict[str, Any]:
        """A new bot from one of the presets (the full new-bot form comes next), trained from
        scratch or from another bot's networks (transfer learning)."""
        self._check_new_name(name)
        presets = {p["name"]: p["path"] for p in self._presets()}
        if preset not in presets:
            return {"error": f"there is no preset called {preset}"}
        args = ["train", presets[preset], "--name", name, "--runs", str(self._runs)]
        if start_from:
            self._folder(start_from)
            args += ["--from", start_from]
        if busy := self._ladder_busy():
            return {"error": busy}
        self._forget_waiting(name)
        self._jobs.start(name, "train", args, self._runs / name)
        return {"started": True, "name": name}

    @_safe
    def multi_model_bots(self, base: str = "") -> dict[str, Any]:
        """The user's bots as possible models of a multi-model bot playing `base`'s game: each one's kind,
        size and game, and any problem it would have, in plain words."""
        return multimodel.candidates(self._runs, base)

    @_safe
    def create_multi_model(self, name: str, form: dict[str, Any]) -> dict[str, Any]:
        """A new multi-model bot from the form (its models, the bot whose game and rewards it plays, the
        selector's size and settings), not started yet."""
        self._check_new_name(name)
        return multimodel.create(self._runs, name, form)

    @_safe
    def settings_sources(self) -> dict[str, Any]:
        """What a new bot can start from: the presets, my-settings files and settings files in the library."""
        return {"sources": resources.settings_sources(self._project, self._library)}

    @_safe
    def wizard(self, preset: str) -> dict[str, Any]:
        """The new-bot form's questions for a starting settings file (a preset's name or a source's id), each
        with that file's value, its explanation and its choices."""
        file, config, text = self._preset(preset)
        items = _items(describe.describe(config, text, locked=False))
        asked = {p for p in items if p not in _WIZARD_WHEN_SET or items[p]["value"] not in (None, "", [])}
        steps = [
            {"title": title, "about": about, "items": [items[path] for path in paths if path in asked]}
            for title, about, paths in WIZARD
        ]
        return {
            "preset": preset,
            "team_size": config.env.team_size,
            "steps": steps,
            "file": str(file),
            "about": resources.describe_settings(config),
        }

    @_safe
    def check_bot(self, preset: str, values: dict[str, Any]) -> dict[str, Any]:
        """The new-bot form's values checked as Make would check them, making nothing: each step's Next asks,
        so a mistake is shown on its own step."""
        errors = self._bot_changes(preset, values)[3]
        return {"errors": errors} if errors else {}

    @_safe
    def create_bot(self, name: str, preset: str, values: dict[str, Any]) -> dict[str, Any]:
        """A new bot from `preset` with the form's `values` (setting path -> what was typed), not started yet,
        so its rewards can be set up first. Its settings file keeps the preset's comments."""
        self._check_new_name(name)
        file, text, changes, errors, adjusted = self._bot_changes(preset, values)
        if errors:
            return {"errors": errors}
        made = edits.written(text, changes)
        self._forget_waiting(name)
        folder = RunFolder(self._runs / name)
        try:
            folder.root.mkdir(parents=True)  # refuses one that is there: a failure clears only its own
        except FileExistsError:  # pressed twice: the other one made it
            return {"error": f"there is already a bot called {name}"}
        try:
            folder.checkpoints.mkdir()
            edits.save(folder.settings, made)
            info = new_run_info(settings_dir=str(file.resolve().parent), made_from=file.name)
            folder.info.write_text(json.dumps(info), encoding="utf-8")
        except BaseException:  # half a bot would not show, and its name would be taken
            shutil.rmtree(folder.root, ignore_errors=True)
            raise
        advice = [problems.plain_words(note) for note in folder.load_settings().advice()]
        return {"made": name, "changes": changes, "adjusted": adjusted, "advice": advice}

    @_safe
    def gigalearn_plan(self, checkpoint: str, project: str) -> dict[str, Any]:
        """What importing this GigaLearn bot would bring over, without writing anything (the New bot page)."""
        from nitro import gigalearn_import as gi

        plan = gi.plan_import(Path(checkpoint), Path(project) if project else None)
        return plan_view(plan, plan.steps)

    @_safe
    def import_gigalearn(self, checkpoint: str, project: str, name: str) -> dict[str, Any]:
        """Makes bot `name` from a GigaLearn bot (`nitro import-gigalearn`), not started yet; the report says
        what came over, and why when nothing was made."""
        from nitro.gigalearn_import import import_bot

        self._check_new_name(name)
        self._forget_waiting(name)
        report = import_bot(
            Path(checkpoint), Path(project) if project else None, name, self._runs, say=lambda _: None
        )
        view = plan_view(report.plan, report.agent_steps, report.parity)
        return {**view, "made": name} if report.run is not None else {**view, "refused": True}

    def _bot_changes(
        self, preset: str, values: dict[str, Any]
    ) -> tuple[Path, str, dict[str, Any], dict[str, str], list[str]]:
        """The settings file a new bot starts from, its text, the form's changes to it, the form's mistakes
        (setting path -> why) and what was adjusted to fit."""
        file, config, text = self._preset(preset)
        items = _items(describe.describe(config, text, locked=False))
        changes: dict[str, Any] = {}
        errors: dict[str, str] = {}
        for path, raw in (values or {}).items():
            item = items.get(path)
            if item is None:
                errors[path] = f"there is no setting {path}"
                continue
            try:
                value = edits.convert(item, raw)
            except edits.EditError as err:
                errors[path] = f"{item['label']}: {err}"
                continue
            if value != describe.plain(item["value"]):
                changes[path] = value
        adjusted = []
        tick_skip = changes.get("env.tick_skip")
        if tick_skip is not None and "env.action_delay" not in changes:
            delay = items["env.action_delay"]["value"]
            if delay >= tick_skip:  # the delay must stay below the tick skip; new bots use 1
                changes["env.action_delay"] = min(NEW_ACTION_DELAY, tick_skip - 1)
                adjusted.append(f"Action delay set to {changes['env.action_delay']}, below the tick skip.")
        sizes = {
            key: changes.get(f"model.{key}", getattr(config.model, key))
            for key in ("shared", "policy", "value")
        }
        precision_asked = "run.precision" in (values or {})
        if not precision_asked and config.run.precision == "fp32" and large_networks(**sizes):
            # Big networks: FP16 trained about twice as fast and learned as well.
            changes["run.precision"] = "fp16"
            note = "NitroLearn turned on what suits a brain this big: it trains about twice as fast"
            norm_ok = config.model.layer_norm and config.model.activation in ("relu", "leaky_relu")
            if norm_ok and "model.fused_norm" not in (values or {}):
                changes["model.fused_norm"] = True
            if machine.graphics_card() is not False:  # a processor trains in full precision whatever it says
                adjusted.append(note + ". You can change it in the Settings tab before its first save.")
        elif not precision_asked and file.parent == self._project / "configs" / "presets":
            other = changes.get("start_from.run", config.start_from.run) and changes.get(
                "start_from.enabled", config.start_from.enabled
            )
            if fast := machine.new_bot_precision(config, list(sizes.values()), bool(other)):
                changes["run.precision"] = fast
                adjusted.append(
                    "Half precision (FP16): RTX cards train about 1.2 to 1.5 times as fast with it, and "
                    "no difference was seen in what the bot learned. You can change it in the Settings tab "
                    "before its first save."
                )
        encoder = changes.get("model.encoder", config.model.encoder)
        if (
            encoder == "attention"
            and not config.model.attention_fast
            and "model.attention_fast" not in (values or {})
        ):
            # The same answers to rounding, 10% faster.
            changes["model.attention_fast"] = True
            adjusted.append(
                "NitroLearn turned on the faster attention: the same brain, trained about 10% faster."
            )
        if not errors:
            found = edits.issues(edits.written(text, changes), file, file.parent)
            errors = {issue.path or "settings": edits.said(issue, issue.path) for issue in found}
        return file, text, changes, errors, adjusted

    @_safe
    def copy_bot(self, name: str, new_name: str, transfer: bool) -> dict[str, Any]:
        """A new bot with this bot's settings, not started yet (so its settings can still change, network
        sizes included). Its [start_from] names this bot and its newest save, switched on with `transfer`
        (it then takes everything: the rewards are the same) and off without, so it can be switched on in
        its Settings tab until its first start."""
        source = self._folder(name)
        self._check_new_name(new_name)
        saves = source.complete_checkpoints()
        if transfer and not saves:
            return {"error": f"{name} has no save yet, so there are no trained networks to start from"}
        values = _start_section(name, int(saves[-1].name) if saves else 0, transfer, "all")
        text = _with_start(source.settings.read_text(encoding="utf-8-sig"), values)
        notes = []
        if transfer and source.load_settings().pretrain.enabled:
            text = edits.written(text, {"pretrain.enabled": False})  # both choose what a bot starts from
            notes.append(f"It starts from {name}, so Learn from replays first is off.")
        self._forget_waiting(new_name)
        target = RunFolder(self._runs / new_name)
        target.root.mkdir()  # refuses a folder that is there: what a failure clears below is only its own
        try:
            self._write_copy(source, target, text)
        except BaseException:  # half a bot would not show on the Bots page, and its name would be taken
            shutil.rmtree(target.root, ignore_errors=True)
            raise
        return {"made": new_name, "notes": notes}

    def _write_copy(self, source: RunFolder, target: RunFolder, text: str) -> None:
        target.checkpoints.mkdir()
        edits.save(target.settings, text)
        settings_dir = self._settings_dir(source)
        root, here = source.root.resolve(), settings_dir.resolve()
        own = here.relative_to(root) if here.is_relative_to(root) else None
        if own is not None and own.parts:  # an unpacked bot's files, in its own folder: the copy gets its own
            if (root / own.parts[0]).is_dir():  # there only when its pack carried any
                shutil.copytree(root / own.parts[0], target.root / own.parts[0])
            settings_dir = target.root.resolve() / own
        info = new_run_info(settings_dir=str(settings_dir))
        meshes = json.loads(source.info.read_text(encoding="utf-8")).get("collision_meshes")
        if meshes:  # an unpacked bot's: this computer's meshes
            info["collision_meshes"] = meshes
        target.info.write_text(json.dumps(info), encoding="utf-8")

    @_safe
    def choose_folder(self) -> dict[str, Any]:
        """Asks for a folder (a GigaLearn bot's checkpoints or project folder)."""
        if self._window is None:
            return {"error": "no window to ask from"}
        import webview

        chosen = self._window.create_file_dialog(webview.FileDialog.FOLDER)
        if not chosen:
            return {"cancelled": True}
        return {"folder": str(Path(chosen[0]))}

    @_safe
    def export(self, name: str) -> dict[str, Any]:
        folder = self._folder(name)
        if not folder.complete_checkpoints():
            return {"error": f"{name} has no save yet to make a bot of"}
        self._jobs.start(name, "export", ["export", name, "--runs", str(self._runs)], folder.root)
        return {"started": True, "folder": str(self._project / "bots" / name)}

    @_safe
    def watch(self, name: str, team_size: int = 0, seconds: int = 60) -> dict[str, Any]:
        folder = self._folder(name)
        args = ["watch", name, "--runs", str(self._runs)]
        if team_size:
            args += ["--team-size", str(int(team_size))]
        args += ["--seconds", str(int(seconds))]
        self._jobs.start(name, "watch", args, folder.root)
        return {"started": True}

    @_safe
    def job(self, name: str, kind: str) -> dict[str, Any]:
        """How a command started from here is doing; when it failed, its last lines say why."""
        job = self._jobs.get(name, kind)
        if job is None:
            return {"state": "none"}
        state = "running" if not job.done else ("done" if job.code == 0 or job.stopped else "failed")
        noted = trainer_ending.read(job.console.parent) if state == "failed" and kind == "train" else None
        if noted is not None and noted["how"] == "stopped" and noted["at"] >= job.started:
            state = "done"  # its owner stopped it (a copy of replays ends with a code of its own then)
        out: dict[str, Any] = {"state": state, "code": job.code}
        if state == "failed":
            found = ending(job, name)
            if noted is not None and noted["how"] == "problem" and noted["at"] >= job.started:
                told = problems.from_words(noted["why"], name)  # the trainer's own word on why it ended
                found = problems.Problem(told.text, found.details, told.actions)
            out |= found.view("why")
        return out

    @_safe
    def stop_job(self, name: str, kind: str) -> dict[str, Any]:
        """Ends a command started from here: converting replays, trying rewards or recording a game."""
        job = self._jobs.get(name, kind)
        if job is None or job.done:
            return {"error": "it is not running"}
        job.stopped = True
        job.process.terminate()
        return {"stopped": True}

    @_safe
    def open_storage(self) -> dict[str, Any]:
        """Opens Windows' own page that frees space on a full disk."""
        if sys.platform != "win32":
            return {"error": "This works on Windows only"}
        os.startfile("ms-settings:storagesense")  # type: ignore[attr-defined, unused-ignore]
        return {"opened": True}

    @_safe
    def open_settings(self, name: str) -> dict[str, Any]:
        """Opens the bot's settings file in the PC's editor (for a mistake the Settings tab cannot show)."""
        _open(self._folder(name).settings)
        return {"opened": True}

    # ---------- opening things ----------
    @_safe
    def open_folder(self, name: str, which: str = "bot") -> dict[str, Any]:
        places = {
            "export": self._project / "bots" / name,
            "packs": self._project / "packs",
            "code": self._project,
            "bots": self._runs,
            "rewards-guide": self._project / "docs" / "your_own_rewards.md",
            "builder-guide": self._project / "docs" / "reward_builder.md",
            "reward-sets": self._project / "my-settings" / "reward-sets",
        }
        path = places[which] if which in places else self._folder(name).root
        if which == goback.FOLDER:
            path = path / goback.FOLDER
        if not path.exists():
            return {"error": f"{path.name} is not there yet"}
        _open(path)
        return {"opened": str(path)}

    @_safe
    def pack_bot(self, name: str) -> dict[str, Any]:
        """Packs the bot into one file for another computer (`nitro pack`), in the packs folder."""
        folder = self._folder(name)
        if bots.running(folder) is not None:
            return {"error": f"{name} is training: stop it first, so the pack holds its newest save"}
        out = self._project / "packs" / f"{name}-{time.strftime('%Y-%m-%d-%H%M%S')}{pack.SUFFIX}"
        out.parent.mkdir(exist_ok=True)
        args = ["pack", name, "--runs", str(self._runs), "--to", str(out), "--no-meshes"]
        self._jobs.start(name, "pack", args, folder.root)
        return {"started": True, "file": str(out)}

    @_safe
    def choose_pack(self) -> dict[str, Any]:
        """Asks for a packed bot's file; the page then says it is being added while `unpack_bot` works."""
        if self._window is None:
            return {"error": "no window to ask from"}
        import webview

        chosen = self._window.create_file_dialog(
            webview.FileDialog.OPEN, file_types=("NitroLearn packs (*.nitropack.zip)", "All files (*.*)")
        )
        return {"path": chosen[0]} if chosen else {"cancelled": True}

    @_safe
    def unpack_bot(self, path: str, replace: bool = False, new_name: str = "") -> dict[str, Any]:
        """Adds a bot packed on another computer (`nitro unpack`): under `new_name` when given, else under
        its own name. A bot of that name here is replaced only with `replace` (it goes to Deleted bots); an
        answer with "exists" offers a free name."""
        ours = Path(path) == ready_bot.FILE
        name = ready_bot.NAME if ours else pack.manifest(Path(path))["run"]
        if new_name:
            self._check_new_name(new_name)
            name = new_name
        if (self._runs / name).exists() and not replace:
            free = next(f"{name}-{k}" for k in range(2, 10_000) if not (self._runs / f"{name}-{k}").exists())
            return {"exists": name, "path": path, "free": free}
        if replace and (busy := self._ladder_busy()):
            return {"error": busy}
        done = pack.unpack(
            Path(path), self._runs, replace=replace, project=self._project, name=name, shipped=ours
        )
        if ours:  # nothing to do about it: the bot came with this NitroLearn
            done.notes = [note for note in done.notes if note != pack.OTHER_CODE]
            self.set_note(name, "bot", "\n\n".join(ready_bot.about()))
            ready_bot.keep_original(RunFolder(done.folder))
        if done.replaced is not None and self._to_deleted(done.replaced, name):
            done.notes = [note for note in done.notes if str(done.replaced) not in note]
            done.notes.append(f"the {name} that was here is under Deleted bots, at the foot of this page")
        self._forget_waiting(done.folder.name)  # the replaced bot's are not this one's
        for file in done.rust:
            with contextlib.suppress(OSError, ValueError):  # already in the library
                self._library.add(file)
        notes = _spoken(done.notes)
        return {"unpacked": done.folder.name, "notes": notes, "rust": [file.name for file in done.rust]}

    @_safe
    def add_ready_bot(self) -> dict[str, Any]:
        """Adds the ready-trained bot that comes with NitroLearn, answering as `unpack_bot` does."""
        ready_bot.check()
        answer: dict[str, Any] = self.unpack_bot(str(ready_bot.FILE))
        return answer

    @_safe
    def open_report(self, name: str) -> dict[str, Any]:
        report = self._folder(name).report
        if not report.is_file():
            return {"error": "the progress report appears after the first few minutes of training"}
        webbrowser.open(report.resolve().as_uri())
        return {"opened": True}

    @_safe
    def open_url(self, url: str) -> dict[str, Any]:
        if not url.startswith("https://"):
            return {"error": "only web pages open from here"}
        webbrowser.open(url)
        return {"opened": True}

    @_safe
    def open_rlbot(self) -> dict[str, Any]:
        """Starts the chosen RLBot v5 program, else RLBot v5 where its installer puts it. A chosen program
        that is not RLBot v5's (RLBot v4 does not run NitroLearn's bots) is forgotten."""
        chosen = self._prefs().get("rlbot_program", "")
        if chosen and not rlbot_find.is_v5(chosen):
            self.set_pref("rlbot_program", "")
        program = find_rlbot([self._runs], rlbot_install.local_app_data())
        if program is None:
            return {"need_program": True}
        _open(program)
        return {"opened": str(program)}

    @_safe
    def choose_rlbot(self) -> dict[str, Any]:
        """Asks once where RLBot v5 is (the dashboard remembers it)."""
        if self._window is None:
            return {"error": "no window to ask from"}
        import webview

        local = os.environ.get("LOCALAPPDATA")
        at = Path(local) / rlbot_find.V5_FOLDER / "bin" if local else None
        chosen = self._window.create_file_dialog(
            webview.FileDialog.OPEN,
            directory=str(at) if at is not None and at.is_dir() else "",
            allow_multiple=False,
        )
        if not chosen:
            return {"cancelled": True}
        if not rlbot_find.is_v5(str(chosen[0])):
            older = rlbot_find.is_older(str(chosen[0]))
            return {
                "error": f"That is {'an older RLBot (v4), ' if older else ''}not RLBot v5. Choose the "
                "program named launcher in RLBot's folder (RLBot5, then bin), or install RLBot v5.",
                "actions": [
                    {"do": "choose_rlbot", "label": "Choose again"},
                    {"do": "install_rlbot", "label": "Install RLBot v5"},
                ],
            }
        self.set_pref("rlbot_program", str(chosen[0]))
        return self.open_rlbot()  # type: ignore[no-any-return]

    @_safe
    def install_rlbot(self) -> dict[str, Any]:
        """Windows: downloads RLBot v5's official installer (RLBot's own releases on GitHub) and opens it;
        RLBot's own windows take it from there. Follow it with install_rlbot_state."""
        if sys.platform != "win32":
            return {"error": rlbot_install.NOT_WINDOWS}
        job = self._jobs.get(_RLBOT, "rlbot")
        if job is not None and not job.done:
            return {"error": "RLBot's installer is already open"}
        folder = self._runs / ".dashboard" / "rlbot"
        folder.mkdir(parents=True, exist_ok=True)
        (folder / CONSOLE).unlink(missing_ok=True)
        self._jobs.start(_RLBOT, "rlbot", ["install-rlbot", "--runs", str(self._runs)], folder)
        return {"started": True, "from": rlbot_install.OFFICIAL + "installer/"}

    @_safe
    def install_rlbot_state(self, after: int = 0) -> dict[str, Any]:
        """How installing RLBot is going: none, running, done or failed, what it printed after byte `after`
        (`next` is where to read on from), and RLBot's program once it is found."""
        job = self._jobs.get(_RLBOT, "rlbot")
        state = (
            "none" if job is None else "running" if not job.done else "done" if job.code == 0 else "failed"
        )
        text, end = read_console(self._runs / ".dashboard" / "rlbot", int(after))
        program = find_rlbot([self._runs], rlbot_install.local_app_data())
        out = {"state": state, "text": text, "next": end, "program": str(program or "")}
        return out | _why(job)

    # ---------- the resources library ----------
    @_safe
    def resources(self) -> dict[str, Any]:
        """The added files with what each is, the notes on resources, and the built-in rewards, observations
        and action sets (which take notes too)."""
        config = NitroConfig()
        sections = {s["path"]: s for s in describe.describe(config, "", locked=False)}
        found = {i["path"]: i for s in sections.values() for i in s["items"]}
        built = {str(Path(kind.file).resolve()) for kind in custom_kinds().values()}
        files = self._library.entries()
        for entry in files:
            if entry["kind"].startswith("rust_"):
                entry["built"] = str(Path(entry["path"]).resolve()) in built
        return {
            "files": files,
            "own_rewards": sorted(custom_kinds()),
            "build": self.build_state()["state"],
            "notes": self._library.notes(),
            # What its rows show: the kinds' forms and long texts are 15 times as much.
            "rewards": [{k: kind[k] for k in _LISTED_REWARD if k in kind} for kind in rewards.catalog()],
            "observation": found["env.observation"],
            "sources": resources.settings_sources(self._project, self._library),
        }

    @_safe
    def add_resources(self) -> dict[str, Any]:
        """Asks for files (settings files, reward sets, Rust files) and adds each to the library."""
        if self._window is None:
            return {"error": "no window to ask from"}
        import webview

        chosen = self._window.create_file_dialog(
            webview.FileDialog.OPEN,
            allow_multiple=True,
            file_types=("NitroLearn files (*.toml;*.rs)", "All files (*.*)"),
        )
        if not chosen:
            return {"cancelled": True}
        return self.add_resource_paths([str(path) for path in chosen])  # type: ignore[no-any-return]

    @_safe
    def add_resource_paths(self, paths: list[str]) -> dict[str, Any]:
        added, refused = [], []
        for path in paths:
            try:
                added.append(self._library.add(Path(path)))
            except (OSError, ValueError) as err:
                refused.append(told(err, "add_resource_paths"))
        return {"added": added, "refused": refused}

    @_safe
    def build_rust(self) -> dict[str, Any]:
        """Builds NitroLearn again with the Rust rewards in the library (`nitro rebuild`, a few minutes).
        Bots training meanwhile carry on with the old build until they start again."""
        job = self._jobs.get(_BUILD, "build")
        if job is not None and not job.done:
            return {"error": "a build is already running"}
        files = [
            Path(e["path"])
            for e in self._library.entries()
            if e["kind"] == "rust_reward" and not e["problem"]
        ]
        rebuild.write_list(self._project, files)
        folder = self._runs / ".dashboard" / "build"
        folder.mkdir(parents=True, exist_ok=True)
        (folder / CONSOLE).unlink(missing_ok=True)
        self._jobs.start(_BUILD, "build", ["rebuild"], folder)
        return {"started": True, "files": [path.name for path in files]}

    @_safe
    def build_state(self, after: int = 0) -> dict[str, Any]:
        """How the build is going: none, running, done or failed, and what it printed after byte `after`."""
        job = self._jobs.get(_BUILD, "build")
        state = (
            "none" if job is None else "running" if not job.done else "done" if job.code == 0 else "failed"
        )
        text, end = read_console(self._runs / ".dashboard" / "build", int(after))
        why = _why(job)
        if why:
            why["why"] = f"The build did not work. NitroLearn still runs as before. {why['why']}"
        return {"state": state, "text": text, "next": end} | why

    def _convert_folder(self) -> Path:
        return self._runs / ".dashboard" / "convert"

    @_safe
    def converting(self, after: int = 0) -> dict[str, Any]:
        """Converting replays only: the store's replays by game size, the disk it takes and has free,
        the folders chosen, the pass's state and progress, and what it printed after byte `after`."""
        from nitro import replays

        folder = self._convert_folder()
        job = self._jobs.get(_CONVERT, "convert")
        state = (
            "none"
            if job is None
            else "running"
            if not job.done
            else "stopped"
            if job.stopped
            else "done"
            if job.code == 0
            else "failed"
        )
        progress = None
        live = replays.converting_file()
        if live.is_file():
            with contextlib.suppress(OSError, ValueError):
                progress = json.loads(live.read_text(encoding="utf-8"))
        chosen = folder / "folders.json"
        folders: list[str] = []
        if chosen.is_file():
            with contextlib.suppress(OSError, ValueError):
                folders = [str(f) for f in json.loads(chosen.read_text(encoding="utf-8"))]
        text, end = read_console(folder, int(after))
        unfitted = replays.store_folder(False)
        return {
            # New conversions are timing-fitted; the store of those kept before without it is shown apart.
            "store": replays.store_summary(replays.store_folder(True)),
            "unfitted": replays.store_summary(unfitted)["counts"] if unfitted.is_dir() else {},
            "state": state,
            "progress": progress,
            "folders": folders,
            "threads": os.cpu_count() or 2,
            "text": text,
            "next": end,
        } | _why(job)

    @_safe
    def convert_start(self, folders: list[str], limit: int = 0, reconvert: bool = False) -> dict[str, Any]:
        """Starts converting the replays in `folders` (none: the game's own) into the store, every thread at
        work at low priority, learning nothing (`nitro convert-replays`); `reconvert`: also the replays kept
        before without the timing fit, again with it."""
        job = self._jobs.get(_CONVERT, "convert")
        if job is not None and not job.done:
            return {"error": "replays are already being converted"}
        missing = [f for f in folders if not Path(f).is_dir()]
        if missing:
            gone = ", ".join(Path(folder).name or folder for folder in missing)
            return {"error": f"Not there any more: {gone}. Take it off the list, or add it again"}
        folder = self._convert_folder()
        folder.mkdir(parents=True, exist_ok=True)
        (folder / "folders.json").write_text(json.dumps(folders), encoding="utf-8")
        (folder / CONSOLE).unlink(missing_ok=True)
        meshes = self._project / "collision_meshes"
        args = ["convert-replays", *folders, "--meshes", str(meshes)]
        if int(limit) > 0:
            args += ["--limit", str(int(limit))]
        if reconvert:
            args.append("--reconvert")
        self._jobs.start(_CONVERT, "convert", args, folder)
        return {"started": True}

    def _dataset_folder(self) -> Path:
        return self._runs / ".dashboard" / "dataset"

    @_safe
    def dataset(self, after: int = 0) -> dict[str, Any]:
        """Downloading replays (`nitro get-replays`): what is published (as last fetched), as replays and
        converted already, what is here by game size, the download's state and progress, the conversion's
        after it, and what it printed after byte `after`."""
        from nitro import replay_dataset, replays

        job = self._jobs.get(_DATASET, "dataset")
        progress, converting = replay_dataset.progress(), None
        with contextlib.suppress(OSError, ValueError):
            converting = json.loads(replays.converting_file().read_text(encoding="utf-8"))
        # One download at a time on this PC: another window's, or one that outlived its window, shows here.
        running = (job is not None and not job.done) or replay_dataset.busy()
        left = not running and replay_dataset.unfinished(progress)
        if running:
            state = "running"
        elif (
            job is not None
            and job.code != 0
            and not job.stopped
            and (progress or {}).get("state") != "stopped"
        ):
            state = "failed"
        elif left:  # stopped, here or elsewhere, or the PC went off
            state = "stopped"
        else:
            state = "none" if job is None else "done"
        if (
            state == "failed"
            and not (progress or {}).get("note")
            and replay_dataset.free_space(replay_dataset.folder()) < _FULL
        ):  # too full to write even why it ended
            progress = {**(progress or {}), "state": "failed", "note": replay_dataset.DISK_FULL}
        kept, converted = replay_dataset.kept_manifest(), replay_dataset.kept_manifest(converted=True)
        here = {
            size: sum(1 for _ in replay_dataset.size_folder(size).glob("*.replay"))
            for size in replay_dataset.SIZES
            if replay_dataset.size_folder(size).is_dir()
        }
        text, end = read_console(self._dataset_folder(), int(after))
        return {
            "state": state,
            "progress": progress,
            "carry_on": {key: progress.get(key) for key in ("size", "converted", "asked")}
            if (left or running) and progress and progress.get("size") in replay_dataset.SIZES
            else None,
            "arena": self._has_arena(),
            "use": {
                key: {
                    size: [str(p) for p in replay_dataset.places(size, key == "converted")]
                    for size in replay_dataset.SIZES
                }
                for key in ("replays", "converted")
            },
            "converting": converting,
            "published": kept.available() if kept else None,
            "converted": self._converted_dataset(converted) if converted else None,
            "sizes": replay_dataset.offered(),
            "here": here,
            "folders": {size: str(replay_dataset.size_folder(size)) for size in replay_dataset.SIZES},
            "credit": kept.credit if kept else replay_dataset.CREDIT,
            "about": kept.about if kept else replay_dataset.ABOUT,
            "text": text,
            "next": end,
        } | _why(job)

    def _converted_dataset(self, manifest: Any) -> dict[str, Any]:
        """The published conversions: how many, and how many are here, or why this NitroLearn cannot use
        them."""
        from nitro import replay_dataset

        try:
            store = replay_dataset.store_for(manifest)
        except replay_dataset.DatasetError as err:
            return problems.from_error(err).view("why")
        sizes = replay_dataset.SIZES
        return {
            "published": manifest.available(),
            "here": {size: len(replay_dataset.already_here(size, store)) for size in sizes},
        }

    @_safe
    def dataset_published(self) -> dict[str, Any]:
        """Fetches the lists of what can be downloaded (small files from GitHub): the replays, and those
        converted already."""
        from nitro import replay_dataset

        def fetch(converted: bool) -> Any:
            url = replay_dataset.CONVERTED_URL if converted else replay_dataset.MANIFEST_URL
            return replay_dataset.fetch_manifest(url, say=lambda _: None, converted=converted)

        try:
            manifest = fetch(converted=False)
        except replay_dataset.NotPublished as err:
            return {"unavailable": str(err)}
        except replay_dataset.DatasetError as err:
            found = problems.from_error(err)
            text = f"The list of replays could not be loaded. {found.text}"
            return problems.Problem(text, found.details, found.actions).view()
        try:
            converted = self._converted_dataset(fetch(converted=True))
        except replay_dataset.DatasetError as err:
            converted = problems.from_error(err).view("why")
        return {
            "published": manifest.available(),
            "credit": manifest.credit,
            "about": manifest.about,
            "converted": converted,
        }

    @_safe
    def dataset_sizes(self, size: str, count: int, convert: bool = True) -> dict[str, Any]:
        """What `count` new replays of `size` (0 = all) come to, as replays and converted already (null when
        that cannot be told), and the free bytes of the disks they go to; from the lists fetched before."""
        from nitro import replay_dataset, replays

        free = replay_dataset.free_space(replay_dataset.folder())
        out: dict[str, Any] = {"replays": None, "converted": None}
        ready, last = replay_dataset.kept_manifest(converted=True), replay_dataset.progress()
        each = replay_dataset.CONVERTED_BYTES
        if ready and (there := ready.available().get(size)):  # what they really take, once it is known
            each = there["bytes"] // there["replays"]
        for key, manifest in (("replays", replay_dataset.kept_manifest()), ("converted", ready)):
            if manifest is None or size not in manifest.available():
                continue
            with contextlib.suppress(replay_dataset.DatasetError):  # another converter's: greyed out already
                wanted = replay_dataset.lacking(last, size, key == "converted", int(count))
                wanted = (count or math.inf) if wanted is None else wanted
                out[key] = replay_dataset.estimate(manifest, size, wanted, convert, each)
                store = replays.OUT / "store" if key == "converted" or convert else None
                room = min(free, replay_dataset.free_space(store)) if store else free
                out[key] |= {"free": room, "fits": room >= out[key]["needs"]}
        return out

    @_safe
    def dataset_start(
        self, size: str, count: int, convert: bool = True, converted: bool = False
    ) -> dict[str, Any]:
        """Starts `nitro get-replays`: `count` new replays of `size` (0 = all), best first, then converts them
        into the store unless `convert` is off; with `converted` those converted already, into the store."""
        from nitro import replay_dataset

        if size not in replay_dataset.SIZES:
            return {"error": f"the game size is one of {', '.join(replay_dataset.SIZES)}"}
        if int(count) < 0:
            return {"error": "type how many replays as a whole number, or 0 for all"}
        job = self._jobs.get(_DATASET, "dataset")
        if (job is not None and not job.done) or replay_dataset.busy():
            return problems.from_error(replay_dataset.Busy(replay_dataset.BUSY)).view()
        url = replay_dataset.CONVERTED_URL if converted else replay_dataset.MANIFEST_URL
        try:
            replay_dataset.fetch_manifest(url, say=lambda _: None, converted=converted)
        except replay_dataset.NotPublished as err:
            return problems.from_error(err).view() if converted else {"unavailable": str(err)}
        except replay_dataset.DatasetError:
            pass  # the download says why, with what it keeps
        if convert and not converted and not self._has_arena():
            return problems.Problem(problems.ARENA, "", [problems.GET_ARENA]).view()
        carry_on = replay_dataset.lacking(replay_dataset.progress(), size, converted, int(count)) is not None
        folder = self._dataset_folder()
        folder.mkdir(parents=True, exist_ok=True)
        (folder / CONSOLE).unlink(missing_ok=True)
        args = ["get-replays", "--size", size, "--count", str(int(count))]
        if carry_on:  # what it still lacks of the number asked for, not that many again
            args += ["--carry-on"]
        else:
            replay_dataset.progress_file().unlink(missing_ok=True)
        if converted:
            args += ["--converted"]
        else:
            args += ["--meshes", str(self._project / "collision_meshes")] if convert else ["--no-convert"]
        self._jobs.start(_DATASET, "dataset", args, folder)
        return {"started": True}

    @_safe
    def dataset_stop(self) -> dict[str, Any]:
        """Ends the download, whichever window started it; what came is kept."""
        from nitro import replay_dataset

        job = self._jobs.get(_DATASET, "dataset")
        if job is not None and not job.done:
            job.stopped = True
            job.process.terminate()
            for _ in range(20):
                if not replay_dataset.busy():
                    break
                time.sleep(0.1)
        elif not replay_dataset.busy():
            return {"error": "Nothing is being downloaded."}
        elif not replay_dataset.ask_to_stop():
            return {
                "error": "The download did not stop. Press Stop in the NitroLearn window that started it."
            }
        if replay_dataset.unfinished(replay_dataset.progress()):
            replay_dataset.note_state("stopped")
        return {"stopped": True}

    def _has_arena(self) -> bool:
        """All of the arena's files, not some of them."""
        from nitro import fetch_meshes

        files = (self._project / "collision_meshes" / "soccar").glob("*.cmf")
        return sum(1 for _ in files) >= len(fetch_meshes.MESH_SHA256)

    @_safe
    def convert_folders(self, folders: list[str]) -> dict[str, Any]:
        """Keeps the folders chosen for converting, for the next time the page opens."""
        folder = self._convert_folder()
        folder.mkdir(parents=True, exist_ok=True)
        (folder / "folders.json").write_text(json.dumps(folders), encoding="utf-8")
        return {"folders": folders}

    @_safe
    def remove_resource(self, ident: str) -> dict[str, Any]:
        self._library.remove(ident)
        return {"removed": ident}

    @_safe
    def set_library_note(self, key: str, text: str) -> dict[str, Any]:
        """A note on a resource: `reward:<name>`, `observation:<name>`, `actions:<name>` or `file:<id>`."""
        if not re.match(r"^(reward|observation|actions|file):[A-Za-z0-9_.-]{1,80}$", key or ""):
            return {"error": f"'{key}' is not something a note can be kept on"}
        return {"notes": self._library.set_note(key, text)}

    @_safe
    def reward_set(self, ident: str) -> dict[str, Any]:
        """The rewards of a reward set in the library, as the Rewards tab shows them."""
        path = self._library.path_of(ident, "rewards")
        views, _ = rewards.read(path.read_text(encoding="utf-8-sig"))
        return {"rewards": views}

    @_safe
    def save_reward_set(self, name: str, set_name: str, entries: list[dict[str, Any]]) -> dict[str, Any]:
        """Saves rewards (a bot's, as its Rewards tab shows them) as a reward set in my-settings\\reward-sets
        and adds it to the library."""
        self._folder(name)
        file = resources.save_reward_set(self._project, set_name, [_entry(e) for e in entries], name)
        return {"saved": str(file), "entry": self._library.add(file)}

    # ---------- notes and preferences ----------
    @_safe
    def set_note(self, name: str, key: str, text: str) -> dict[str, Any]:
        file = self._folder(name).root / "notes.json"
        try:
            notes, aside = _kept_object(file)
        except OSError as err:
            text = (
                "Your notes cannot be read right now, so nothing was saved over them. Another program may be "
            )
            return problems.Problem(text + "using the file: try again in a moment", str(err)).view()
        if text.strip():
            notes[key] = text
        else:
            notes.pop(key, None)
        edits.save(file, json.dumps(notes, indent=1, ensure_ascii=False))
        if not aside:
            return {"notes": notes}
        said = f"The notes of this bot were damaged. The old file is kept in its folder as {aside}."
        return {"notes": notes, "note": said}

    @_safe
    def set_pref(self, key: str, value: Any) -> dict[str, Any]:
        if self._runs_gone():  # a new, empty folder in its place would look like a first start
            return {"error": "Your bots folder is not there, so NitroLearn cannot remember this choice."}
        file = self._runs / ".dashboard" / "prefs.json"
        with self._lock:
            try:
                kept, _ = _kept_object(file)
            except OSError as err:
                text = "NitroLearn cannot read its own choices right now, so this one was not kept. "
                return problems.Problem(text + "Try again in a moment", str(err)).view()
            prefs = (kept or {"theme": "dark"}) | {key: value}
            file.parent.mkdir(parents=True, exist_ok=True)
            edits.save(file, json.dumps(prefs, indent=1))
        return {"prefs": prefs}

    @_safe
    def set_livery(self, name: str, mark: Any, main: Any = None, contrast: Any = None) -> dict[str, Any]:
        """Changes a bot's emblem and its two colours (`#RRGGBB`); `mark` None goes back to the automatic one.
        The answer holds the emblem as every bot's data does."""
        return {"livery": livery.write(self._folder(name).root, mark, main, contrast)}

    # ---------- Check this PC ----------
    @_safe
    def mend_bots(self) -> dict[str, Any]:
        """Puts right, for every bot, what Check this PC found and nobody has to decide (`self_check.mend`):
        the bots mended, and those that still need someone, each with why."""
        mended, left = [], {}
        for folder in bots.bot_folders(self._runs):
            name = folder.root.name
            done = False
            for _ in range(3):  # one can lose both of its files
                if not (call := self_check.mend(folder)):
                    break
                out = getattr(self, call)(name)
                if out.get("error"):
                    left[name] = out["error"]
                    break
                done = True
            if done and name not in left:
                mended.append(name)
        return {"mended": mended, "left": left}

    @_safe
    def check_pc(self) -> dict[str, Any]:
        """The checks of `nitro doctor` and of the bots' and NitroLearn's own files, each with its state, its
        message and how to fix it (doctor's are kept for the report for Discord)."""
        found = checks.run(self._project)
        if "checks" not in found:
            return found
        self._last_checks = found
        return checks.joined(found, self_check.look(self._project, self._runs))

    @_safe
    def ask_awake(self) -> dict[str, Any]:
        """Whether to ask, now that a bot trains, if this PC should stay awake meanwhile (nitro.awake)."""
        return {"ask": awake.should_ask(self._prefs(), time.time())}

    # ---------- helpers ----------
    def _summary(self, folder: RunFolder, changed: float | None = None) -> dict[str, Any]:
        out = bots.summary(folder, changed)
        name = folder.root.name
        out["pending_count"] = len(self._pending.get(name, {}))
        if not out["problem"]:
            out["pending_count"] += len(self._reward_changes(folder, name))
            out["pending_count"] += len(self._start_changes(folder, name))
        applying = self._applying.get(name)
        if applying and out.get("running_since", 0) > applying["at"]:
            self._applying.pop(name, None)  # started again with the changes
        elif applying and (problem := self._restart_problem(folder, applying["at"])):
            out["restart_problem"] = problem
            self._applying.pop(name, None)
        elif applying and time.time() - applying["at"] > 30 * 60:
            out["applying"] = "Still saving after 30 minutes; press Start when it has stopped"
            self._applying.pop(name, None)
        elif applying:
            out["applying"] = applying["text"]
        stopping = self._stopping.get(name)
        running = out["status"] in ("training", "copying")
        if stopping is not None and running and out.get("running_since", 0) <= stopping:
            out["stopping"] = True  # Stop was pressed; this trainer saves after its step, then ends
        elif stopping is not None:
            self._stopping.pop(name, None)
        starting = self._jobs.get(name, "train")
        if out["status"] in ("training", "copying"):
            self._note_running(name, bots.running(folder))
        elif starting is not None and not starting.done and not starting.seen_running:
            out["status"] = "starting"
            if stopping is not None:
                out["stopping"] = True
                self._stopping[name] = stopping
        if kept := keeper.banner(folder):
            out["kept"] = kept
        exporting = self._jobs.get(name, "export")
        out["exporting"] = exporting is not None and not exporting.done
        checking = self._jobs.get(name, "check")
        out["checking"] = checking is not None and not checking.done
        return out

    def _folder(self, name: str) -> RunFolder:
        name = name or ""
        folder = RunFolder(self._runs / name)
        # A bot already there opens whatever it is called, when it is a folder straight inside runs.
        inside = folder.root.name == name and not name.startswith(".") and not re.search(r"[/\\:]", name)
        there = folder.info.is_file() or (inside and bots.lost_info(folder))
        if not NAME.fullmatch(name) and not (inside and there):
            raise ValueError(f"'{name}' is not a bot name")
        if not there and self._runs_gone():
            raise ValueError(
                "Your bots folder is not there now. Your bots are not deleted. If they are on another drive, "
                "connect it, then try again"
            )
        if not there:
            raise ValueError(f"there is no bot called {name}")
        return folder

    def _check_new_name(self, name: str) -> None:
        if why := name_problem(name or ""):
            raise ValueError(why)
        if (self._runs / name).exists():
            raise ValueError(f"there is already a bot called {name}")

    def _item(self, folder: RunFolder, path: str) -> dict[str, Any] | None:
        return self._all_items(folder).get(path)

    def _all_items(self, folder: RunFolder) -> dict[str, dict[str, Any]]:
        """Every setting of the bot as the page has it (its path -> the row's data)."""
        config = folder.load_settings()
        text = folder.settings.read_text(encoding="utf-8-sig")
        saves = [] if folder.copy_so_far() is not None else folder.complete_checkpoints()
        fixed = _start_locks(bots.start_state(folder, config, saves, 0))
        return _items(describe.describe(config, text, locked=bool(saves), fixed=fixed))

    def _settings_dir(self, folder: RunFolder) -> Path:
        info = json.loads(folder.info.read_text(encoding="utf-8"))
        return Path(info["settings_dir"])

    def _preset(self, name: str) -> tuple[Path, Any, str]:
        """A starting settings file: a preset by name, or a settings source by its id ("file:<path>"), only
        from the presets, my-settings and the library."""
        presets = {p["name"]: Path(p["path"]) for p in self._presets()}
        if name in presets:
            file = presets[name]
        elif name.startswith("file:") and name in {
            s["id"] for s in self.settings_sources().get("sources", [])
        }:
            file = Path(name[len("file:") :])
        else:
            raise ValueError(f"there is no preset or settings file called {name}")
        return file, load_toml(file, NitroConfig), file.read_text(encoding="utf-8-sig")

    def _presets(self) -> list[dict[str, Any]]:
        return preset_cards(list((self._project / "configs" / "presets").glob("*.toml")))

    def _notes(self, folder: RunFolder) -> dict[str, str]:
        try:
            notes = json.loads((folder.root / "notes.json").read_text(encoding="utf-8-sig"))
        except (OSError, ValueError):
            return {}
        return {str(k): str(v) for k, v in notes.items()} if isinstance(notes, dict) else {}

    def _prefs(self) -> dict[str, Any]:
        try:
            prefs = json.loads((self._runs / ".dashboard" / "prefs.json").read_text(encoding="utf-8-sig"))
        except (OSError, ValueError):
            return {"theme": "dark"}
        return prefs if isinstance(prefs, dict) else {"theme": "dark"}


# Said when a bot's rewards or starts were changed in its file while changes to them wait here.
_FILE_MOVED = {
    "rewards": "The rewards in the settings file changed while your changes waited (an Undo does that too)",
    "starts": "The starts in the settings file changed while your changes waited (an Undo does that too)",
}


def _plain(views: list[Any]) -> list[Any]:
    """Rewards or starts as they come back from the file the waiting changes are kept in."""
    plain: list[Any] = json.loads(json.dumps(views, default=str))
    return plain


def _kept_object(file: Path) -> tuple[dict[str, Any], str]:
    """What `file` (JSON, one object) holds, to be written again with a change, and the name a damaged file
    was set aside under ("" when it was not). Raises OSError when it is there but cannot be read now."""
    try:
        data = file.read_bytes()
    except FileNotFoundError:
        return {}, ""
    try:
        found = json.loads(data.decode("utf-8-sig"))
    except ValueError:
        found = None
    if isinstance(found, dict):
        return found, ""
    if not data.strip(b"\0 \t\r\n"):  # emptied, as after a power cut: nothing to keep
        return {}, ""
    names = (f"{file.stem}-damaged{f'-{n}' if n else ''}{file.suffix}" for n in range(1000))
    aside = next(file.with_name(name) for name in names if not file.with_name(name).exists())
    os.replace(file, aside)
    return {}, aside.name


def _why(job: Job | None) -> dict[str, Any]:
    """Why a job of the Resources page failed, or nothing."""
    if job is None or not job.done or job.stopped or job.code == 0:
        return {}
    return ending(job).view("why")


def _spoken(lines: list[str]) -> list[str]:
    """What a command would print, without what is only for a terminal."""
    return [said for line in lines if (said := problems.without_commands(line))]


def _no_arena(config: NitroConfig, name: str) -> dict[str, Any]:
    """Training needs the arena files: said before a start that could only fail, with their button."""
    if (config.paths.collision_meshes / "soccar").is_dir():
        return {}
    return problems.Problem(problems.ARENA, "", [{**problems.GET_ARENA, "bot": name}]).view()


def _start_section(run: str, at: int, on: bool, parts: str) -> dict[str, Any]:
    """[start_from] as a new bot's settings file writes it, every choice in plain sight."""
    return {"enabled": on, "run": run, "at": at, "parts": parts}


def _with_start(text: str, values: dict[str, Any]) -> str:
    """A copied settings file with its [start_from] written anew: the copied one said how the other bot
    started."""
    note = "Where this bot starts from (transfer learning, read at its first start): see its Settings tab."
    return edits.replaced(text, "start_from", values, note)


def _start_locks(start: dict[str, Any]) -> dict[str, str]:
    """The [start_from] settings that can no longer change (path -> why): all of them after the first save."""
    if not start["done"]:
        return {}
    return {f"start_from.{name}": _STARTED for name in ("enabled", "run", "at", "parts")}


def _items(sections: list[dict[str, Any]]) -> dict[str, dict[str, Any]]:
    """Every setting in `describe`'s sections by its path."""
    found: dict[str, dict[str, Any]] = {}
    stack = list(sections)
    while stack:
        section = stack.pop()
        found.update((item["path"], item) for item in section["items"])
        stack.extend(section["sections"])
    return found


def _entry(entry: Any) -> dict[str, Any]:
    """One reward entry from the window, checked for shape (its values are checked as settings)."""
    if not isinstance(entry, dict) or not isinstance(entry.get("view"), dict):
        raise ValueError("a reward entry needs its view")
    origin = entry.get("from")
    view = dict(entry["view"])
    if not isinstance(view.get("name"), str) or not isinstance(view.get("params", {}), dict):
        raise ValueError("a reward needs a name")
    return {
        "from": origin if isinstance(origin, int) and not isinstance(origin, bool) else None,
        "view": view,
    }


def _open(path: Path) -> None:
    """Opens a folder or program the way double-clicking it would."""
    if sys.platform == "win32":
        os.startfile(path)  # type: ignore[attr-defined, unused-ignore]
    elif sys.platform == "darwin":
        subprocess.Popen(["open", str(path)])
    else:
        subprocess.Popen(["xdg-open", str(path)])


def _lesson_entry(entry: Any) -> dict[str, Any]:
    """One lesson entry from the window, checked for shape (its values are checked as settings)."""
    if not isinstance(entry, dict) or not isinstance(entry.get("view"), dict):
        raise ValueError("a lesson entry needs its view")
    origin = entry.get("from")
    view = dict(entry["view"])
    if not isinstance(view.get("specialist"), str):
        raise ValueError("a lesson needs its specialist")
    return {
        "from": origin if isinstance(origin, int) and not isinstance(origin, bool) else None,
        "view": view,
    }
