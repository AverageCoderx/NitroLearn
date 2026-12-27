"""Run folders and checkpoint files.

A run lives in `runs/<name>/`: its settings, metrics, report and checkpoints. A checkpoint is written to
a temporary folder and renamed into place, so a crash or a power cut never leaves a half-written one
behind; resuming takes the newest complete one that reads (one cut short otherwise, as by a full disk, is
named and passed over). The run's settings may be edited between stopping and resuming, except the ones its
saved networks are built for.
"""

from __future__ import annotations

import dataclasses
import difflib
import errno
import hashlib
import json
import os
import pickle
import re
import shutil
import sys
import time
import tomllib
import zipfile
import zlib
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from nitro import _core, timeline
from nitro.config import NitroConfig
from nitro.config.loader import NOT_UTF8, ConfigError, ConfigIssue, KeyLocator, parse_toml
from nitro.config.schema import PROJECT, ModelConfig
from nitro.typed import COMMAND, in_window

_CHECKPOINT = re.compile(r"^\d{12}$")
_HELD_SECONDS = 10.0  # how long a start waits for a save another program holds
_KEPT = "kept"  # a checkpoint with this file is never pruned
_KEPT_BY_YOU = "kept by you: "  # that file's text for a save the person marked, before their own words
# A checkpoint with this file holds a copy of replays still being made (pretrain.save_every): it can be
# watched, exported and have rewards tried on it, but the bot's next start carries on the copy.
COPY_SO_FAR = "copy_so_far.json"
# What torch.load raises for a file cut short or damaged (a crash, a power cut or a full disk while it was
# written): an empty file, a zip without its directory, bytes that are not a save, or a failed read.
UNREADABLE = (OSError, EOFError, RuntimeError, ValueError, pickle.UnpicklingError)
# Settings that shape the networks and the learner's saved state; a resumed run must keep them.
# A replay copy's folder in a run ([pretrain]) and the progress it writes there as it goes.
PRETRAIN_COPY = "pretrained"
PRETRAIN_LIVE = "live.json"
FIXED_SETTINGS = (
    "env.team_size", "env.opponents", "env.observation", "env.obs_team_size",
    "model.shared", "model.policy", "model.value", "model.layer_norm", "model.activation", "ppo.popart",
    "model.input_map",
    "run.precision", "model.encoder", "model.attention_width", "model.attention_blocks",
    "model.attention_heads", "model.attention_skip", "model.transformer_layers", "model.transformer_width",
    "model.transformer_heads", "model.transformer_ff", "model.transformer_pads", "model.transformer_readout",
    "model.residual", "model.value_heads", "model.value_head_layers", "env.ball_prediction",
    "env.action_masks", "selector.specialists", "selector.goal_heads",
)  # fmt: skip
# Fixed settings added in a later version, with the value every earlier save had.
_ADDED_LATER: dict[str, Any] = {
    "env.ball_prediction": (),
    "env.action_masks": "standard",
    "model.input_map": 0,
    "model.attention_skip": False,
    "selector.specialists": (),
    "selector.goal_heads": False,
}
# Settings whose default changed for new bots, with the value every bot made before had: a bot whose run.json
# does not list one under "new_defaults" and whose settings file leaves it out keeps that value, so updating
# NitroLearn changes nothing for it.
NEW_DEFAULTS: dict[str, Any] = {"pretrain.fit_timing": False}
# A padded observation (env.obs_team_size) is the same size for every game up to its room, so the
# team size and opponents can change on a resume as long as the room stays.
_FREE_WHEN_PADDED = ("env.team_size", "env.opponents")
# An attention encoder's weights do not depend on how many cars it reads, so with one the game size and
# the room may change too: a 2v2 bot trains on at 3v3.
_FREE_WITH_ATTENTION = (*_FREE_WHEN_PADDED, "env.obs_team_size")
# Each encoder's sizes (the transformer) shape only networks with that encoder; the others
# ignore them.
ATTENTION_SETTINGS = (
    "model.attention_width", "model.attention_blocks", "model.attention_heads", "model.attention_skip"
)  # fmt: skip
TRANSFORMER_SETTINGS = (
    "model.transformer_layers", "model.transformer_width", "model.transformer_heads", "model.transformer_ff",
    "model.transformer_pads", "model.transformer_readout", "model.attention_skip",
)  # fmt: skip
_ENCODER_SETTINGS = {
    "attention": ATTENTION_SETTINGS,
    "attention_communication": ATTENTION_SETTINGS,
    "transformer": TRANSFORMER_SETTINGS,
}


def encoder_settings(saved: dict[str, Any], config: NitroConfig) -> tuple[str, ...]:
    """The sizes that shape the saved networks' encoder or `config`'s, in order (none for plain networks)."""
    kinds = (saved["model.encoder"], config.model.encoder)
    return tuple(dict.fromkeys(path for kind in kinds for path in _ENCODER_SETTINGS.get(kind, ())))


def saved_settings(state: dict[str, Any]) -> dict[str, Any]:
    """A checkpoint's fixed settings, those added since it was saved at the value it had."""
    return {**_ADDED_LATER, **state["settings"]}


def new_run_info(**info: Any) -> dict[str, Any]:
    """run.json's start for a new bot: it takes the defaults of new bots (NEW_DEFAULTS)."""
    return {**info, "new_defaults": list(NEW_DEFAULTS)}


def with_old_defaults(config: NitroConfig, info: dict[str, Any], text: str) -> NitroConfig:
    """`config` with the old value of every setting in NEW_DEFAULTS that the bot (`info`, its run.json) was
    not made with and its settings file (`text`) leaves out."""
    given = tomllib.loads(text)
    made_with = info.get("new_defaults", [])
    for path, old in NEW_DEFAULTS.items():
        section, name = path.split(".")
        if path in made_with or name in given.get(section, {}):
            continue
        part = dataclasses.replace(getattr(config, section), **{name: old})
        config = dataclasses.replace(config, **{section: part})
    return config


def fixed_settings(config: NitroConfig) -> dict[str, Any]:
    values = {}
    for path in FIXED_SETTINGS:
        section, name = path.split(".")
        values[path] = getattr(getattr(config, section), name)
    return values


def with_settings(config: NitroConfig, changes: dict[str, Any]) -> NitroConfig:
    """`config` with `changes` (section.name -> value as a save or a settings file holds it: lists for
    tuples)."""
    for path, value in changes.items():
        section, name = path.split(".")
        held = tuple(value) if isinstance(value, list) else value
        part = dataclasses.replace(getattr(config, section), **{name: held})
        config = dataclasses.replace(config, **{section: part})
    return config


def _layers(text: str) -> list[Any] | None:
    """The layer sizes of the settings file `text`; None when it cannot be read (loading it says why)."""
    try:
        model = tomllib.loads(text).get("model", {})
    except tomllib.TOMLDecodeError:
        return None
    built_in = ModelConfig()
    return [model.get(name, list(getattr(built_in, name))) for name in ("shared", "policy", "value")]


def reads_any_cars(saved: dict[str, Any], config: NitroConfig) -> bool:
    """Whether the networks saved with the fixed settings `saved` and `config`'s have the same attention
    encoder, which reads any number of cars: then the game size and the room may differ."""
    return config.model.uses_attention and saved["model.encoder"] == config.model.encoder


def _free(path: str, saved: dict[str, Any], config: NitroConfig) -> bool:
    if path in ATTENTION_SETTINGS or path in TRANSFORMER_SETTINGS:
        return path not in encoder_settings(saved, config)
    if path in _FREE_WITH_ATTENTION and reads_any_cars(saved, config):
        return True
    room = config.env.obs_team_size
    return path in _FREE_WHEN_PADDED and room > 0 and saved["env.obs_team_size"] == room


def game_size_free(config: NitroConfig) -> tuple[str, ...]:
    """The game-size settings among the fixed ones that a bot saved with `config`'s may change between stop
    and resume: the size and room with an attention encoder, the size with a padded room."""
    saved = fixed_settings(config)
    return tuple(path for path in _FREE_WITH_ATTENTION if _free(path, saved, config))


def policy_rows(model_state: dict[str, Any]) -> int:
    """How many actions a saved policy chooses among: the outputs of its last layer."""
    layers = [int(k.split(".")[1]) for k in model_state if k.startswith("policy.") and k.endswith(".weight")]
    return int(model_state[f"policy.{max(layers)}.bias"].shape[0])


def actions_problem(model_state: dict[str, Any], what: str = "This save") -> str | None:
    """Why a saved policy (`what`) cannot be used here, when it does not choose among the action table's
    actions; None when it does."""
    rows, table = policy_rows(model_state), _core.num_actions()
    if rows == table:
        return None
    return (
        f"{what} chooses among {rows} actions, but this version of NitroLearn has {table}: it was made by "
        "another version and cannot be used here"
    )


def portable(path: Path, run: Path | None = None) -> str:
    """`path` as saves record it: relative to the bot's folder `run` or to NitroLearn's folder when it is
    inside one, so the folders of this computer above them are not recorded; else as it is."""
    if path.is_absolute():
        for folder in filter(None, (run, PROJECT)):
            for base in (folder, folder.resolve()):
                if path.is_relative_to(base):
                    return path.relative_to(base).as_posix() or "."
    return str(path)


def all_settings(config: NitroConfig, run: Path | None = None) -> dict[str, Any]:
    """Every setting as a flat {"section.name": plain value} dict, saved with each checkpoint so a resume
    can say which settings changed; a path as `portable` gives it (`run`: the bot's folder)."""

    def flat(value: Any, prefix: str) -> dict[str, Any]:
        if isinstance(value, dict):
            return {k: v for key, item in value.items() for k, v in flat(item, f"{prefix}{key}.").items()}
        return {prefix.rstrip("."): value}

    def text(value: Any) -> str:
        return portable(value, run) if isinstance(value, Path) else str(value)

    plain = json.loads(json.dumps(dataclasses.asdict(config), default=text))
    return flat(plain, "")


def _items(flat: dict[str, Any]) -> dict[str, Any]:
    """`flat` with lists (the rewards, the state setters) spelled out item by item: `rewards[3].weight`."""
    out: dict[str, Any] = {}

    def add(value: Any, key: str) -> None:
        if isinstance(value, dict):
            for name, item in value.items():
                add(item, f"{key}.{name}")
        elif isinstance(value, list):
            for i, item in enumerate(value):
                add(item, f"{key}[{i}]")
        else:
            out[key] = value

    for key, value in flat.items():
        add(value, key)
    return out


def changed_settings(saved: dict[str, Any], current: dict[str, Any], moved: bool = False) -> list[str]:
    """'section.name: saved -> current' for every setting that differs (paths aside: they may move). With
    `moved` (a bot unpacked on another computer), a file at another path under its own name is no change."""
    return [f"{key}: {before} -> {after}" for key, before, after in setting_changes(saved, current, moved)]


def setting_changes(
    saved: dict[str, Any], current: dict[str, Any], moved: bool = False
) -> list[tuple[str, str, str]]:
    """(setting, saved value, current value) for every setting that differs, as `changed_settings`."""
    saved, current = _items(saved), _items(current)
    return [
        (key, str(saved.get(key, "(none)")), str(current.get(key, "(none)")))
        for key in sorted(saved.keys() | current.keys())
        if not (
            key.startswith("paths.")
            or saved.get(key) == current.get(key)
            or (moved and _moved(saved.get(key), current.get(key)))
        )
    ]


class UnreadableSave(Exception):
    """A save that cannot be read, in plain words: which, where, and what to do. `in_window`: the same for the
    dashboard, without paths and commands to type."""

    def __init__(self, words: str, in_window: str, locked: bool = False) -> None:
        super().__init__(words)
        self.in_window = in_window
        self.reader = ""  # what the reader of the file said, for "Show details"
        self.locked = locked  # only held by another program or not ours to open: not damaged


def not_empty(path: Path) -> Path:
    """`path`; EOFError for an empty file, which newer PyTorch calls an old kind of save instead."""
    if path.stat().st_size == 0:
        raise EOFError(f"{path.name} is empty")
    return path


def unreadable_reason(err: BaseException) -> str:
    """Why a save file could not be read, in plain words."""
    if isinstance(err, OSError):
        return f"it could not be read ({err.strerror or err})"
    if isinstance(err, EOFError):
        return "it is empty (cut short while it was written, as by a crash, a power cut or a full disk)"
    return "it is damaged or cut short (as by a crash, a power cut or a full disk while it was written)"


def _readers(bad: list[tuple[Path, BaseException]]) -> str:
    """What PyTorch or the system said of each save it could not read, a line each."""
    return "\n".join(
        f"The save at {int(path.name):,} steps: {type(err).__name__}: {str(err).partition(chr(10))[0][:300]}"
        for path, err in bad
    )


def disk_full(err: BaseException) -> bool:
    """Whether a write failed because the disk (or this user's share of it) is full."""
    return isinstance(err, OSError) and (
        err.errno in (errno.ENOSPC, getattr(errno, "EDQUOT", None))
        or getattr(err, "winerror", None) in (39, 112)
    )


def blank(text: str) -> bool:
    """Whether a file's text holds nothing: empty, or the zeros a power cut leaves in a file on Windows."""
    return not text.strip("\0\ufeff \t\r\n")


# A blank settings file of a bot: every setting would silently be at its default, its rewards included.
EMPTY_SETTINGS = "the settings file is empty (cut short, as by a crash, a power cut or a full disk)"


def _warn(line: str) -> None:
    print(f"WARNING: {line}", file=sys.stderr, flush=True)


def _digest(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


# A new bot's name: a folder on any system, and a word a command takes without quotes.
NAME = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.-]{0,63}$")
# Names Windows keeps for devices (and drops a trailing dot), so no folder can have them.
_RESERVED = {"con", "prn", "aux", "nul", *(f"{port}{i}" for port in ("com", "lpt") for i in range(1, 10))}


def name_problem(name: str) -> str:
    """Why a new bot cannot be called `name`, or "". Names of bots already there are not held to this."""
    if len(name) > 64:
        return f"a bot's name is at most 64 characters ({len(name)} given)"
    if not NAME.fullmatch(name):
        return (
            "a bot's name uses letters, digits, '-', '_' and '.' (no spaces) and starts with a letter "
            "or digit"
        )
    if name.endswith(".") or name.split(".")[0].lower() in _RESERVED:
        return f"'{name}' cannot name a folder on Windows: pick another name"
    return ""


def bot_names(runs: Path) -> list[str]:
    """The bots in `runs`, the one changed last first."""
    found = [p.parent for p in runs.glob("*/run.json") if not p.parent.name.startswith(".")]
    return [p.name for p in sorted(found, key=lambda p: p.stat().st_mtime, reverse=True)]


def bots_hint(name: str, runs: Path) -> str:
    """The bot probably meant by `name`, and the bots there are (the first 10)."""
    names = bot_names(runs)
    if not names:
        return "There are no bots there yet."
    lower = {n.lower(): n for n in reversed(names)}
    close = difflib.get_close_matches(re.split(r"[\\/]", name)[-1].lower(), list(lower), n=1, cutoff=0.6)
    meant = f"Did you mean {lower[close[0]]}? " if close else ""
    more = f" and {len(names) - 10} more" if len(names) > 10 else ""
    return f"{meant}Your bots: {', '.join(names[:10])}{more}."


def no_run(name: str, runs: Path) -> str:
    """What to say when there is no bot called `name` in `runs`."""
    return f"There is no run called '{name}' in {runs.resolve()}. {bots_hint(name, runs)}"


def resume_command(folder: RunFolder) -> str:
    """The command that carries on `folder`'s run, with --runs when its runs folder is not the default."""
    runs, name = folder.root.parent, folder.root.name
    elsewhere = runs.resolve() != Path("runs").resolve()
    quoted = name if NAME.fullmatch(name) else f'"{name}"'
    return f"{COMMAND} resume {quoted}" + (f' --runs "{runs}"' if elsewhere else "")


def _moved(saved: Any, current: Any) -> bool:
    """Paths to files of the same names: the files moved (another computer), nothing changed. A pack
    names a file outside the folders it knows by its name alone (`nitro.pack`)."""
    if isinstance(saved, list | tuple) and isinstance(current, list | tuple):
        return len(saved) == len(current) and all(
            _moved(a, b) or a == b for a, b in zip(saved, current, strict=True)
        )
    if not (isinstance(saved, str) and isinstance(current, str)):
        return False
    parts = [re.split(r"[\\/]", text) for text in (saved, current)]
    return any(len(path) > 1 for path in parts) and parts[0][-1] == parts[1][-1]


def _size(folder: Path) -> int:
    return sum(p.stat().st_size for p in folder.rglob("*") if p.is_file())


def read_copy_progress(work: Path) -> dict[str, Any] | None:
    """A replay copy's progress as it last wrote it into its folder `work` (`PRETRAIN_LIVE`), or None."""
    try:
        data = json.loads((work / PRETRAIN_LIVE).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    return data if isinstance(data, dict) else None


def numbered(names: Sequence[str]) -> list[str]:
    """The names as metrics labels: a repeated name gets a number from its second appearance on
    (`all_of`, `touch_ball`, `all_of` -> `all_of`, `touch_ball`, `all_of_2`), so no column is lost."""
    seen: dict[str, int] = {}
    labels = []
    for name in names:
        seen[name] = seen.get(name, 0) + 1
        labels.append(name if seen[name] == 1 else f"{name}_{seen[name]}")
    return labels


def source_paths(name: str, runs: Path) -> list[Path]:
    """Where a run to start from called `name` (start_from.run) is looked for: as given when it is a full
    path, else in the runs folder `runs`, then in the current folder."""
    named = Path(name)
    return [named] if named.is_absolute() else [runs / named, Path.cwd() / named]


def _toml(value: Any) -> str:
    if isinstance(value, bool):
        return str(value).lower()
    if isinstance(value, tuple | list):
        return f"[{', '.join(map(_toml, value))}]"
    return f'"{value}"' if isinstance(value, str) else str(value)


@dataclass(frozen=True)
class RunFolder:
    root: Path

    @property
    def settings(self) -> Path:
        return self.root / "settings.toml"

    @property
    def metrics(self) -> Path:
        return self.root / "metrics.csv"

    @property
    def report(self) -> Path:
        return self.root / "report.html"

    @property
    def log(self) -> Path:
        return self.root / "train.log"

    @property
    def checkpoints(self) -> Path:
        return self.root / "checkpoints"

    @property
    def info(self) -> Path:
        return self.root / "run.json"

    @classmethod
    def create(
        cls, runs: Path, name: str | None, settings: Path, start_from: dict[str, Any] | None = None
    ) -> RunFolder:
        """A new, empty run folder with a copy of the settings file; refuses to reuse an existing name.
        `start_from` (`nitro train --from`: run and save) is kept with it, so a restart before the first
        save still starts from that run."""
        name = name or time.strftime("run-%Y%m%d-%H%M%S")
        folder = cls(runs / name)
        text = settings.read_text(encoding="utf-8-sig")
        if folder.root.exists() and not folder._cut_short(text):
            again = (
                ""
                if folder.complete_checkpoints() or not folder.info.is_file()
                else f" It has no save yet: to start it again from {settings}, delete the folder "
                f"{folder.root} first."
            )
            raise FileExistsError(
                f"A run called '{name}' already exists in {runs}. To continue it, use: "
                f"{resume_command(folder)}.{again}"
            )
        from nitro.dashboard import edits

        folder.checkpoints.mkdir(parents=True, exist_ok=True)
        edits.save(folder.settings, text)
        # Relative paths in the copy keep meaning what they meant next to the original file. The file's name
        # and what the copy said are kept too, so a run that stops before its first save can read the file
        # again once it is fixed (`refresh_settings`).
        info = new_run_info(
            settings_dir=str(settings.resolve().parent),
            settings_file=settings.name,
            settings_copied=_digest(text),
        )
        if start_from:
            info["start_from"] = start_from
        edits.save(folder.info, json.dumps(info))  # last: with it the folder is a bot
        return folder

    def _cut_short(self, text: str) -> bool:
        """Whether this folder is only what `create` leaves when it is cut short (no run.json, no save, at
        most the settings `text`): no bot yet, so the name is free."""
        if self.info.exists() or (self.checkpoints.is_dir() and any(self.checkpoints.iterdir())):
            return False
        if self.settings.exists() and self.settings.read_text("utf-8", errors="replace") not in ("", text):
            return False
        ours = (self.checkpoints.name, self.settings.name)
        cut = tuple(f.name + "." for f in (self.settings, self.info))  # edits.save's partial files
        return self.root.is_dir() and all(
            p.name in ours or (p.name.startswith(cut) and p.suffix == ".partial") for p in self.root.iterdir()
        )

    def started_with(self) -> Path | None:
        """The settings file this run was made from (`nitro train`, `nitro new`), or None when not known."""
        info = json.loads(self.info.read_text(encoding="utf-8"))
        return Path(info["settings_dir"]) / info["settings_file"] if info.get("settings_file") else None

    def copy_settings(self, text: str, theirs: dict[str, Any]) -> None:
        """The run's copy becomes `text` (the file it was made from) with `theirs`, what the run takes over
        from the bot it starts from, written in. run.json keeps what both said, so `refresh_settings` can
        tell a copy the user edited from one only NitroLearn wrote."""
        from nitro.dashboard import edits

        copy = edits.written(text, theirs) if theirs else text
        edits.save(self.settings, copy)
        info = json.loads(self.info.read_text(encoding="utf-8"))
        info |= {"settings_copied": _digest(text), "settings_written": _digest(copy)}
        edits.save(self.info, json.dumps(info))

    def refresh_settings(
        self, theirs: Callable[[NitroConfig], dict[str, Any] | None] | None = None
    ) -> str | None:
        """For a run with no save yet: when the settings file it was made from changed since and the user did
        not edit the run's own copy, the copy becomes that file again (the run has nothing its networks must
        keep). `theirs` says what a run started with `nitro train --from` takes over from that bot under the
        changed settings; None: that bot cannot be read now, and the file waits. Not when an update gave one
        of NitroLearn's own files other layer sizes: nobody asked for another size of this run, and networks
        it starts from fit only the old ones. A sentence saying what was done or what to do;
        None when nothing changed. Raises ConfigError when a run started with --from finds mistakes in the
        changed file."""
        from nitro.dashboard import edits

        info = json.loads(self.info.read_text(encoding="utf-8"))
        original = self.started_with()
        if original is None or self.complete_checkpoints():
            return None
        try:
            text = original.read_text(encoding="utf-8-sig")
            copy = self.settings.read_text(encoding="utf-8-sig")
        except OSError:
            return None
        if text == copy or _digest(text) == info.get("settings_copied"):  # that file did not change
            return None
        if _digest(copy) != info.get("settings_written", info.get("settings_copied")):
            return (
                f"{original} changed since this run was made, but the run's own copy ({self.settings}) was "
                f"changed too, so the run uses its copy. To start it again from {original} instead, delete "
                f"the folder {self.root} and run: {self._train_command(original, text, copy)}"
            )
        taken: dict[str, Any] = {}
        if theirs is not None and "start_from" in info:
            try:
                config = self.load_settings(text=text)
            except ConfigError as err:
                raise ConfigError(original, err.issues) from None  # the file to fix, not the copy
            found = theirs(config)
            if found is None:
                return None
            taken = found
        begun = "start_from" in info or (self.root / PRETRAIN_COPY).is_dir()
        ours = original.parent.resolve() == (PROJECT / "configs" / "presets").resolve()
        made = edits.written(text, taken) if taken else text
        if ours and _layers(made) not in (None, _layers(copy)):
            why = "The networks this run starts from fit only the old sizes, so it" if begun else "This run"
            return (
                f"{original} has other layer sizes now than when this run was made (updates replace that "
                f"file). {why} keeps its own settings; to change one, edit {self.settings}."
            )
        self.copy_settings(text, taken)
        own = ", ".join(f"{path} = {_toml(value)}" for path, value in taken.items())
        kept = f", but with {own}: {info['start_from']['run']}'s own, which it starts from" if taken else ""
        return (
            f"{original} changed since this run was made, and the run has no save yet: it starts with the "
            f"new settings{kept}."
        )

    def _train_command(self, original: Path, text: str, copy: str) -> str:
        """The command that makes this run anew from the settings file `original` (`text`). A bot given with
        `nitro train --from` (run.json) stays given; without one the file alone says where the run starts.
        When --from or the run's own `copy` names another bot than the file does, a second line says how to
        start from the other one."""

        def table(settings: str, name: str) -> dict[str, Any]:
            try:
                found = tomllib.loads(settings).get(name)
            except tomllib.TOMLDecodeError:
                return {}
            return found if isinstance(found, dict) else {}

        def flags(start: dict[str, Any]) -> list[Any]:
            at = ["--from-at", start["at"]] if start.get("at") else []
            return ["--from", start["run"], *at] if start.get("run") else []

        def quoted(words: list[Any]) -> str:
            plain = re.compile(r"[\w./\\:+-]+")
            return " ".join(str(word) if plain.fullmatch(str(word)) else f'"{word}"' for word in words)

        given = json.loads(self.info.read_text(encoding="utf-8")).get("start_from", {})
        own, file = {**table(copy, "start_from"), **given}, table(text, "start_from")
        # `nitro train` refuses --from with a file that switches transfer learning off or [pretrain] on.
        refused = not file.get("enabled", True) or table(text, "pretrain").get("enabled", False)
        bot = flags(own) if own.get("enabled", True) and not refused else []
        words = ["nitro", "train", original, "--name", self.root.name, *(bot if given else [])]
        if self.root.parent.resolve() != Path("runs").resolve():
            words += ["--runs", self.root.parent]
        command = quoted(words)
        if bot and given and flags(file) not in ([], bot):
            command += (
                f"\nThat command starts from the bot given with --from: leave {quoted(bot)} out to start "
                "from the bot that file names."
            )
        elif bot and not given and flags(file) != bot:
            command += (
                "\nThat command starts from the bot that file names, or from scratch when it names none: add "
                f"{quoted(bot)} to start from the bot the run's own copy names."
            )
        return command

    def own_copy_note(self) -> str | None:
        """For a run with a save: that the settings file it was made from changed since, which changes nothing
        here; None when it did not. A shipped file (configs/) changes with updates, so it is left out."""
        info = json.loads(self.info.read_text(encoding="utf-8"))
        original = self.started_with()
        if (
            original is None
            or not info.get("settings_copied")
            or original.is_relative_to(PROJECT / "configs")
        ):
            return None
        try:
            # Only compared, so a letter saved in another encoding must not stop the resume.
            text = original.read_text(encoding="utf-8-sig", errors="replace")
            copy = self.settings.read_text(encoding="utf-8-sig", errors="replace")
        except OSError:
            return None
        if text == copy or _digest(text) == info["settings_copied"]:
            return None
        if in_window():
            return (
                "The starter this bot was made from has changed. This bot keeps its own settings: change "
                "them in its Settings tab."
            )
        return f"{original} changed, but this bot uses its own copy: {self.settings}. Edit that one."

    def load_settings(self, state: dict[str, Any] | None = None, text: str | None = None) -> NitroConfig:
        """The run's settings (or `text` as its settings file); with `state` (a checkpoint), refuses changes
        its networks cannot follow.

        A start_from kept in run.json (`nitro train --from`) is laid over the file's [start_from], all but
        its switch: `enabled = false` in the file means from scratch."""
        info = json.loads(self.info.read_text(encoding="utf-8"))
        base_dir = Path(info["settings_dir"])
        if text is None:
            try:
                text = self.settings.read_text(encoding="utf-8-sig")
            except UnicodeDecodeError:
                raise ConfigError(self.settings, [ConfigIssue("", NOT_UTF8)]) from None
            if blank(text) and info.get("settings_copied") != _digest(text):
                raise ConfigError(self.settings, [ConfigIssue("", EMPTY_SETTINGS)])
        config = with_old_defaults(
            parse_toml(text, NitroConfig, file=self.settings, base_dir=base_dir), info, text
        )
        if "start_from" in info:
            given = {**info["start_from"], "enabled": config.start_from.enabled}
            config = dataclasses.replace(config, start_from=dataclasses.replace(config.start_from, **given))
        meshes = info.get("collision_meshes")  # this computer's, set by `nitro unpack`
        if meshes and not (config.paths.collision_meshes / "soccar").is_dir():
            paths = dataclasses.replace(config.paths, collision_meshes=Path(meshes))
            config = dataclasses.replace(config, paths=paths)
        if state is not None:
            saved, lines = saved_settings(state), KeyLocator(text)
            issues = [
                ConfigIssue(
                    path,
                    f"was {_toml(saved[path])} when the run was saved, and its saved networks only fit that",
                    lines.line_of(path),
                    "put it back, or start a new run (nitro train) to change it",
                )
                for path, value in fixed_settings(config).items()
                if saved[path] != value and not _free(path, saved, config)
            ]
            if issues:
                raise ConfigError(self.settings, issues)
        return config

    def save_checkpoint(
        self,
        state: dict[str, Any],
        agent_steps: int,
        keep: int,
        milestone_steps: int,
        kept: bool = False,
        copy_so_far: dict[str, Any] | None = None,
    ) -> Path:
        """Writes `state` as the checkpoint at `agent_steps`; keeps the newest `keep`, the milestones and
        every checkpoint saved `kept` (never pruned). `copy_so_far` marks
        a save of an unfinished copy of replays.

        A milestone is the first checkpoint of every `milestone_steps` agent steps (0: none).
        """
        final = self.checkpoints / f"{agent_steps:012d}"
        partial = final.with_name(final.name + ".partial")
        # A save interrupted by a kill or a power cut leaves a `.partial` folder behind, at any step count.
        for stale in self.checkpoints.glob("*.partial"):
            shutil.rmtree(stale, ignore_errors=True)
        import torch  # here, not at the top: the dashboard reads runs without loading PyTorch (1.4 GB)

        def write() -> None:
            try:
                partial.mkdir(parents=True)
                with (partial / "state.pt").open("wb") as file:
                    torch.save(state, file)
                    file.flush()
                    os.fsync(file.fileno())
                if kept:
                    (partial / _KEPT).write_text("kept through pruning\n", encoding="utf-8")
                if copy_so_far is not None:
                    (partial / COPY_SO_FAR).write_text(json.dumps(copy_so_far), encoding="utf-8")
            except BaseException:
                shutil.rmtree(partial, ignore_errors=True)  # a full disk gets its space back
                raise

        try:
            write()
        except OSError as err:
            if not disk_full(err) or not self._make_room(final, keep, milestone_steps):
                raise
            write()
        if final.exists():
            shutil.rmtree(final)
        os.replace(partial, final)
        # Saves at more steps than this one were passed over on resuming (they do not read): they are
        # left where they are and do not count, or the run's new saves would be pruned in their stead.
        complete = [path for path in self.complete_checkpoints() if path <= final]
        for old_save in self._surplus(complete, keep, milestone_steps):
            # One that cannot go now (Windows: another program reads it) goes with a later save: it is no
            # reason to stop training.
            shutil.rmtree(old_save, ignore_errors=True)
        timeline.note(self.root, timeline.SAVE, steps=agent_steps)
        return final

    def _make_room(self, final: Path, keep: int, milestone_steps: int) -> bool:
        """For a save `final` that did not fit on the disk: deletes the saves it replaces before it is written
        instead of after, oldest first and no more than needed. False, with nothing deleted, when they would
        not make enough room, or when the newest save that reads is one of them."""
        from nitro.dashboard.bots import readable

        before = [path for path in self.complete_checkpoints() if path < final]
        old = self._surplus([*before, final], keep, milestone_steps)

        def reads(path: Path) -> bool:
            """Every byte read against its checksum, not loaded: a giant bot's save fills the memory."""
            try:
                with zipfile.ZipFile(path / "state.pt") as archive:
                    return readable(path / "state.pt") and archive.testzip() is None
            except (OSError, zipfile.BadZipFile, EOFError, zlib.error):
                return False

        if not old or next((path for path in reversed(before) if reads(path)), old[0]) in old:
            return False
        # The next save is about as big as the newest; an older one is often a few bytes smaller.
        need = 0.99 * _size(before[-1]) - shutil.disk_usage(self.checkpoints).free
        going: list[Path] = []
        for path in old:
            going.append(path)
            need -= _size(path)
            if need <= 0:
                break
        if need > 0:
            return False
        for path in going:
            shutil.rmtree(path, ignore_errors=True)
        return True

    @staticmethod
    def _surplus(complete: Sequence[Path], keep: int, milestone_steps: int) -> list[Path]:
        """The saves of `complete` (oldest first) that are not kept: neither the newest `keep`, nor a
        milestone, nor one saved `kept`."""
        milestones: dict[int, Path] = {}
        if milestone_steps:
            for path in complete:
                milestones.setdefault(int(path.name) // milestone_steps, path)
        long = set(milestones.values())
        return [path for path in complete[:-keep] if path not in long and not (path / _KEPT).is_file()]

    def keep_save(self, agent_steps: int, words: str | None) -> None:
        """Marks the finished save at `agent_steps` so that no later save removes it, with the person's own
        `words` on it ("" for none); None takes the mark away. OSError when the save is gone, ValueError for a
        save kept for another reason."""
        save = self.checkpoints / f"{agent_steps:012d}"
        mark = save / _KEPT
        if mark.is_file() and self.kept_words(save) is None:
            raise ValueError("this save is kept by the training itself")
        if words is None:
            mark.unlink(missing_ok=True)
        elif not (save / "state.pt").is_file():
            raise FileNotFoundError(save)
        else:
            mark.write_text(_KEPT_BY_YOU + " ".join(words.split()) + "\n", encoding="utf-8")

    @staticmethod
    def kept_words(save: Path) -> str | None:
        """The words on a save the person keeps ("" for none); None for one they did not mark."""
        try:
            text = (save / _KEPT).read_text(encoding="utf-8", errors="replace")
        except OSError:
            return None
        return text[len(_KEPT_BY_YOU) :].strip() if text.startswith(_KEPT_BY_YOU) else None

    def cap_saves(self, gb: float, milestone_steps: int) -> tuple[list[str], bool]:
        """Deletes saves while they take more than `gb` GB (run.saves_disk_gb): the oldest ordinary
        saves first, then the oldest milestones; never the newest or one saved `kept`. Returns what was
        deleted, in plain words, and whether the saves left still take more than `gb`."""
        complete = self.complete_checkpoints()
        sizes = {path: _size(path) for path in complete}
        total, cap = sum(sizes.values()), gb * 1e9
        milestones: dict[int, Path] = {}
        if milestone_steps:
            for path in complete:
                milestones.setdefault(int(path.name) // milestone_steps, path)
        free = [p for p in complete[:-1] if not (p / _KEPT).is_file()]
        kept_long = set(milestones.values())
        order = [p for p in free if p not in kept_long] + [p for p in free if p in kept_long]
        deleted = []
        for path in order:
            if total <= cap:
                break
            shutil.rmtree(path, ignore_errors=True)
            total -= sizes[path]
            kind = "milestone save" if path in kept_long else "save"
            deleted.append(
                f"deleted the {kind} at {int(path.name):,} steps ({sizes[path] / 1e9:.2f} GB) to keep the "
                f"saves under {gb:g} GB (run.saves_disk_gb)"
            )
        return deleted, total > cap

    def save_folders(self) -> list[Path]:
        """The folders named as finished checkpoints, oldest first, not looked into."""
        if not self.checkpoints.is_dir():
            return []
        return sorted(p for p in self.checkpoints.iterdir() if _CHECKPOINT.match(p.name))

    def complete_checkpoints(self) -> list[Path]:
        """Finished checkpoints, oldest first (folders still named `.partial` were interrupted)."""
        return [p for p in self.save_folders() if (p / "state.pt").is_file()]

    def copy_so_far(self, saves: Sequence[Path] | None = None) -> dict[str, Any] | None:
        """How far the copy of replays is in the newest save, when that save holds an unfinished copy:
        {"learned": replays, "limit": replays}; None for any other save, or none. `saves`: its
        `complete_checkpoints` when known."""
        complete = self.complete_checkpoints() if saves is None else saves
        if not complete:
            return None
        try:
            note = json.loads((complete[-1] / COPY_SO_FAR).read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return None
        return note if isinstance(note, dict) else None

    def drop_copy_so_far(self) -> None:
        """Deletes the saves of an unfinished copy of replays: the copy is finished or made anew."""
        for path in self.complete_checkpoints():
            if (path / COPY_SO_FAR).is_file():
                shutil.rmtree(path)

    def after_gone(self, agent_steps: int) -> int:
        """For a bot to be started from the save at `agent_steps`, which newer ones have pushed out since: the
        steps of the save after it. 0 when it is there, never was, or none came after it."""
        steps = [int(path.name) for path in self.complete_checkpoints()]
        later = [n for n in steps if n > agent_steps]
        if agent_steps in steps or not later:
            return 0
        noted = any(e.get("steps") == agent_steps for e in timeline.read(self.root))
        return later[0] if noted or self._trained_to(agent_steps) else 0

    def _trained_to(self, agent_steps: int) -> bool:
        """Whether an iteration ended at exactly `agent_steps`, as one does at every save."""
        try:
            with self.metrics.open(encoding="utf-8", errors="replace") as file:
                return any(line.startswith(f"{agent_steps},") for line in file)
        except OSError:
            return False

    def load_checkpoint(self, agent_steps: int) -> dict[str, Any] | None:
        """The finished checkpoint saved at exactly `agent_steps` agent steps, or None; UnreadableSave when it
        does not read."""
        for path in self.complete_checkpoints():
            if int(path.name) == agent_steps:
                try:
                    return self._load(path)
                except UNREADABLE as err:
                    saves = self._steps(self.complete_checkpoints())
                    unreadable = UnreadableSave(
                        f"{self._unreadable([(path, err)])} It was left where it is. Saves: {saves}.",
                        f"Its save at {agent_steps:,} steps "
                        + (
                            "cannot be opened now: another program may be using it. Try again in a moment, "
                            "or "
                            if isinstance(err, OSError)
                            else "is damaged or cut short, as by a crash or a full disk. "
                        )
                        + ("pick" if isinstance(err, OSError) else "Pick")
                        + " another of its saves.",
                        isinstance(err, OSError),
                    )
                    unreadable.reader = _readers([(path, err)])
                    raise unreadable from err
        return None

    def load_latest(
        self, warn: Callable[[str], None] = _warn, training: bool = False
    ) -> dict[str, Any] | None:
        """The newest save that reads, or None when there is none. Saves that do not read (cut short by a
        crash, a power cut or a full disk) are said through `warn` and left where they are; the newest one
        before them is used. UnreadableSave when no save reads. `training`
        on from it: a save another program only holds is waited for, then refused, never passed over (training
        from the one before would leave two lines of saves, and the next start would drop the shorter one)."""
        complete = self.complete_checkpoints()
        if complete:
            import torch  # noqa: F401 - here: a PyTorch that does not load is no damaged save
        bad: list[tuple[Path, BaseException]] = []
        for path in reversed(complete):
            try:
                state = self._load_patiently(path) if training else self._load(path)
            except UNREADABLE as err:
                bad.append((path, err))
                if training and isinstance(err, PermissionError):
                    break
                continue
            if bad and in_window():
                newest = "Its newest save" if len(bad) == 1 else f"Its {len(bad)} newest saves"
                print(_readers(bad), file=sys.stderr, flush=True)
                warn(
                    f"{newest} could not be read, so the one before is used: at {int(path.name):,} steps. "
                    "Nothing was deleted."
                )
            elif bad:
                warn(
                    f"{self._unreadable(bad)} {'It was' if len(bad) == 1 else 'They were'} left where "
                    f"{'it is' if len(bad) == 1 else 'they are'}; '{self.root.name}' goes on from the save "
                    f"before, at {int(path.name):,} agent steps."
                )
            return state
        if not bad:
            return None
        locked = any(isinstance(err, OSError) for _, err in bad)
        if locked:
            fine = "They are not damaged. " if all(isinstance(err, OSError) for _, err in bad) else ""
            words = (
                f"NitroLearn cannot open its saves right now. {fine}Close programs that may use them (an "
                "antivirus, a backup, OneDrive), then start it again."
            )
        else:
            words = (
                "Its only save cannot be read"
                if len(bad) == 1
                else f"None of its {len(bad)} saves can be read"
            ) + (
                ". That happens when a crash, a power cut or a full disk cuts a save short. Its settings and "
                "rewards are fine. Set the damaged saves aside, then press Start training to begin again."
            )
        what_to_do = (
            f"Close programs that may use it (an antivirus, a backup), then run: {resume_command(self)}"
            if locked
            else f"{'It was' if len(bad) == 1 else 'They were'} left where "
            f"{'it is' if len(bad) == 1 else 'they are'}, and '{self.root.name}' has no other save. To start "
            f"it again from the beginning, move the folder {self.checkpoints} somewhere else, then run: "
            f"{resume_command(self)}"
        )
        unreadable = UnreadableSave(
            f"{self._unreadable(bad)} {what_to_do}",
            words,
            locked,
        )
        unreadable.reader = _readers(bad)
        raise unreadable

    def _load_patiently(self, path: Path) -> dict[str, Any]:
        """`_load`, waiting up to `_HELD_SECONDS` for a program that holds the file (an antivirus)."""
        until = time.monotonic() + _HELD_SECONDS
        while True:
            try:
                return self._load(path)
            except PermissionError:
                if time.monotonic() >= until:
                    raise
                time.sleep(0.25)

    def _load(self, path: Path) -> dict[str, Any]:
        import torch

        # Checkpoints hold only tensors and plain values, so PyTorch's safe loader is enough.
        state: dict[str, Any] = torch.load(
            not_empty(path / "state.pt"), map_location="cpu", weights_only=True
        )
        return state

    def _unreadable(self, bad: list[tuple[Path, BaseException]]) -> str:
        """'The save of 'x' at 2,000 agent steps (path) cannot be read: why.' for one save or several."""
        if len(bad) == 1:
            path, err = bad[0]
            return (
                f"The save of '{self.root.name}' at {int(path.name):,} agent steps ({path / 'state.pt'}) "
                f"cannot be read: {unreadable_reason(err)}."
            )
        return (
            f"{len(bad)} saves of '{self.root.name}' in {self.checkpoints} cannot be read (at "
            f"{self._steps([p for p, _ in bad])} agent steps): {unreadable_reason(bad[0][1])}."
        )

    @staticmethod
    def _steps(paths: Sequence[Path]) -> str:
        return ", ".join(f"{int(p.name):,}" for p in sorted(paths)) or "none"
