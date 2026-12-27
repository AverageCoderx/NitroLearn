"""The buttons that put a problem right (`nitro.problems` offers them): fetching the arena files, repairing
NitroLearn with its installer, a bot's damaged saves or settings file, and a specialist's check. Each keeps a
copy of what it changes; the page asks before each that changes something."""

from __future__ import annotations

import contextlib
import json
import os
import re
import shlex
import shutil
import sys
import threading
import time
import tomllib
from collections.abc import Callable
from pathlib import Path
from typing import TYPE_CHECKING, Any

import tomlkit

from nitro import ending, problems, update
from nitro.config.loader import ConfigError, ConfigIssue, parse_toml
from nitro.config.schema import PROJECT, NitroConfig
from nitro.dashboard import bots, describe, edits
from nitro.dashboard.jobs import CONSOLE, Job, Jobs
from nitro.dashboard.jobs import ending as job_ending
from nitro.dashboard.safe import safe as _safe
from nitro.dashboard.updating import CLOSE_SECONDS
from nitro.runs import NEW_DEFAULTS, RunFolder, all_settings, fixed_settings, new_run_info

ARENA = ".arena"  # the jobs list's names
SPECIALIST = ".specialist"


class Fixing:
    """Mixed into `Api`: every public method is callable from the page."""

    _project: Path
    _runs: Path
    _jobs: Jobs
    _window: Any
    _update_busy: Callable[[], str]

    if TYPE_CHECKING:

        def _folder(self, name: str) -> RunFolder: ...
        def _busy(self, name: str) -> str: ...
        def _ladder_blocked(self) -> str: ...
        def _ladder_busy(self) -> str: ...
        def _settings_dir(self, folder: RunFolder) -> Path: ...

    # ---------- the arena files ----------
    @_safe
    def get_arena_files(self, name: str = "") -> dict[str, Any]:
        """Downloads the arena's collision meshes (`nitro fetch-meshes`: 80 KB, hashes checked), when the
        button is pressed: into the folder bot `name` looks in, else NitroLearn's own."""
        job = self._jobs.get(ARENA, "arena")
        if job is None or job.done:
            config = bots.listed_settings(self._folder(name))[0] if name else None
            meshes = config.paths.collision_meshes if config else self._project / "collision_meshes"
            args = ["fetch-meshes", "--dest", str(meshes)]
            self._start_fresh(ARENA, "arena", args)
        return {"started": True}

    @_safe
    def arena_state(self) -> dict[str, Any]:
        return _state(self._jobs.get(ARENA, "arena"))

    def _start_fresh(self, bot: str, kind: str, args: list[str], what: str = "") -> None:
        folder = self._runs / ".dashboard" / kind
        folder.mkdir(parents=True, exist_ok=True)
        (folder / CONSOLE).unlink(missing_ok=True)
        self._jobs.start(bot, what or kind, args, folder)

    # ---------- NitroLearn itself ----------
    @_safe
    def repair(self, part: str = "") -> dict[str, Any]:
        """Closes the window, runs the installer again over this folder and opens NitroLearn again. `part`
        "rust" also adds the build tools. Bots, settings and saves are not touched by it."""
        if busy := self._update_busy():
            return {"error": busy.replace("before updating", "first")}
        reopen = update.reopen_command(sys.argv[1:])
        if self._window is None or (reopen is None and not update.WINDOWS):
            return {
                "error": "Close NitroLearn, then install it again into the same folder. Your bots and "
                "saves stay"
            }
        steps = update.installer_command(
            self._project, dev=update.developer_install(), add_rust=part == "rust"
        )
        pid, cwd = os.getpid(), Path.cwd()
        if update.WINDOWS:
            update.start_detached(
                update.finisher_command(pid, steps, reopen, cwd), self._project, console=True
            )
        else:
            log = self._runs / ".dashboard" / "repair-log.txt"
            both = f"{shlex.join(steps)} > {shlex.quote(str(log))} 2>&1; exec {shlex.join(reopen or [])}"
            update.start_detached(update.relaunch_command(pid, ["bash", "-c", both]), cwd, console=False)
        threading.Timer(CLOSE_SECONDS, self._window.destroy).start()
        return {"closing": True}

    # ---------- a bot's saves ----------
    @_safe
    def set_aside_saves(self, name: str) -> dict[str, Any]:
        """Renames the checkpoints folder of a bot none of whose saves reads, so it can start again from the
        beginning. Refused while one reads, or is only held by another program."""
        folder = self._free(name)
        saves = folder.complete_checkpoints()
        if not saves:
            return {"error": f"{name} has no saves to set aside"}
        for save in saves:
            with (save / "state.pt").open("rb") as file:  # locked: says so instead
                file.read(1)
            if bots.readable(save / "state.pt"):
                return {"error": f"A save of {name} can still be read, so nothing was moved. Start it again"}
        kept = folder.root / f"{folder.checkpoints.name}-damaged-{time.strftime('%Y%m%d-%H%M%S')}"
        folder.checkpoints.rename(kept)
        folder.checkpoints.mkdir()
        ending.clear(folder.root)
        return {"kept": kept.name}

    # ---------- a bot's settings file ----------
    @_safe
    def repair_settings(self, name: str) -> dict[str, Any]:
        """Saves a settings file an editor wrote in another encoding again as NitroLearn reads it."""
        folder = self._free(name)
        text = decoded(folder.settings.read_bytes())
        if text is None:
            return {"error": "This file is damaged: it holds no text NitroLearn can read"}
        _keep_copy(folder.settings)
        edits.save(folder.settings, text)
        return {"repaired": True}

    @_safe
    def last_settings(self, name: str) -> dict[str, Any]:
        """Writes the settings the bot's newest readable save was made with over a settings file that cannot
        be used."""
        folder = self._free(name)
        if (found := last_good(folder, self._settings_dir(folder))) is not None:
            steps, text = found
            _keep_copy(folder.settings)
            edits.save(folder.settings, text)
            ending.clear(folder.root)
            return {"restored": True, "from": f"its save at {steps:,} steps"}
        out: dict[str, Any] = {
            "error": f"{name} has no save that holds its settings, so nothing was changed. Put back a copy "
            "of its settings file, or make a new bot"
        }
        issues = _issues(folder, self._settings_dir(folder))
        actions = mends(folder, issues, self._settings_dir(folder)) if issues else starter(folder)
        return out | ({"actions": actions} if actions else {})

    @_safe
    def mend_setting(self, name: str, path: str, how: str) -> dict[str, Any]:
        """Puts the first mistake in the bot's settings file right (`how`: one of `HOW`), when it is still
        the one at `path` the button was drawn for. A copy of the file is kept."""
        folder = self._free(name)
        base = self._settings_dir(folder)
        issues = _issues(folder, base)
        if not issues or issues[0].path != path or how not in HOW:
            return {"error": "Its settings file has changed meanwhile. Look at its page again"}
        text = folder.settings.read_text(encoding="utf-8-sig")
        new = mended(text, issues[0], how, folder, base)
        if new is None:
            return {"error": "This mistake cannot be put right by itself. Open the settings file"}
        _keep_copy(folder.settings)
        edits.save(folder.settings, new)
        ending.clear(folder.root)
        return {"mended": True}

    @_safe
    def starter_settings(self, name: str) -> dict[str, Any]:
        """Writes a missing settings file again from the file the bot was made from."""
        folder = self._free(name)
        there = folder.settings.is_file() and not bots.blank(folder.settings)
        if there or not starter(folder):
            return {"error": "The file this bot was made from is not here any more, so nothing was changed"}
        made_from = _made_from(folder)
        assert made_from is not None
        text = made_from.read_text(encoding="utf-8-sig")
        if folder.started_with() is None:  # made in the window: its starter's later changes never reach it
            edits.save(folder.settings, text)
        else:
            folder.copy_settings(text, {})
        return {"restored": True}

    @_safe
    def repair_bot(self, name: str) -> dict[str, Any]:
        """Writes a damaged or missing run.json anew (where the settings came from, and which defaults the bot
        was made with); a damaged one is kept beside it."""
        folder = self._free(name)
        if not bots.damaged(folder) or not folder.settings.is_file():
            return {"error": "There is nothing to repair here"}
        flat: dict[str, Any] = {}
        for save in reversed(folder.complete_checkpoints()):
            if flat := bots.saved_settings(save / "state.pt"):
                break
        usual = all_settings(NitroConfig(), folder.root)
        info = new_run_info(settings_dir=str(PROJECT / "configs"))
        info["new_defaults"] = [p for p in NEW_DEFAULTS if flat.get(p, usual.get(p)) == usual.get(p)]
        kept = f"{folder.info.stem}-damaged-{time.strftime('%Y%m%d-%H%M%S')}{folder.info.suffix}"
        if folder.info.is_file():
            shutil.copy2(folder.info, folder.info.with_name(kept))
        edits.save(folder.info, json.dumps(info))
        return {"repaired": True}

    @_safe
    def put_back(self, name: str) -> dict[str, Any]:
        """Puts the settings that are fixed once a bot has a save back to what its newest save has."""
        folder = self._free(name)
        config = folder.load_settings()
        saves = folder.complete_checkpoints()
        saved = bots.save_facts(saves[-1] / "state.pt", True).get("settings", {}) if saves else {}
        now = json.loads(json.dumps(fixed_settings(config)))
        wrong = {
            path: value
            for path, value in json.loads(json.dumps(saved)).items()
            if path in now and now[path] != value
        }
        if not wrong:
            return {"error": "Nothing to put back: its settings fit its saves"}
        text = edits.written(folder.settings.read_text(encoding="utf-8-sig"), wrong)
        if found := edits.issues(text, folder.settings, self._settings_dir(folder)):
            return {"error": problems.about(found[0].path, found[0].message)}
        _keep_copy(folder.settings)
        edits.save(folder.settings, text)
        ending.clear(folder.root)
        return {"restored": [describe.title(path) or path for path in wrong]}

    def _free(self, name: str) -> RunFolder:
        """The bot's folder, when nothing uses it now."""
        folder = self._folder(name)
        if bots.running(folder) is not None:
            raise ValueError(f"{name} is training: stop it first")
        if busy := self._busy(name) or self._ladder_busy():
            raise ValueError(busy)
        return folder

    # ---------- a specialist ----------
    @_safe
    def check_specialist(self, name: str) -> dict[str, Any]:
        """Checks specialist `name` once, so it can teach (`nitro specialist check`)."""
        job = self._jobs.get(SPECIALIST, "specialist")
        if job is not None and not job.done:
            return {"error": "A specialist is being checked already. Wait until that is done"}
        if busy := self._ladder_blocked() or self._ladder_busy():
            return {"error": busy}
        meshes = str(self._project / "collision_meshes")
        self._start_fresh(SPECIALIST, "specialist", ["specialist", "check", str(name), "--meshes", meshes])
        return {"started": True}

    @_safe
    def specialist_check_state(self, name: str = "") -> dict[str, Any]:
        return _state(self._jobs.get(SPECIALIST, "specialist"))


def _state(job: Job | None) -> dict[str, Any]:
    if job is None:
        return {"state": "none"}
    if not job.done:
        return {"state": "running", "seconds": time.time() - job.started}
    if job.code == 0:
        return {"state": "done"}
    return {"state": "failed", **job_ending(job).view("why")}


_LAST_GOOD: dict[Path, tuple[tuple[str, ...], tuple[int, str] | None]] = {}


def last_good(folder: RunFolder, base_dir: Path) -> tuple[int, str] | None:
    """The steps of the bot's newest save that holds all its settings, and those as a settings file; None for
    none. Read again only when its saves changed."""
    saves = folder.complete_checkpoints()
    names = tuple(save.name for save in saves)
    known = _LAST_GOOD.get(folder.root)
    if known is None or known[0] != names:
        found = None
        for save in reversed(saves):
            flat = bots.saved_settings(save / "state.pt")
            if flat and (text := settings_text(flat, folder, base_dir)) is not None:
                found = int(save.name), text
                break
        known = _LAST_GOOD[folder.root] = (names, found)
    return known[1]


def _made_from(folder: RunFolder) -> Path | None:
    """The settings file the bot was made from, by a command (`started_with`) or in the window ("made_from"),
    when it is still there."""
    try:
        info = json.loads(folder.info.read_text(encoding="utf-8"))
        made_from = folder.started_with() or Path(info["settings_dir"]) / Path(info["made_from"]).name
        return made_from if made_from.is_file() else None
    except (OSError, ValueError, KeyError, TypeError, AttributeError):
        return None


def starter(folder: RunFolder) -> list[problems.Action]:
    """The button that writes a missing settings file from the one the bot was made from, when that is
    known and still here."""
    if _made_from(folder) is None:
        return []
    return [
        {
            "do": "starter_settings",
            "label": "Make a new settings file from its starter",
            "bot": folder.root.name,
        }
    ]


def _issues(folder: RunFolder, base_dir: Path) -> list[ConfigIssue]:
    try:
        text = folder.settings.read_text(encoding="utf-8-sig")
        parse_toml(text, NitroConfig, file=folder.settings, base_dir=base_dir)
    except ConfigError as err:
        return err.issues
    except (OSError, UnicodeDecodeError):
        pass
    return []


# ---------- one mistake in a settings file ----------
HOW = ("line", "rename", "drop", "saved", "usual", "nearest")  # what a button does about it
_LINES = 5  # lines taken out at most to make a file readable


def mends(folder: RunFolder, issues: list[ConfigIssue], base_dir: Path) -> list[problems.Action]:
    """The buttons that put the first mistake right, only those that do (tried on the text here)."""
    try:
        text = folder.settings.read_text(encoding="utf-8-sig")
    except (OSError, UnicodeDecodeError):
        return []
    out: list[problems.Action] = []
    issue = issues[0]
    for how in HOW:
        if len(out) == 2 or (label := _label(issue, how, folder)) is None:
            continue
        if mended(text, issue, how, folder, base_dir) is None:
            continue
        action = {"do": "mend_setting", "path": issue.path, "how": how, "label": label}
        out.append({**action, "bot": folder.root.name})
    return out


def _label(issue: ConfigIssue, how: str, folder: RunFolder) -> str | None:
    if not issue.path:
        return "Take that line out" if how == "line" and issue.line else None
    unknown = "not a known setting" in issue.message
    if how == "rename":
        meant = re.match(r"did you mean '([^']+)'", issue.hint or "")
        return f"Call it {meant[1]}" if unknown and meant else None
    if how == "drop":
        return "Take that line out" if unknown else None
    if unknown or how == "line":
        return None
    value = _value(issue, how, folder)
    if value is None:
        return None
    word = {"saved": "Use the value of its last save", "nearest": "Use the nearest allowed value"}
    return f"{word.get(how, 'Use the usual value')} ({_shown(value)})"


def _shown(value: Any) -> str:
    if isinstance(value, bool):
        return "on" if value else "off"
    return f"{value:,}" if isinstance(value, int) else str(value)


def _value(issue: ConfigIssue, how: str, folder: RunFolder) -> Any:
    """The value a button gives the setting; None when there is none to give."""
    if "[" in issue.path:  # an entry of a list (a reward): it has no usual or saved value by its place
        return _limit(issue.message) if how == "nearest" else None
    if how == "nearest":
        return _limit(issue.message)
    if how == "usual":
        value = all_settings(NitroConfig(), folder.root).get(issue.path)
    else:
        saves = folder.complete_checkpoints()
        value = bots.saved_settings(saves[-1] / "state.pt").get(issue.path) if saves else None
    return value if isinstance(value, (bool, int, float, str)) else None


def _limit(message: str) -> Any:
    found = re.search(r"must be at (?:most|least) (\S+), but is", message)
    if found is None:
        return None
    number = float(found[1].replace(",", ""))
    return int(number) if number.is_integer() else number


def mended(text: str, issue: ConfigIssue, how: str, folder: RunFolder, base_dir: Path) -> str | None:
    """`text` with `issue` put right; None when that does not take the mistake away."""
    if how == "line":
        new = _without_lines(text, issue)
    elif how == "rename":
        new = _renamed(text, issue)
    else:
        value = None if how == "drop" else _value(issue, how, folder)
        new = None if value is None and how != "drop" else _set(text, issue.path, value)
    if new is None:
        return None
    try:
        parse_toml(new, NitroConfig, file=folder.settings, base_dir=base_dir)
    except ConfigError as err:
        if any((i.path, i.message) == (issue.path, issue.message) for i in err.issues):
            return None
        if how != "line" and any("cannot be read" in i.message for i in err.issues):
            return None
    return new


def _without_lines(text: str, issue: ConfigIssue) -> str | None:
    lines, at = text.splitlines(keepends=True), issue.line
    for _ in range(_LINES):
        if at is None or at > len(lines) or lines[at - 1].lstrip().startswith("["):  # a whole section's name
            return None
        del lines[at - 1]
        try:
            tomllib.loads("".join(lines))
            return "".join(lines)
        except tomllib.TOMLDecodeError as err:
            found = re.search(r"line (\d+)", str(err))
            at = int(found[1]) if found else None
    return None


def _renamed(text: str, issue: ConfigIssue) -> str | None:
    meant, key = re.match(r"did you mean '([^']+)'", issue.hint or ""), issue.path.rpartition(".")[2]
    lines = text.splitlines(keepends=True)
    if meant is None or issue.line is None or issue.line > len(lines):
        return None
    lines[issue.line - 1] = re.sub(rf"\b{re.escape(key)}\b", meant[1], lines[issue.line - 1], count=1)
    return "".join(lines)


def _set(text: str, path: str, value: Any) -> str | None:
    """`text` with the setting at `path` (`rewards[1].weight`) set, or without it for None; a whole section
    is never taken out."""
    keys: list[str | int] = [
        int(word[1:-1]) if word.startswith("[") else word for word in re.findall(r"\[\d+\]|[^.\[\]]+", path)
    ]
    doc = tomlkit.parse(text)
    at: Any = doc
    try:
        for key in keys[:-1]:
            at = at[key]
        last: Any = keys[-1]
        if isinstance(at[last], (dict, list)):
            return None
        if value is None:
            del at[last]
        else:
            at[last] = value
    except (KeyError, IndexError, TypeError):
        return None
    return tomlkit.dumps(doc)


def decoded(data: bytes) -> str | None:
    """A text file's content whatever Windows' editors saved it as; None for what is no text."""
    if data.startswith((b"\xff\xfe", b"\xfe\xff")):
        with contextlib.suppress(UnicodeDecodeError):
            return data.decode("utf-16")
        return None
    if b"\0" in data:
        return None
    with contextlib.suppress(UnicodeDecodeError):
        return data.decode("utf-8-sig")
    return data.decode("cp1252", errors="replace")


def _keep_copy(file: Path) -> None:
    if file.is_file():
        name = f"{file.stem}-before-{time.strftime('%Y%m%d-%H%M%S')}{file.suffix}"
        shutil.copy2(file, file.with_name(name))


def settings_text(flat: dict[str, Any], folder: RunFolder, base_dir: Path) -> str | None:
    """A settings file that gives exactly the settings a save was made with (`runs.all_settings`); None when
    it would not (a save of another version)."""
    usual = all_settings(NitroConfig(), folder.root)
    doc: dict[str, Any] = {}
    for key, value in flat.items():
        if key not in usual or value == usual[key] or value is None:
            continue
        at = doc
        *sections, name = key.split(".")
        for section in sections:
            at = at.setdefault(section, {})
        at[name] = _placed(value, folder.root)
    text = tomlkit.dumps({"rewards": doc.pop("rewards")} | doc if "rewards" in doc else doc)
    text = "# Written by NitroLearn from the bot's save: the settings that save was made with.\n" + text
    try:
        tomllib.loads(text)
        made = parse_toml(text, NitroConfig, file=folder.settings, base_dir=base_dir)
    except (ConfigError, ValueError):
        return None
    now = all_settings(made, folder.root)
    known = [key for key in flat if key in now and not key.startswith("paths.")]
    same = all(now[key] == flat[key] for key in known)
    return text if same else None


def _placed(value: Any, root: Path) -> Any:
    """`value` for the file: no empty entries, and a file inside the bot's or NitroLearn's folder (kept
    without the folders above it, `runs.portable`) by its whole path."""
    if isinstance(value, dict):
        return {k: _placed(v, root) for k, v in value.items() if v is not None}
    if isinstance(value, list):
        return [_placed(v, root) for v in value]
    if isinstance(value, str) and ("/" in value or "\\" in value) and not Path(value).is_absolute():
        for base in (root, PROJECT):
            if (base / value).exists():
                return (base / value).as_posix()
    return value
