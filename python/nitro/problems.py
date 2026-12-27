"""What went wrong, for a person: any exception, or the end of a command's output, as a plain sentence, the
buttons that put it right and the technical text kept for "Show details" and the report. The one place for
this: the window's answers, a failed job, the bot's page and the commands started from the window all use it.

A sentence says what happened, whether anything was lost and what to press. It never holds a command, a
setting's file path, an exception's name or an error number (`is_raw`, `has_command`)."""

from __future__ import annotations

import contextlib
import re
import shutil
import sys
import time
import traceback
import urllib.error
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

Action = dict[str, Any]  # {"do": what the page runs, "label": the button's text, ...what it needs}

SAID = 3  # the exit code of a command started from the window that ended by saying why (nitro.__main__)
DETAIL_LINES = 40

SAFE = "Your bots and saves are safe."
REPAIR: Action = {"do": "repair", "part": "", "label": "Repair NitroLearn"}
ADD_RUST: Action = {"do": "repair", "part": "rust", "label": "Add the build tools"}
CHECK_PC: Action = {"do": "check_pc", "label": "Check this PC"}
GET_ARENA: Action = {"do": "get_arena", "label": "Get the arena files"}
REPORT: Action = {"do": "report", "label": "Copy a report"}
CONVERTED: Action = {"do": "converted_replays", "label": "Open Converted replays"}
DOWNLOAD: Action = {"do": "download_replays", "label": "Download replays"}
# The Settings tab's advice for a full card or PC (nitro.dashboard.setting_help.GOALS).
LESS_MEMORY: Action = {"do": "open_wish", "wish": "memory", "label": "Make it need less memory"}
UPDATE: Action = {"do": "update", "label": "Update NitroLearn"}
# Windows' own page that frees space; elsewhere there is none.
FREE_SPACE: tuple[Action, ...] = (
    ({"do": "open_storage", "label": "Open Windows storage settings"},) if sys.platform == "win32" else ()
)

FULL = "The disk is full. Free some space, then try again. What was saved before is safe."
MEMORY = "The PC ran out of memory. Close other programs, then try again. What was saved before is safe."
CARD_MEMORY = (
    "The graphics card ran out of memory. Close games and browsers, then try again. What was saved before is "
    "safe."
)
ARENA = f"The arena files (the stadium your bot plays in) are missing or damaged. {SAFE}"
PART = (
    "A part of NitroLearn is missing or blocked (an antivirus may have removed it). "
    f"{SAFE} Repair NitroLearn, or install it again into the same folder."
)
UNFINISHED = f"NitroLearn's last update was not finished. {SAFE} Repair NitroLearn to finish it."
CLOSED = (
    "It was closed before it was done (by Windows, the Task Manager or a lack of memory). Your bot is not "
    "changed. Try again."
)
CLOSED_TRAINING = (  # the same for training, which had learned since its last save
    "Training was closed from outside (by Windows, the Task Manager or a lack of memory). What was saved "
    "before is safe; what it learned after that is lost. Start it again to go on."
)
_AGAIN = "Try again; if it happens again, copy a report on the Help page and ask for help."
FAULT = f"This stopped because of a fault in NitroLearn. {_AGAIN}"
FAULT_TRAINING = f"Training stopped because of a fault in NitroLearn. What was saved before is safe. {_AGAIN}"
NOT_DONE = 'This could not be done. "Show details" says why.'
CONVERTER = "The part that converts replays is missing. Repair NitroLearn: that brings it. Nothing was lost."
OFFLINE = "There was no answer from the internet. Check your connection, then try again. Nothing was lost."


@dataclass(frozen=True)
class Problem:
    text: str
    details: str = ""
    actions: list[Action] = field(default_factory=list)

    def view(self, key: str = "error") -> dict[str, Any]:
        """As the page gets it: the sentence under `key`, with the details and buttons there are."""
        out: dict[str, Any] = {key: self.text}
        if self.details and _adds(self.details, self.text):
            out["details"] = self.details
        if self.actions:
            out["actions"] = self.actions
        return out


def _adds(details: str, text: str) -> bool:
    """Whether `details` say more than the sentence above them."""
    said = " ".join(text.split())
    return any(line.strip() and " ".join(line.split()) not in said for line in details.splitlines())


@dataclass(frozen=True)
class _Known:
    pattern: re.Pattern[str]
    text: str | Callable[[re.Match[str]], str]
    actions: tuple[Action, ...] = ()
    always: bool = False  # also in place of a sentence that is plain already
    listed: bool = False  # also for a settings file's list of mistakes, whose own words fit many others


# The newest one with technical text, for the report on the Help page.
@dataclass(frozen=True)
class Kept:
    problem: Problem
    bot: str
    at: float


_newest: Kept | None = None


def keep(problem: Problem, bot: str = "") -> None:
    global _newest
    if problem.details:
        _newest = Kept(problem, bot, time.time())


def newest() -> Kept | None:
    return _newest


def _known(
    pattern: str,
    text: str | Callable[[re.Match[str]], str],
    *actions: Action,
    always: bool = False,
    listed: bool = False,
) -> _Known:
    return _Known(re.compile(pattern, re.IGNORECASE | re.DOTALL), text, actions, always, listed)


def _setting(path: str, label: str) -> Action:
    return {"do": "open_setting", "path": path, "label": label}


def _set(path: str, value: Any, label: str) -> Action:
    return {"do": "set_setting", "path": path, "value": value, "label": label}


def _last_part(path: str) -> str:
    return re.split(r"[\\/]", path.rstrip("\\/"))[-1]


def _file(found: re.Match[str]) -> str:
    return _last_part(found["file"])


def full(path: Path) -> str:
    """`FULL` with the drive `path` is on and what is free there, where that can be told."""
    with contextlib.suppress(OSError, StopIteration):
        free = shutil.disk_usage(next(at for at in path.parents if at.is_dir())).free
        if path.is_absolute() and free < 2**30:
            where = f"Drive {path.drive}" if path.drive else "The disk"
            return FULL.replace("The disk is full.", f"{where} is full: {free / 2**20:,.0f} MB free.")
    return FULL


# The first that fits is said. A setting's button is given only where the bot is known (`_for_bot`).
KNOWN = (
    _known(
        r"no space left on device(?:: '(?P<file>[^'\n]+)')?|\[errno 28\]|winerror 112|"
        r"not enough space on the disk",
        lambda m: full(Path(m["file"])) if m["file"] else FULL,
        *FREE_SPACE,
        {"do": "open_bot_folder", "label": "Open its folder"},
    ),
    _known(  # a trainer's own words for these two (nitro.ending, nitro.cli)
        r"the pc ran out of memory\.(?! Close)",
        "The PC ran out of memory. Close other programs, or lower Games played at once, then start it again. "
        "What was saved before is safe.",
        LESS_MEMORY,
        always=True,
    ),
    _known(
        r"the graphics card ran out of memory\. Close games and browsers, or lower",
        lambda m: m.string,
        LESS_MEMORY,
    ),
    _known(r"cuda out of memory|cuda error: out of memory|outofmemoryerror", CARD_MEMORY, LESS_MEMORY),
    _known(
        r"memoryerror|unable to allocate|not enough memory|cannot allocate memory|winerror 1455|"
        r"paging file is too small",
        MEMORY,
        LESS_MEMORY,
    ),
    _known(
        r"fetching the meshes failed",
        "The arena files could not be downloaded. Nothing was lost. Check your internet connection, then try "
        "again. If it keeps happening, an antivirus or this network may block it.",
        GET_ARENA,
        always=True,
    ),
    _known(
        r"run\.missing_data = 'stop'",
        "Training did not start: some of what this bot trains with is not here. Nothing is lost. Get what is "
        "missing, or train without it.",
        _set("run.missing_data", "warn", "Train without it"),
        CONVERTED,
    ),
    _known(
        r"collision[ _]mesh|arena meshes|arena files \(|\.cmf\b|fetch-meshes",
        ARENA,
        GET_ARENA,
        always=True,
        listed=True,
    ),
    _known(
        r"found no nvidia driver|no cuda gpus are available|torch not compiled with cuda|"
        r"cuda is not available|torch\.cuda\.is_available\(\) is false",
        "This bot is set to use an NVIDIA graphics card, but none can be used on this PC. Its saves are "
        "safe. "
        "Let it pick the device by itself, or update the card's driver and restart the PC.",
        _set("run.device", "auto", "Pick the device by itself"),
        CHECK_PC,
    ),
    _known(
        r"cuda error|cudnn|nvrtc|cublas|graphics card stopped answering",
        "The graphics card stopped answering. That can happen when the PC slept or its driver was updated. "
        "What was saved before is safe. Start it again; if it happens again, restart the PC and update the "
        "card's driver.",
        {"do": "carry_on", "label": "Carry on"},
        CHECK_PC,
    ),
    _known(r"compiled core .*older than|coreoutofdate", UNFINISHED, REPAIR),
    _known(
        r"dll load failed|error loading \"?[^\n]*\.dll|winerror 126|winerror 1114|winerror 193|"
        r"no module named '(?:nitro|torch|numpy|tomlkit|webview|pyarrow)|cannot import name '_core'|"
        r"msvcp140|\bimporterror\b|\bmodulenotfounderror\b",
        PART,
        REPAIR,
        CHECK_PC,
    ),
    _known(
        r"none of its \d+ saves can be read|its only save cannot be read",
        lambda m: m.string,
        {"do": "set_aside_saves", "label": "Set the damaged saves aside"},
    ),
    _known(
        r"cannot open its saves right now",
        lambda m: m.string,
        {"do": "carry_on", "label": "Try again"},
    ),
    _known(
        r"pytorchstreamreader|unpicklingerror|corrupted|central directory",
        "This save is damaged, so it cannot be used. Pick another save. Its settings and rewards are fine.",
    ),
    _known(
        r"wandb login|not logged in on this pc",
        "This bot sends its charts to Weights & Biases, but nobody is logged in to it on this PC, so it did "
        "not start. Nothing is lost. Keep the charts on this PC, or switch them off.",
        {"do": "wandb_login", "label": "Log in to Weights & Biases"},
        _set("wandb.mode", "offline", "Keep the charts on this PC"),
        _set("wandb.enabled", False, "Switch Weights & Biases off"),
    ),
    _known(
        r"wandb package is not installed",
        "This bot is set to send its charts to Weights & Biases, but that part is not installed, so it did "
        "not start. Nothing is lost.",
        _set("wandb.enabled", False, "Switch Weights & Biases off"),
        REPAIR,
    ),
    _known(
        r"w&b could not start",
        "The online charts (Weights & Biases) could not start, so training did not start. Nothing is lost.",
        _set("wandb.mode", "offline", "Keep the charts on this PC"),
        _set("wandb.enabled", False, "Switch Weights & Biases off"),
        always=True,
    ),
    _known(
        r"start_from\.run: there is no run or save called '(?P<name>[^']*)'",
        lambda m: (
            f"It should start from {_last_part(m['name'])}, but there is no bot of that "
            "name any more. Pick another bot to start from, or switch that off to start from zero."
        ),
        _setting("start_from.run", "Pick another bot"),
        _set("start_from.enabled", False, "Start from zero"),
    ),
    _known(
        r"start_from: (?P<name>\S+)[^\n]* cannot start this run: (?P<what>.+?)(?:\. Change this|$)",
        lambda m: (
            f"The brain of {m['name']} does not match this bot's, so it cannot start from it. "
            f"{_capital(titled(m['what']))}. Give this bot the same settings, or start from zero."
        ),
        _setting("start_from.run", "Open Start from another bot"),
        _set("start_from.enabled", False, "Start from zero"),
        always=True,
    ),
    _known(
        r"pretrain\.enabled and start_from",
        "Learning from replays first and starting from another bot are both switched on. Pick one of the "
        "two.",
        _set("pretrain.enabled", False, "Start from the other bot"),
        _set("start_from.enabled", False, "Learn from replays"),
    ),
    _known(
        r"multi-model bot .*cannot start from another bot",
        "A multi-model bot cannot start from another bot yet. Switch that off, then start it.",
        _set("start_from.enabled", False, "Start from zero"),
    ),
    _known(
        r"if the exploiter finished \(policy\.pt",
        "The notes of one of its exploiters are damaged, so they cannot play. Its saves are safe. It can "
        "train on without exploiters.",
        _set("exploiters.enabled", False, "Train without exploiters"),
        always=True,
    ),
    _known(
        r"several graphics cards train one bot on linux only",
        "Training one bot on several graphics cards does not work on Windows. Nothing is lost.",
        _set("run.cards", 1, "Use one graphics card"),
    ),
    _known(
        r"(?P<file>[^\n:]+?) is not a folder \(pretrain\.replays\)",
        lambda m: (
            f"The replay folder {_file(m)} is not there any more. Choose another folder, or download "
            "some replays. Nothing was lost."
        ),
        _setting("pretrain.replays", "Choose a folder"),
        DOWNLOAD,
    ),
    _known(
        r"no replays \(\.replay files\) in",
        "No replays were found to learn from. Save some in the game (Match History, Save Replay), choose "
        "another folder, or download some.",
        _setting("pretrain.replays", "Choose a folder"),
        DOWNLOAD,
    ),
    _known(
        r"opponents\.my_bots: (?:there is no bot called '(?P<name>[^']*)')?",
        lambda m: (
            (
                f"The bot {m['name']} it should play against is not here any more."
                if m["name"]
                else "One of the bots it should play against cannot be used."
            )
            + " Take it off the list, or pick another."
        ),
        _setting("opponents.my_bots", "Open the list of opponents"),
    ),
    _known(
        r"writes recordings or match logs",
        "The RLBot bot it should play against saves its matches, so it cannot be used here. Pick another "
        "one, or a copy that does not.",
        _setting("opponents.bot", "Pick another RLBot bot"),
    ),
    _known(
        r"no rlbot bot at|opponents\.bot\b|outsideboterror",
        "The RLBot bot to play against could not be used: it is not in the folder you chose, or it does not "
        "start. Pick its folder again, or set its share of the games to 0.",
        _setting("opponents.bot", "Pick its folder"),
    ),
    _known(
        r"(?P<file>[^\n:]+?\.replay) has not been converted yet",
        lambda m: f"{_file(m)} has to be converted first. Convert its folder, then try again.",
        CONVERTED,
        always=True,
    ),
    _known(
        r"(?P<file>[^\n:]+?) cannot be scored: .*not an rlpr recording",
        lambda m: (
            f"{_file(m)} is damaged or is not a converted replay. Pick another, or convert the replay again."
        ),
        CONVERTED,
        always=True,
    ),
    _known(
        r"replays are already being converted",
        "Replays are being converted already. Wait until that is done, or stop it on the Resources page.",
        CONVERTED,
        always=True,
    ),
    _known(
        r"not a nitro-replicar file|nitro-replicar file of the wrong size",
        "A converted replay is damaged (cut off while it was saved), so it cannot be used. Nothing else "
        "is lost. Download or convert more replays.",
        DOWNLOAD,
        always=True,
    ),
    _known(
        r"nitro-replicar|replay converter|needs pyarrow|ready-made converters",
        CONVERTER,
        REPAIR,
        always=True,
    ),
    _known(r"does not know the new list of replays", lambda m: m.string, UPDATE),
    _known(
        r"packed (?:with|by) (?:a newer|another version of )?.*update nitrolearn",
        lambda m: m.string,
        UPDATE,
    ),
    _known(
        r"no converted (?P<size>\dv\d )?replays(?! to download)",
        lambda m: f"There are no converted {m['size'] or ''}replays to copy. Convert some first.",
        CONVERTED,
        always=True,
    ),
    _known(
        r"recordingfetcherror|rocketsim's recordings",
        "The recorded games this bot starts from could not be downloaded. Nothing is lost. Check the "
        "internet, "
        "then press Start again: it tries by itself.",
        always=True,
    ),
    _known(
        r"training problem:|losses are nan|nan or infinit",
        "The learning went wrong, so training stopped to protect the bot. Its last save is safe. Lower the "
        "learning rate, then start it again.",
        _setting("ppo.policy_lr", "Open the learning rate"),
        always=True,
    ),
    _known(
        r"must be checked (?:first|before it can teach)|checked again before it can teach",
        "This specialist has not been checked yet, so it cannot teach. The check takes a minute or two.",
        {"do": "check_specialist", "label": "Check this specialist"},
        always=True,
    ),
    _known(
        r"no specialist package called '(?P<name>[^']*)'",
        lambda m: (
            f"The specialist {m['name']} is not on this PC. Pick another one from the list, or remove "
            "this lesson."
        ),
        always=True,
    ),
    _known(
        r"was .+? when the run was saved, and its saved networks only fit",
        "A setting that is fixed once a bot has a save was changed in its settings file. Its saves are safe. "
        "Put it back, or make a new bot from this one to change it.",
        {"do": "put_back", "label": "Put it back"},
        always=True,
        listed=True,
    ),
    _known(
        r"not saved as utf-8",
        "Its settings file was saved in a way NitroLearn cannot read. Its saves are safe. Repair the file: a "
        "copy of it is kept.",
        {"do": "repair_settings", "label": "Repair the file"},
        always=True,
        listed=True,
    ),
    _known(
        r"unicodedecodeerror|codec can't decode",
        "A file this needs is damaged, or was saved in another way, so it could not be read. If you have a "
        "copy of it, put it back in its folder.",
        {"do": "open_bot_folder", "label": "Open its folder"},
        always=True,
    ),
    _known(
        r"settings file does not exist|no such file or directory: '[^'\n]*settings\.toml'",
        "Its settings file is missing. Its saves are still there. If you have a copy of that file, put it "
        "back in its folder.",
        {"do": "last_settings", "label": "Take the settings of its last save"},
        {"do": "open_bot_folder", "label": "Open its folder"},
        always=True,
    ),
    _known(
        r"settings file has a mistake: fix that first|settings cannot be read: fix them first",
        "Its settings file has a mistake, so this cannot start. Its saves are safe. Put that right first.",
        {"do": "last_settings", "label": "Go back to the settings of its last save"},
        {"do": "open_settings_file", "label": "Open its settings file"},
        always=True,
    ),
    _known(
        r"problems? in [^\n]*\.toml:",
        lambda m: settings_mistake(m.string),
        {"do": "last_settings", "label": "Go back to the settings of its last save"},
        {"do": "open_settings_file", "label": "Open its settings file"},
        always=True,
        listed=True,
    ),
    _known(
        r"jsondecodeerror|expecting (?:value|property name|',' delimiter)",
        "One of this bot's files is damaged. Its saves are still in its folder. If you have a copy of it, "
        "put "
        "it back there.",
        {"do": "open_bot_folder", "label": "Open its folder"},
    ),
    _known(
        r"the server answered \d+",
        "The server did not hand it over: it may be busy, or this network blocks it. What was downloaded is "
        "kept. Try again in a few minutes.",
        always=True,
    ),
    _known(
        r"certificate_verify_failed|certificate verify|sslerror",
        "An antivirus or the network blocks the secure connection, so nothing could be fetched. Nothing was "
        "lost. Allow NitroLearn there, then try again.",
        always=True,
    ),
    _known(
        r"winerror 100(?:48|13)|errno 98\b|address already in use|only one usage of each socket address",
        "Another program, or a second NitroLearn, is using what this needs. Close it or restart the PC, then "
        "try again. Nothing was lost.",
        always=True,
    ),
    _known(
        r"urlopen error|getaddrinfo|connection (?:refused|reset|aborted)|timed out|timeouterror|"
        r"remotedisconnected|incompleteread|network is unreachable|name resolution|"
        r"(?:winerror|errno) 1[01]0\d\d",
        OFFLINE,
        always=True,
    ),
    _known(
        r"badgzipfile|not a gzipped file",
        "This recorded game is damaged. Record the game again. Nothing else was lost.",
    ),
    _known(
        r"badzipfile|bad crc-32|not a zip file|file is truncated",
        "This file is damaged. Copy or download it again, then try again. Nothing was changed.",
    ),
    _known(
        r"bot program is missing|ready-made bot program|program that plays it in RLBot is missing",
        "The program that plays your bot in RLBot is missing. Your bot is safe. Repair NitroLearn: that "
        "brings it. Then make the RLBot bot again.",
        REPAIR,
    ),
    _known(
        r"own rust rewards needs|rustc|cargo|maturin|c compiler|link\.exe|could not compile",
        "Building this needs the build tools, which are missing here or did not work. NitroLearn still runs "
        "as before.",
        ADD_RUST,
    ),
    _known(
        r"permission denied|access is denied|winerror (?:5|32|33)\b|being used by another process|"
        r"read-only file system|permissionerror",
        "NitroLearn could not open or write one of its files. Close programs that may use it (an antivirus, "
        "a backup, OneDrive), then try again. What was saved before is safe.",
        CHECK_PC,
    ),
)

_ERROR_LINE = re.compile(r"^(?:[A-Za-z_]\w*\.)*[A-Za-z_]\w*(?:Error|Exception|Interrupt|Warning)(?::.*)?$")
_RAW = re.compile(
    r"Traceback \(|^\s*File \"|\b[A-Za-z_.]*[a-z](?:Error|Exception)\b|\b(?:errno|winerror)\b|exit code|"
    r"with code -?\d|invalid literal|could not convert string|to unpack|has no attribute|"
    r"not subscriptable|"
    r"keyword argument|positional argument|out of "
    r"range|\bNoneType\b|\b0x[0-9a-f]{4,}|\bcodec\b|\bCUDA\b|\bNaN\b|\btorch\.|\b_core\b|\.dll\b|"
    r"\.py:\d|\bcargo\b|"
    r"\brustc\b|\bmaturin\b|\bpip\b|\bPyPI\b|^\^+$|\bmat1\b|strerror|central directory",
    re.IGNORECASE | re.MULTILINE,
)
# A command to type, a flag, or a place to type it.
_COMMAND = re.compile(
    r"(?:\.[\\/])?nitro(?:\.sh|\.cmd)? (?:train|resume|watch|export|eval|skills|ab|new|pack|unpack|surgery|"
    r"doctor|update|rebuild|practice|specialist|ladder|gauntlet|strength|wandb|pretrain|reward-check|"
    r"check-settings|score-replay|convert-replays|get-replays|fetch-\w+|install-rlbot|import-\w+|dashboard|"
    r"carry-on|copy-save|pc-test)\b|\.\\nitro\b|\./nitro\.sh|(?<![\w-])--[a-z][\w-]+|(?<![\w-])-(?:Rust|Torch|Parts)\b|"
    r"\binstall\.(?:sh|ps1)|\bpip install|\bwandb login|\bgit (?:merge|pull|fetch|commit)|\bcommand line\b|"
    r"\b(?:a|the|your) terminal\b|\bPowerShell\b|\bsudo\b|\bCtrl\+C\b",
)
_PATH_WORD = re.compile(r"\b[a-z]\w*(?:\.[a-z]\w*)+\b")


def is_raw(text: str) -> bool:
    """Whether `text` holds Python's, PyTorch's, Rust's or the system's own words."""
    return _RAW.search(text) is not None


def has_command(text: str) -> bool:
    """Whether `text` names a command, a flag or a place to type one."""
    return _COMMAND.search(text) is not None


def without_commands(text: str) -> str:
    """`text` without what names a command: brackets that hold one go, then the sentences that do."""
    if not has_command(text):
        return text
    text = re.sub(r"\s*\([^()]*\)", lambda m: "" if has_command(m[0]) else m[0], text)
    kept = []
    for line in text.split("\n"):
        sentences = re.split(r"(?<=[.!?])\s+(?=[A-Z'\"])", line)
        kept.append(" ".join(s for s in sentences if not has_command(s)))
    return "\n".join(line for line in kept if line.strip()).strip()


def titled(text: str) -> str:
    """`text` with each setting by its name in the Settings tab instead of its place in the file."""
    from nitro.dashboard import describe

    def named(match: re.Match[str]) -> str:
        title = describe.title(match[0])
        return f'"{title}"' if title else match[0]

    text = re.sub(r"\s*\(((?:[a-z]\w*\.)+[a-z]\w*)\)", lambda m: "" if describe.title(m[1]) else m[0], text)
    text = _PATH_WORD.sub(named, text)
    return re.sub(r"(\"[^\"\n]+\") = (['\"]?)([^\s'\",;)]+)\2", r"\1 set to \3", text)


def plain_words(text: str) -> str:
    """A sentence of ours for the window: settings by their titles, commands left out. "" when nothing of
    it is left."""
    return titled(without_commands(text)).strip()


def settings_mistake(printed: str) -> str:
    """The mistakes `ConfigError` lists, for a person: no line numbers, settings by their titles."""
    found = mistakes(printed)
    one = printed.count("\n  - ") < 2
    lead = "Its settings file has a mistake" if one else "Its settings file has mistakes"
    return f"{lead}, so NitroLearn cannot use it. {found}"


def mistakes(printed: str) -> str:
    """Only the mistakes, at most three, and that nothing is lost."""
    found = re.findall(r"^\s*- (?:line (\d+)|file)(?:, ([^:\n]+))?: (.+)$", printed, re.MULTILINE)
    said = []
    for line, path, message in found:
        if "TOML" in message or "cannot be read" in message:
            said.append(f"Line {line} is not written the way a settings file is" if line else message)
        elif unknown := re.match(r"'([^']+)' is not a known setting", message):
            where = f"Line {line}" if line else "It"
            said.append(f"{where} names a setting that does not exist ({unknown[1]})")
        else:
            said.append(about(path, message))
    more = f" And {len(said) - 3} more." if len(said) > 3 else ""
    return " ".join(f"{_capital(line.rstrip('.'))}." for line in said[:3]) + more + " Nothing is lost."


def listed_mistake(line: str) -> str:
    """One mistake as Check a settings file lists it: "- line 12, env.tick_skip: must be ..."."""
    found = re.match(r"-\s*(line \d+|file)(?:, ([^:\s]+))?: (.+)$", line)
    if found is None:
        return plain_words(line) or line
    message = re.sub(r"\s*\(TOML says: .*\)$", "", found[3])
    where = f"{found[1].capitalize()}: " if found[1] != "file" else ""
    return where + (about(found[2], message) if found[2] else message)


def about(path: str, message: str) -> str:
    """One mistake of a settings file: its setting's title, then what is wrong with it."""
    from nitro.config.loader import ConfigIssue
    from nitro.dashboard import edits

    return plain_words(edits.said(ConfigIssue(path, message), "")) or message


def from_error(err: BaseException, bot: str = "") -> Problem:
    """`err` for a person. `bot`: whom it is about, for the buttons that need one."""
    from nitro.dashboard import safe  # its words for files and folders

    raw = "".join(traceback.format_exception_only(type(err), err)).strip()
    known = _match(raw)
    actions = _for_bot(Problem("", "", list(known[0].actions)), bot, raw).actions if known else []
    details = _traced(err, raw)
    if isinstance(err, OSError) and err.errno is not None and not isinstance(err, _NET):
        if known is not None and known[0].always:
            return Problem(_words(known[0], known[1]), details, actions)
        return Problem(safe.plain(err), details, [a for a in actions if a["do"] != "check_pc"])
    if isinstance(err, shutil.Error):
        return Problem(safe.plain(err), details)
    said = str(err.args[0]) if isinstance(err, KeyError) and err.args else str(err)
    # NitroLearn's own errors, and the built-in ones it raises with a sentence.
    mine = type(err).__module__.startswith("nitro.") or type(err) in (ValueError, KeyError, LookupError)
    if mine and " " in said and _is_plain(said) and not (known and known[0].always):
        return Problem(said, getattr(err, "details", ""), actions)
    if known is not None:
        return Problem(_words(known[0], known[1]), details, actions)
    if mine and " " in said and not is_raw(said) and (words := plain_words(said)):
        return Problem(words, raw)
    if type(err).__module__.startswith("nitro.") and " " in said:  # said on purpose: no fault
        return Problem(NOT_DONE, details, [REPORT])
    return Problem(FAULT, details, [REPORT])


def _traced(err: BaseException, raw: str) -> str:
    """`err` with the last calls that led to it, for whoever looks for the fault."""
    if err.__traceback__ is None:
        return raw
    lines = "".join(traceback.format_exception(type(err), err, err.__traceback__)).rstrip().splitlines()
    return "\n".join(lines[-DETAIL_LINES:])


def from_output(text: str, code: int | None = None, bot: str = "", *, training: bool = False) -> Problem:
    """The end of a failed command's output (`text`, from its start line on) for a person. `code`: its exit
    code; one that ended without giving a reason was closed from outside. `bot`: whose it was, for the
    buttons. `training`: it trained, so what it learned since its last save is gone."""
    lines = [line.rstrip() for line in text.splitlines() if line.strip() and not line.startswith("$ nitro ")]
    raised = "Traceback (most recent call last)" in text
    reason = _raised(lines) if raised else _last_words(lines)
    found = _read(lines, reason, raised, code, bot)
    if raised and code == SAID and found.text == FAULT and not is_raw(lines[-1]) and " " in lines[-1]:
        return Problem(lines[-1].strip(), found.details)  # what nitro.cli said of it, after the traceback
    if training and found.text in _TRAINING:
        return Problem(_TRAINING[found.text], found.details, found.actions)
    return found


_TRAINING = {CLOSED: CLOSED_TRAINING, FAULT: FAULT_TRAINING}


def _read(lines: list[str], reason: str, raised: bool, code: int | None, bot: str) -> Problem:
    details = "\n".join(lines[-DETAIL_LINES:])
    known = _match(reason)
    if known is None and raised:
        known = _match("\n".join(line for line in lines if _ERROR_LINE.match(line)))
    if known is not None:
        plain_already = not known[0].always and not raised and _is_plain(reason)
        words = reason if plain_already else _words(known[0], known[1])
        return _for_bot(Problem(words, details, list(known[0].actions)), bot, reason)
    if raised:
        return Problem(FAULT, details, [REPORT])
    if not lines or (code is not None and code not in (0, SAID) and not _gives_reason(lines)):
        return Problem(CLOSED, details)
    words = plain_words(reason)
    if not words or is_raw(words):
        return Problem(FAULT, details, [REPORT])
    again = [a for k in KNOWN if k.text == words for a in k.actions]  # a sentence of these, printed already
    return _for_bot(Problem(words, details, again), bot, reason)


def ends_raw(text: str) -> bool:
    """Whether a command's output ends in a traceback's error, with nothing after it for a person."""
    lines = [line for line in text.splitlines() if line.strip()]
    return "Traceback (most recent call last)" in text and bool(_ERROR_LINE.match(lines[-1].strip()))


def from_words(said: str, bot: str = "") -> Problem:
    """A reason kept from before (how a bot's training last ended, or a start failed) for a person."""
    problem = _read(said.splitlines(), said, "Traceback (" in said, SAID, bot)
    if problem.text == FAULT:
        return Problem(FAULT_TRAINING, problem.details, problem.actions)
    return problem if problem.text != said else Problem(said, "", problem.actions)


def _match(raw: str) -> tuple[_Known, re.Match[str]] | None:
    mistakes_listed = re.search(r"^(?:[\w.]+: )?\d+ problems? in ", raw, re.MULTILINE) is not None
    for known in KNOWN:
        if mistakes_listed and not known.listed:
            continue
        if (found := known.pattern.search(raw)) is not None:
            return known, found
    return None


def _words(known: _Known, found: re.Match[str]) -> str:
    return known.text if isinstance(known.text, str) else known.text(found)


def _for_bot(problem: Problem, bot: str, reason: str) -> Problem:
    """The buttons that need a bot get it (and go without one); a specialist's check and a folder to
    convert get their names from the reason."""
    actions = []
    for action in problem.actions:
        action = dict(action)
        if action["do"] in _NEEDS_BOT:
            if not bot:
                continue
            action["bot"] = bot
        elif action["do"] == "get_arena" and bot:  # into the folder that bot looks in
            action["bot"] = bot
        if action["do"] == "check_specialist":
            name = re.search(r"specialist (?:package )?'([^']+)'", reason)
            if name is None:
                continue
            action["name"] = name[1]
        actions.append(action)
    folder = re.search(r"converted yet: convert its folder first[^\"\n]*\"([^\"\n]+)\"", reason)
    if folder is not None:
        convert = {"do": "convert_folder", "folder": folder[1], "label": "Convert its folder"}
        actions = [convert]
    return Problem(problem.text, problem.details, actions)


_NET = (urllib.error.URLError, ConnectionError, TimeoutError)
_NEEDS_BOT = frozenset(
    {
        "open_setting",
        "open_wish",
        "set_setting",
        "set_aside_saves",
        "repair_settings",
        "last_settings",
        "put_back",
        "open_settings_file",
        "open_bot_folder",
        "carry_on",
    }
)
_REASON = re.compile(
    r"^(?:It |None of |Its |Cannot |Could not |Nothing was |Training stopped|\d+ problems? in |Fetching |"
    r"The |There (?:is|are|was) |This |Another |'[^']+' |[\w .-]+ (?:has|is|cannot|could|needs|failed))"
)


def _raised(lines: list[str]) -> str:
    """The last error a traceback ends with, its further lines included."""
    at = [i for i, line in enumerate(lines) if _ERROR_LINE.match(line)]
    if not at:
        return "\n".join(lines[-3:])
    after = [line for line in lines[at[-1] :][:6] if not line.startswith(" ")]
    return "\n".join(after)


def _last_words(lines: list[str]) -> str:
    """What a command that ended by itself said last: a settings file's list of mistakes whole, else from the
    last line that opens a reason."""
    for i in range(len(lines) - 1, max(-1, len(lines) - 40), -1):
        if re.match(r"\d+ problems? in ", lines[i]):
            return "\n".join(lines[i:])
    for i in range(len(lines) - 1, max(-1, len(lines) - 6), -1):
        if _REASON.match(lines[i].strip()):
            return "\n".join(line.strip() for line in lines[i:])
    return lines[-1].strip() if lines else ""


def _gives_reason(lines: list[str]) -> bool:
    last = _last_words(lines)
    return bool(re.match(r"\d+ problems? in ", last)) or is_raw(last) or bool(_FAILED.search(last))


_FAILED = re.compile(
    r"\b(?:cannot|could not|can't|failed|missing|damaged|not |no |stopped|out of|full|already|must|needs?|"
    r"first|again)\b",
    re.IGNORECASE,
)


def _is_plain(text: str) -> bool:
    return not is_raw(text) and not has_command(text) and titled(text) == text


def _capital(text: str) -> str:
    return text[:1].upper() + text[1:]
