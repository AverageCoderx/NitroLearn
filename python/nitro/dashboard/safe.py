"""The wrapper of the window's calls: a problem comes back as {"error": "..."} in plain English, never as a
crash of the window, and numbers that are not finite as None (the window's JSON reader refuses them)."""

from __future__ import annotations

import contextlib
import errno
import functools
import inspect
import logging.handlers
import math
import os
import shutil
from collections.abc import Callable, Iterator
from pathlib import Path
from typing import Any

from nitro import problems
from nitro.config.loader import NOT_UTF8, ConfigError, ConfigIssue

log = logging.getLogger("nitro")
# Windows' own numbers: a file another program holds open ("permission denied" to Python), a full disk.
_IN_USE = (32, 33)
_DISK_FULL = 112
_REFUSED = 5  # "access denied": read-only, or a file or folder being replaced or renamed while it is open
_FULL = problems.FULL.rstrip(".")
LOG = "problems-log.txt"
# Calls whose `name` is not a bot there is.
_OTHER_NAMES = (
    "check_specialist",
    "specialist_check_state",
    "create_bot",
    "create_multi_model",
    "save_reward_set",
)


def safe(method: Callable[..., Any]) -> Callable[..., Any]:
    """Turns any exception into {"error": ...}, so one bad file never breaks the window; and a number that is
    not finite into None, since the window's JSON reader refuses Infinity and NaN (a settings file can hold
    `weight = inf`)."""

    first = [*inspect.signature(method).parameters][1:2]
    about_bot = first == ["name"] and method.__name__ not in _OTHER_NAMES

    @functools.wraps(method)
    def wrapped(*args: Any, **kwargs: Any) -> Any:
        try:
            return finite(method(*args, **kwargs))
        except Exception as err:
            bot = args[1] if about_bot and len(args) > 1 and isinstance(args[1], str) else ""
            if bot and isinstance(err, UnicodeDecodeError):
                err = _settings_encoding(args[0], bot) or err
            if bot and not isinstance(err, ConfigError) and (found := _damage(args[0], bot)):
                return found.view()
            said = problem(err, method.__name__, bot).view()
            return _with_deleted(args[0], said) if args else said

    return wrapped


def _with_deleted(api: Any, said: dict[str, Any]) -> dict[str, Any]:
    """A full disk's message also offers the deleted bots, when there are any: their space is not free yet."""
    from nitro.dashboard import deleted_bots

    runs = getattr(api, "_runs", None)
    if "disk is full" in str(said.get("error")) and runs is not None and deleted_bots.entries(runs):
        said["actions"] = [deleted_bots.OPEN, *said.get("actions", [])]
    return said


def _damage(api: Any, bot: str) -> problems.Problem | None:
    """What is wrong with the files of `bot`, with the button that puts it right, when that is why a call
    about it failed: the words of its page. A missing settings file has its own (`problems.from_error`)."""
    from nitro.dashboard import bots
    from nitro.runs import RunFolder

    with contextlib.suppress(Exception):  # then the call's own error is said
        folder = RunFolder(Path(getattr(api, "_runs", "")) / bot)
        if folder.settings.is_file() and folder.root.is_dir() and (text := bots.damaged(folder)):
            return problems.Problem(text, "", bots.problem_parts(folder, text)["problem_actions"])
    return None


def _settings_encoding(api: Any, bot: str) -> Exception | None:
    """The settings file's own error when that is the file of `bot` that is no UTF-8 text; else None: some
    other file is damaged."""
    file = Path(getattr(api, "_runs", "")) / bot / "settings.toml"
    try:
        file.read_text(encoding="utf-8-sig")
    except UnicodeDecodeError:
        return ConfigError(file, [ConfigIssue("", NOT_UTF8)])
    except OSError:
        pass
    return None


@contextlib.contextmanager
def logged(folder: Path) -> Iterator[None]:
    """Inside it, NitroLearn's warnings (`told`'s too) also go to a small file in `folder`: a window started
    from a shortcut has no console. A line that cannot be written is dropped."""
    file = _Quiet(folder / LOG, maxBytes=200_000, backupCount=1, encoding="utf-8", delay=True)
    file.setLevel(logging.WARNING)
    file.setFormatter(logging.Formatter("%(asctime)s %(levelname)s %(message)s"))
    console = logging.lastResort  # Python's own, used only by a logger with no handler: kept
    handlers = [file, console] if console else [file]
    for handler in handlers:
        log.addHandler(handler)
    try:
        yield
    finally:
        for handler in handlers:
            log.removeHandler(handler)
        file.close()


class _Quiet(logging.handlers.RotatingFileHandler):
    def handleError(self, record: logging.LogRecord) -> None:
        pass


def problem(err: Exception, doing: str, bot: str = "") -> problems.Problem:
    """`err` for a person, with its buttons (`bot`: whom it is about); Python's own words go to its details
    and the log."""
    found = problems.from_error(err, bot)
    if found.details:
        about = f" ({bot})" if bot else ""
        log.warning("%s%s: %s: %s\n%s", doing, about, type(err).__name__, err, found.details)
        problems.keep(found, bot)
    return found


def told(err: Exception, doing: str) -> str:
    return problem(err, doing).text


def plain(err: Exception) -> str:
    """An error with a file or folder, for a person: what went wrong and what to do, without Python's words
    and error numbers. No full stop at the end: the page adds one."""
    if isinstance(err, shutil.Error) and err.args and isinstance(err.args[0], list):
        # A folder's copy: a list of what failed, each with the text of its own error.
        if any(code in str(err) for code in (f"[Errno {errno.ENOSPC}]", f"[WinError {_DISK_FULL}]")):
            return _FULL
        return "Some files could not be copied. Close any program that uses them, then try again"
    if not isinstance(err, OSError) or err.errno is None:
        return problems.from_error(err).text
    path = Path(os.fsdecode(err.filename)) if isinstance(err.filename, (str, bytes)) else None
    name = path.name if path else "unknown"
    windows = getattr(err, "winerror", None)
    if windows in _IN_USE:
        return f"Another program has this file open: {name}. Close it, then try again"
    if err.errno == errno.ENOSPC or windows == _DISK_FULL:
        return problems.full(path).rstrip(".") if path else _FULL
    if err.errno in (errno.EACCES, errno.EPERM, errno.EROFS):
        folder = _folder(path) if path else "a folder it needs"
        close = "Close any program that has it open and check" if windows == _REFUSED else "Check"
        return f"NitroLearn may not use {folder}. {close} that it is not read-only, then try again"
    if err.errno == errno.ENOENT:
        if name.lower() in ("python", "python3", "python.exe", "pythonw.exe"):  # NitroLearn's own
            return problems.PART
        return f"This file is not there any more: {name}"
    if err.errno == errno.EISDIR:
        return f"{name} is a folder. Pick the file itself"
    return f"NitroLearn could not use {name if path else 'a file it needs'}. Try again"


def _folder(path: Path) -> str:
    try:
        folder = path if path.is_dir() else path.parent
    except OSError:  # its own folder may not be looked into
        folder = path.parent
    return f"the folder {folder}" if folder != Path() else f"the file {path.name}"


def finite(value: Any) -> Any:
    if isinstance(value, float):
        return value if math.isfinite(value) else None
    if isinstance(value, dict):
        return {key: finite(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [finite(item) for item in value]
    return value
