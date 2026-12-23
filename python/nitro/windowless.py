"""A start with no console to print to: the shortcuts open the dashboard with pythonw, whose stdout and stderr
are None, so a start that failed was silent. Here its reason goes to a log file, and on Windows a box says in
plain words what to do about it.

Only the standard library is used, so an install whose own modules cannot be imported is told as well."""

from __future__ import annotations

import contextlib
import ctypes
import errno
import io
import itertools
import re
import sys
import tempfile
import time
import traceback
import webbrowser
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any

LOG = Path(".dashboard") / "start-log.txt"  # in the runs folder, else the temporary folder
TITLE = "NitroLearn could not open"
_KEPT = 20_000  # characters of what was printed
_ERROR_IN_FRONT = 0x10 | 0x10000  # MB_ICONERROR, MB_SETFOREGROUND
_YES_NO, _YES = 0x4, 6  # MB_YESNO, IDYES
DOWNLOAD_PAGE = "https://github.com/AverageCoderx/NitroLearn/releases/latest"
REPAIR = (
    "NitroLearn could not open. Your bots and saves are safe.\n\nInstalling NitroLearn again into the same "
    "folder repairs it. Restart the PC first if it opened fine before."
)


class _Said(io.StringIO):
    """Keeps the first `_KEPT` characters: the window may stay open for days."""

    def write(self, text: str) -> int:
        if self.tell() < _KEPT:
            super().write(text)
        return len(text)


def opens_dashboard(argv: Sequence[str]) -> bool:
    return list(argv[:1]) == ["dashboard"] and sys.stderr is None


def watched(run: Callable[[], int], argv: Sequence[str]) -> int:
    """Runs `run`; when it raises or ends with a code other than 0, tells the user (`tell`)."""
    said, trace, failed = _Said(), "", None
    try:
        with contextlib.redirect_stdout(said), contextlib.redirect_stderr(said):
            code = run()
    except SystemExit as err:
        code = err.code if isinstance(err.code, int) else int(err.code is not None)
        if isinstance(err.code, str):
            trace = err.code
    except Exception as err:
        code, trace, failed = 1, traceback.format_exc(), err
    if code:
        tell(failed, said.getvalue() + trace or f"it ended with code {code}", argv)
    return code


def _held(err: Exception | None) -> str:
    """What a person can put right without installing again, or ""."""
    if not isinstance(err, OSError):
        return ""
    if err.errno == errno.ENOSPC or getattr(err, "winerror", None) in (39, 112):
        return "NitroLearn could not open: the disk is full. Free some space, then open it again."
    if isinstance(err, PermissionError):
        return (
            "NitroLearn could not open: another program holds one of its files. Close programs that may use "
            "its folder (an antivirus or a backup), or restart the PC, then open it again."
        )
    return ""


def tell(err: Exception | None, details: str, argv: Sequence[str]) -> None:
    """Adds `details` to the log and, on Windows, says in a message box what to do and where the log is; Yes
    opens the page to install NitroLearn again from."""
    file = _write(f"{time.strftime('%Y-%m-%d %H:%M:%S')} {TITLE}\n{details.strip()}\n\n", argv)
    held = _held(err)
    text = f"{held} Your bots and saves are safe." if held else REPAIR
    if file:
        text += f"\n\nIf that does not help, ask in NitroLearn's Discord and send this file:\n{file}"
    if not held:
        text += "\n\nOpen the download page now?"
    with contextlib.suppress(Exception):
        answer = _user32().MessageBoxW(None, text, TITLE, _ERROR_IN_FRONT | (0 if held else _YES_NO))
        if not held and answer == _YES:
            webbrowser.open(DOWNLOAD_PAGE)


def _nameless(text: str) -> str:
    """`text` without the user's name in its paths: the home folder, and any other user's folder."""
    with contextlib.suppress(RuntimeError):  # no home folder
        home = str(Path.home())
        for form in (home, home.replace("\\", "\\\\"), home.replace("\\", "/")):
            if len(home) > 3:
                text = re.sub(re.escape(form) + r"(?![\w-])", "<home>", text, flags=re.IGNORECASE)
    folder = r"((?:\b[A-Z]:[\\/]+Users|(?<![\w.])/home|(?<![\w.:])/Users)[\\/]+)"
    name = r"(?:[^\\/\r\n\"'<>|:]+(?=[\\/\"'])|[^\\/\s\"'<>|:]+)"
    return re.sub(folder + name, r"\1<you>", text, flags=re.IGNORECASE)


def _user32() -> Any:
    return ctypes.WinDLL("user32")  # type: ignore[attr-defined, unused-ignore]


def _write(text: str, argv: Sequence[str]) -> Path | None:
    given = [b for a, b in itertools.pairwise(argv) if a == "--runs"]
    given += [a.removeprefix("--runs=") for a in argv if a.startswith("--runs=")]
    runs = Path(given[-1] if given else "runs")
    for file in (runs / LOG, Path(tempfile.gettempdir()) / f"nitrolearn-{LOG.name}"):
        with contextlib.suppress(OSError):
            file.parent.mkdir(parents=True, exist_ok=True)
            with file.open("a", encoding="utf-8") as log:
                log.write(_nameless(text))
            return file.absolute()
    return None
