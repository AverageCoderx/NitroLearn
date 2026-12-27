"""The installer's steps once uv has put a Python and an empty `.venv` in NitroLearn's folder: install.ps1
(Windows) and install.sh (Linux) run this with `.venv`'s Python. Standard library only, since NitroLearn is
not installed yet when it starts.

    python tools/install_steps.py --uv <uv> [--torch auto|cpu|cu126|cu130|cu132] [--cpu | --gpu] [--rust]
                                  [--from-source] [--dev] [--recordings] [--no-launch] [--rlbot | --no-rlbot]
                                  [--desktop | --start-menu | --no-shortcuts] [--parts LIST]
                                  [--bundles FOLDER] [--progress]

First it looks at the PC (the NVIDIA card, whether the release has a ready-made core for it, what is
installed already) and, with a person at the console and no switch that sets a part, shows a menu of the
optional parts (graphics-card PyTorch, RLBot v5, the shortcuts, Rust for own Rust rewards, developer tools,
RocketSim's recordings), ticked as they are now; the switches set parts without the menu. The choices are
recorded in .tools/install_choices.json, and a run again changes only what was switched.

Then, in order: PyTorch (first, from PyTorch's own index), NitroLearn (the release's ready-made core and
programs when there are some for this version, else built from its code with Rust), the arena meshes (`nitro
fetch-meshes`), the recordings when chosen, then `nitro doctor`. The release also carries its own copies of
the Python packages and the Rust crates (tools/bundles.py): they are used when it has them, so only PyTorch
and the arena meshes come from elsewhere; with a folder of the release's files (`--bundles`, or a
`release-files` folder in NitroLearn's), nothing else is downloaded at all. Everything it downloads or
creates stays in NitroLearn's folder (python/nitro/folder_env.py); safe to run again. Afterwards (Windows)
it makes or removes the shortcuts and opens RLBot v5's own installer when chosen: RLBot is a separate
program that installs itself outside the folder.
"""

from __future__ import annotations

import argparse
import contextlib
import errno
import hashlib
import http.client
import importlib.metadata
import importlib.util
import json
import locale
import os
import re
import shutil
import subprocess
import sys
import sysconfig
import tarfile
import threading
import time
import tomllib
import traceback
import urllib.error
import urllib.request
import zipfile
from collections import deque
from collections.abc import Callable, Iterable, Iterator, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from types import ModuleType
from typing import IO, Any

ROOT = Path(__file__).resolve().parents[1]
TORCH_VERSION = "2.14.1"
TORCH_INDEX = "https://download.pytorch.org/whl/"
# Where the release's ready-made files are: the core (a wheel per platform), the programs, the bundled
# copies (tools/bundles.py), SHA256SUMS.txt.
RELEASES = "https://github.com/AverageCoderx/NitroLearn/releases/download/v{version}/"
SUMS = "SHA256SUMS.txt"
RELEASE_FOLDER = "release-files"  # a folder of the release's files in NitroLearn's folder: used offline
RELEASE_FILES_ENV = "NITRO_RELEASE_FILES"  # tells NitroLearn's own downloads (the recordings) about it
EXTRAS = "wandb,replays,dashboard"
RUSTUP = "https://static.rust-lang.org/rustup/dist/{triple}/rustup-init{exe}"
WINDOWS = sys.platform == "win32"
PROGRAMS = ("nitro_bot", "nitro-replicar", "replicar")
PROGRAMS_NOTICES = "THIRD_PARTY_NOTICES.md"  # the programs' licence notices, kept beside them
CORE_NOTICES = "THIRD_PARTY_NOTICES.md"  # the compiled core's, beside it in python/nitro
FOLDER_PTH = "nitrolearn_folder.pth"  # points Python at NitroLearn's python folder (ready-made core)
BUILD_TOOLS_URL = "https://visualstudio.microsoft.com/downloads/"
# Time limits of the steps that download, generous for a slow connection: past one, the step has stalled.
TORCH_MINUTES = 120  # up to 3 GB
PACKAGES_MINUTES = 30
BUILD_MINUTES = 120  # downloads, then compiles the Rust code
RUST_MINUTES = 60
MESHES_MINUTES = 15


def folder_env(root: Path, windows: bool = WINDOWS) -> dict[str, str]:
    """Every folder a tool would otherwise write to outside NitroLearn, pointed inside `root`, and cargo's
    network limits (a download that stalls fails after 3 tries, so the build step stops with DOWNLOAD_HINT
    instead of waiting out its time limit): python/nitro/folder_env.py, which the dashboard's windowless start
    uses too. tools/env.ps1 and nitro.cmd (Windows) and tools/env.sh (Linux) set the same; a test keeps them
    equal."""
    module = nitro_module("folder_env")
    if module is None:
        raise Stop(INCOMPLETE, "python/nitro/folder_env.py is missing")
    return dict(module.variables(root, windows))


def say(text: str) -> None:
    print(f"\n==> {text}", flush=True)


PROGRESS = [False]  # --progress: a line per step for the setup wizard's checklist


def step(key: str, state: str) -> None:
    """With --progress, `@@nitro <key> <state>` (start, done or fail) for the setup wizard; its keys:
    pc, torch, core, rust, meshes, recordings, check, shortcuts, rlbot (install.ps1 adds python); and once
    `open <start_menu, desktop or folder>`, for its last page (`opens_from`)."""
    if state == "start":
        stop_if_asked()
    if PROGRESS[0]:
        print(f"@@nitro {key} {state}", flush=True)


def note(text: str) -> None:
    print(f"    {text}", flush=True)


class Stop(Exception):
    """Setup cannot go on; the message says what to do in plain words. `detail` (a file's name, a program's
    own words) is only printed above it, so it is in the log."""

    def __init__(self, text: str, detail: str = "") -> None:
        super().__init__(text)
        self.detail = detail


# The setup wizard's Cancel button makes this file: the running step ends and setup stops. install.ps1 looks
# for it too.
STOP_FILE = Path(".tmp") / "stop-setup"
LOOK_SECONDS = 0.5  # how often a running step looks for it
STOPPED = (
    "You stopped setup. What was downloaded is kept: to carry on, run the installer again into the same "
    "folder. Any bots you have are safe."
)


def stop_if_asked() -> None:
    """Ends setup when the wizard's Cancel was pressed (only the wizard has one)."""
    if PROGRESS[0] and (ROOT / STOP_FILE).exists():
        raise Stop(STOPPED)


def pause_for(seconds: float) -> None:
    """Waits, but not for someone who wants to stop."""
    if not PROGRESS[0]:
        return time.sleep(seconds)
    end = time.monotonic() + seconds
    while (left := end - time.monotonic()) > 0:
        stop_if_asked()
        time.sleep(min(left, LOOK_SECONDS))


def end_program(process: subprocess.Popen[bytes]) -> None:
    """Ends a program and what it started."""
    if WINDOWS:
        with contextlib.suppress(OSError, subprocess.SubprocessError):
            words = ["taskkill", "/T", "/F", "/PID", str(process.pid)]
            subprocess.run(words, stdin=subprocess.DEVNULL, capture_output=True, timeout=30, check=False)
    process.kill()
    process.wait()


def detail(text: str) -> None:
    """What went wrong in technical words, for the log only (piped, the output is the log)."""
    line = f"    Details: {text}"
    if isinstance(sys.stdout, Logged):
        sys.stdout.keep(line + "\n")
    else:
        print(line, flush=True)


# Said when a file NitroLearn itself brings is not there.
INCOMPLETE = (
    "Some of NitroLearn's own files are missing. Download the newest NitroLearn-Setup and install it into "
    "the same folder: your bots stay."
)
# Said when a download does not match the hash it should have.
DAMAGED = "A download arrived damaged, so it was not used. Run the installer again in a few minutes."


# Said whenever a download fails or stalls.
DOWNLOAD_HINT = (
    "Check the internet connection. An antivirus or a work or school network can also block downloads like "
    "these: allow NitroLearn's folder in your antivirus, then run the installer again. What was already "
    "downloaded is kept."
)
LOW_DISK_GB = 1.0  # less free than this after a failed step: the disk filled up, not the network


def free_gb(folder: Path) -> float | None:
    """The free space on `folder`'s disk in GB, or None when it cannot be read."""
    try:
        return shutil.disk_usage(folder).free / 1024**3
    except OSError:
        return None


def disk_full(folder: Path) -> str:
    """Said when a step stops because the disk with `folder` is full."""
    return (
        f"The disk with NitroLearn's folder ({folder.anchor or folder}) is full. Free up space (NitroLearn "
        "needs about 10 GB with PyTorch for the graphics card, about 2 GB without), or install NitroLearn on "
        "a drive with more room, then run the installer again. What was already downloaded is kept."
    )


def failure_hint(folder: Path | None = None) -> str:
    """Why a download step usually fails: a full disk when there is almost no space left, else
    DOWNLOAD_HINT."""
    free = free_gb(folder or ROOT)
    return disk_full(folder or ROOT) if free is not None and free < LOW_DISK_GB else DOWNLOAD_HINT


def out_of_space(err: OSError) -> bool:
    """Whether `err` says the disk is full (ENOSPC; Windows' ERROR_DISK_FULL or ERROR_HANDLE_DISK_FULL)."""
    return err.errno == errno.ENOSPC or getattr(err, "winerror", None) in (39, 112)


# Said after rustup's own note that Cargo's bin folder is not on the PATH (--no-modify-path is on purpose).
RUSTUP_PATH_NOTE = (
    "Rust is installed in this folder. Ignore rustup's note about adding Cargo's bin directory to the PATH: "
    "NitroLearn finds Rust in its own folder by itself."
)
TIMED_OUT = 124  # run()'s code for a program stopped at its time limit
KEPT_LINES = 80  # the last lines of a program's output kept to say why it failed
HEARTBEAT_SECONDS = 60  # a long download with no output says it is still going this often
WIZARD_HEARTBEAT_SECONDS = 15  # the same in the setup wizard, where one line on the page changes
UV_HTTP_TIMEOUT = "300"  # seconds uv waits for data before a download counts as stalled (uv's own: 30)
NETWORK_TRIES = 4  # a uv step that fails on the network is tried this often in all
NETWORK_WAITS = (15, 45, 90)  # seconds before each new try
ANSI = re.compile(r"\x1b\[[0-9;?]*[ -/]*[@-~]")
# uv draws its error trees with letters the classic Windows console shows as "?": plain ones instead.
PLAIN = (
    ("\u251c\u2500\u25b6", "->"),
    ("\u2570\u2500\u25b6", "->"),
    ("\u00d7", "x"),
    ("\u2502", "|"),
    ("\u2500", "-"),
    ("\u25b6", ">"),
    ("\u2570", "`"),
    ("\u251c", "|"),
    ("\u26a0", "!"),
)
# Said when a file in the folder could not be written (in use, or held by an antivirus scan).
LOCKED_HINT = (
    "Close NitroLearn (stop any bot that is training first: training goes on in the background) and "
    "anything else using its folder, then run the installer again. An antivirus can also hold new files "
    "while it checks them: allow NitroLearn's folder in your antivirus. Your bots are safe."
)
# Said when the reason is none of the usual ones.
HELP_HINT = (
    "Run the installer again; what was already downloaded is kept. If it stops the same way, ask in "
    "NitroLearn's Discord (https://discord.gg/MNGn6vKPMC) and send install-log.txt from NitroLearn's folder."
)


def plain(line: str) -> str:
    """A line of a program's output as every console shows it: no colour codes, uv's tree letters plain."""
    line = ANSI.sub("", line).replace("\r", "")
    for fancy, simple in PLAIN:
        line = line.replace(fancy, simple)
    return line.rstrip()


def _decode(raw: bytes) -> str:
    try:
        return raw.decode("utf-8")
    except UnicodeDecodeError:
        return raw.decode(locale.getpreferredencoding(False), errors="replace")


@dataclass(frozen=True)
class Ran:
    """How a program ended: its exit code and the last lines it wrote (plain)."""

    code: int
    lines: tuple[str, ...] = ()
    timed_out: bool = False


def run_output(
    command: Sequence[str | Path],
    minutes: float | None = None,
    env: Mapping[str, str] | None = None,
    heartbeat: str = "",
    writes_gb: float | None = None,
) -> Ran:
    """Runs a program with nothing to read on its input. Its output is shown as it comes (plain, so it reads
    well in any console and in the setup wizard's log) and the last lines are kept to say why it failed. With
    `minutes`, it is stopped once it has run that long; with `heartbeat` (what it does), a while without
    output says it is still going and how much it has written to the disk, of `writes_gb` when given."""
    try:
        process = subprocess.Popen(
            [str(part) for part in command],
            stdin=subprocess.DEVNULL,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            # A Python program (pip, our own steps) writes UTF-8 into the pipe, not the Windows code page,
            # which cannot write uv's and pip's tree letters and stopped the program.
            env={"PYTHONIOENCODING": "utf-8"} | dict(os.environ if env is None else env),
        )
    except OSError as err:
        return Ran(127, (f"{Path(str(command[0])).name} could not be started: {err}",))
    kept: deque[str] = deque(maxlen=KEPT_LINES)
    heard = [time.monotonic()]

    def read() -> None:
        assert process.stdout is not None
        for raw in iter(process.stdout.readline, b""):
            line = plain(_decode(raw))
            kept.append(line)
            heard[0] = time.monotonic()
            print(line, flush=True)

    reader = threading.Thread(target=read, daemon=True)
    reader.start()
    start = time.monotonic()
    deadline = None if minutes is None else start + minutes * 60
    free_before = free_gb(ROOT) if heartbeat else None
    timed_out, said = False, 0.0
    every = WIZARD_HEARTBEAT_SECONDS if PROGRESS[0] else HEARTBEAT_SECONDS
    while True:
        wait: float | None = every if heartbeat else None
        if deadline is not None:
            left = max(0.0, deadline - time.monotonic())
            wait = left if wait is None else min(wait, left)
        if PROGRESS[0]:
            wait = LOOK_SECONDS if wait is None else min(wait, LOOK_SECONDS)
            try:
                stop_if_asked()
            except Stop:
                end_program(process)
                raise
        try:
            code = process.wait(timeout=wait)
            break
        except subprocess.TimeoutExpired:
            if deadline is not None and time.monotonic() >= deadline:
                process.kill()
                process.wait()
                code, timed_out = TIMED_OUT, True
                break
            if heartbeat and time.monotonic() - max(heard[0], said) >= every:
                said = time.monotonic()
                seconds = said - start
                note(still_going(heartbeat, seconds, free_before, free_gb(ROOT), writes_gb))
    reader.join(timeout=10)
    return Ran(code, tuple(kept), timed_out)


def still_going(
    what: str,
    seconds: float,
    free_before: float | None,
    free_now: float | None,
    writes_gb: float | None = None,
) -> str:
    minutes = int(seconds // 60)
    so_far = "less than a minute" if minutes < 1 else "1 minute" if minutes == 1 else f"{minutes} minutes"
    text = f"{what}: still going, {so_far} so far"
    if free_before is not None and free_now is not None and free_before - free_now >= 0.05:
        written = free_before - free_now  # other programs write too: never more than the whole
        if writes_gb is None:
            text += f", about {written:.1f} GB written to the disk"
        else:
            text += f", about {min(written, writes_gb):.1f} of about {writes_gb:g} GB written to the disk"
    return text + "."


def is_uv(command: Sequence[str | Path]) -> bool:
    return Path(str(command[0])).stem.lower() == "uv"


def uv_env() -> dict[str, str]:
    """This process's environment, with a longer wait before uv counts a download as stalled (antivirus
    scanning holds big files back) unless one is set already. UV_SYSTEM_CERTS comes from folder_env."""
    return {"UV_HTTP_TIMEOUT": UV_HTTP_TIMEOUT} | dict(os.environ)


@dataclass(frozen=True)
class Failure:
    """Why a program failed: its kind (missing, network, stalled, blocked, certificate, disk, locked or
    other), the reason as a helper reads it (it goes to the log), and the whole message for the user."""

    kind: str
    reason: str
    text: str


RETRIED = frozenset({"network", "stalled"})


def uv_message(lines: Sequence[str]) -> list[str]:
    """uv's last error (from its last line starting "error:" or "x ") as its parts, each one line: the error,
    then each cause. Lines that only continue the one before are joined to it; hints are left out."""
    start = None
    for number, line in enumerate(lines):
        if re.match(r"\s*(?:error:|x )", line):
            start = number
    if start is None:
        return [line.strip() for line in lines if line.strip() and not line.startswith(("==>", "    "))][-3:]
    parts: list[str] = []
    hint = False
    for line in lines[start:]:
        text = line.strip()
        if not text:
            continue
        marker = re.match(r"(?:error:|x |->|\|->|Caused by:|hint:)\s*", text)
        if marker:
            hint = text.startswith("hint:")
            if not hint:
                parts.append(text[marker.end() :].strip())
        elif parts and not hint:
            parts[-1] += " " + text
    return [part for part in parts if part]


def _host(text: str) -> str:
    found = re.search(r"(?:https?|file)://([^/`)\s]+)", text)
    return found[1] if found else "the download site"


def _package(text: str) -> str:
    found = re.search(r"Failed to download `([^`]+)`", text) or re.search(r"Downloading (\S+) \(", text)
    return found[1] if found else "a package"


def explain(ran: Ran, what: str, folder: Path | None = None) -> Failure:
    """Why `what` failed, from the end of its output, in plain words with the advice that fits."""
    folder = folder or ROOT
    parts = uv_message(ran.lines)
    text = " | ".join(parts)
    everything = "\n".join(ran.lines)
    cause = parts[-1] if parts else ""
    if ran.timed_out:
        return Failure("stalled", "it did not finish in time", "")
    if re.search(r"os error (?:28|112)\b|No space left on device|not enough space on the disk", text):
        return Failure("disk", "the disk is full", disk_full(folder))
    if re.search(r"os error (?:5|13)\b|Access is denied|Permission denied|used by another process", text):
        return Failure("locked", f"a file in NitroLearn's folder could not be changed ({cause})", LOCKED_HINT)
    found = re.search(r"there is no version of (\S+?)(?:\s+and\b|,|$)", text)
    if found:
        return Failure("missing", f"there is no {found[1]} to download", HELP_HINT)
    found = re.search(r"(\S+) has no wheels with a matching ([\w ]+?) tag", text)
    if found:
        return Failure("missing", f"{found[1]} has no files for this kind of PC ({found[2]})", HELP_HINT)
    found = re.search(r"(\S+) was not found in the (?:package registry|provided package locations)", text)
    if found:
        return Failure("missing", f"{found[1]} was not found where it was looked for", HELP_HINT)
    if re.search(r"certificate|UnknownIssuer|CertificateExpired|tls handshake|SSL", text, re.IGNORECASE):
        reason = f"the secure connection to {_host(everything)} was not trusted ({cause})"
        return Failure("certificate", reason, DOWNLOAD_HINT)
    found = re.search(r"client error \((40[37][^)]*)\)", text)
    if found:
        return Failure("blocked", f"{_host(text)} refused the download ({found[1]})", DOWNLOAD_HINT)
    if re.search(r"network timeout|timed out|os error (?:10060|110)\b", text, re.IGNORECASE):
        return Failure("network", f"the download of {_package(everything)} stalled (no data for a while)", "")
    if re.search(
        r"connection reset|forcibly closed|connection closed|os error (?:10053|10054|104)\b"
        r"|end of file before|unexpected end of file|error decoding response body|body error|incomplete"
        r"|broken pipe",
        text,
        re.IGNORECASE,
    ):
        return Failure("network", f"the connection was cut off while downloading {_package(everything)}", "")
    found = re.search(r"server error \((5\d\d[^)]*)\)", text)
    if found:
        return Failure("network", f"{_host(text)} answered with a server error ({found[1]})", "")
    if re.search(
        r"dns error|failed to lookup address|No such host|os error (?:11001|10061|111)\b|tunnel error"
        r"|tcp connect error|Connection refused|client error \(Connect\)|error sending request",
        text,
        re.IGNORECASE,
    ):
        return Failure("network", f"{_host(text)} could not be reached", "")
    if re.search(r"invalid package format|Failed to read from zip|Invalid zip file|Failed to extract", text):
        reason = f"the download of {_package(everything)} arrived damaged (cut off or changed on the way)"
        return Failure("network", reason, "")
    if re.search(r"Request failed after|Failed to fetch|Failed to download", text):
        return Failure("network", f"the download of {_package(everything)} failed ({cause})", "")
    if parts:
        reason = "; ".join(parts[-3:])
        return Failure("other", reason if len(reason) <= 400 else reason[:397] + "...", "")
    return Failure("other", f"it ended with code {ran.code} and gave no reason", "")


# Why a step failed, in the message for the user; the exact reason is in the log.
WHY = {
    "missing": "a part it needs is not on the download site",
    "network": "the internet connection failed or was cut off",
    "stalled": "it took too long, so it was stopped",
    "blocked": "the download site refused the download",
    "certificate": "something between this PC and the download site blocked the secure connection",
    "disk": "the disk is full",
    "locked": "a file in NitroLearn's folder is in use",
    "other": "something unexpected went wrong",
}


def plain_step(what: str) -> str:
    """A step's name without version numbers ("Installing PyTorch 2.14.1+cu126": "Installing PyTorch")."""
    return re.sub(r"\s+v?\d+(?:\.\d+)+\S*", "", what)


def failure(ran: Ran, what: str, minutes: float | None) -> Failure:
    """explain()'s Failure with its whole message: what failed, why, and what to do about it."""
    found = explain(ran, what)
    if ran.timed_out:
        text = f"{plain_step(what)} did not work: {WHY['stalled']}. {failure_hint()}"
        return Failure(found.kind, f"stopped after {minutes} minutes without finishing", text)
    advice = found.text
    if not advice:
        if found.kind in RETRIED:
            advice = DOWNLOAD_HINT
        else:
            free = free_gb(ROOT)
            advice = disk_full(ROOT) if free is not None and free < LOW_DISK_GB else HELP_HINT
    return Failure(found.kind, found.reason, f"{plain_step(what)} did not work: {WHY[found.kind]}. {advice}")


def attempt(
    command: Sequence[str | Path],
    what: str = "",
    minutes: float | None = None,
    heartbeat: str = "",
    writes_gb: float | None = None,
) -> Failure | None:
    """Runs a program (run_output); None when it worked, else why not. A uv step that fails on the network is
    tried again a few times, after a pause, within its time limit: uv keeps every package it downloaded in
    full in its cache, so a new try does not download those again."""
    what = what or "This step"
    uv = is_uv(command)
    deadline = None if minutes is None else time.monotonic() + minutes * 60
    tries = NETWORK_TRIES if uv else 1
    for number in range(1, tries + 1):
        left = None if deadline is None else max(0.1, (deadline - time.monotonic()) / 60)
        ran = run_output(command, left, uv_env() if uv else None, heartbeat, writes_gb)
        if ran.code == 0:
            return None
        found = failure(ran, what, minutes)
        pause = NETWORK_WAITS[min(number, len(NETWORK_WAITS)) - 1]
        out_of_time = deadline is not None and time.monotonic() + pause >= deadline
        if found.kind != "network" or number == tries or out_of_time:
            return found
        note(
            f"{what}: {found.reason}. Trying again in {pause} seconds (try {number + 1} of {tries}); what "
            "was downloaded in full is kept."
        )
        pause_for(pause)
    raise AssertionError("unreachable")


def _what(command: Sequence[str | Path]) -> str:
    if len(command) > 2 and command[1] == "-m":  # one of our own commands: its name, not python's
        return " ".join(str(part) for part in command[2:4])
    return f"{Path(str(command[0])).name} {command[1] if len(command) > 1 else ''}".strip()


def run(
    command: Sequence[str | Path],
    check: bool = True,
    minutes: float | None = None,
    what: str = "",
    explained: bool = False,
) -> int:
    """Runs a program (attempt). A failure stops setup when `check`, with why it failed and what to do;
    otherwise it is said (unless `explained`: the program says itself what is wrong) and its code returned
    (TIMED_OUT for one stopped at its time limit)."""
    found = attempt(command, what, minutes, heartbeat=what if PROGRESS[0] else "")  # the wizard's one line
    if found is None:
        return 0
    reason = f"{what or _what(command)}: {found.reason}"
    if check:
        raise Stop(found.text, reason)
    if not explained:
        detail(reason)
        note(found.text)
    return TIMED_OUT if found.kind == "stalled" else 1


def tell(text: str) -> None:
    """Something the user should read even when the install goes on: the setup wizard shows these lines in a
    message box at the end."""
    print(f"\nSETUP NOTE: {text}", flush=True)


# ---------- the PyTorch build for this PC ----------


@dataclass(frozen=True)
class Card:
    name: str
    capability: tuple[int, int] | None


@dataclass(frozen=True)
class NvidiaFacts:
    driver_cuda: tuple[int, int] | None  # the newest CUDA the driver runs
    cards: tuple[Card, ...]
    answered: bool = True  # False: the system lists these NVIDIA cards, but no driver answered for them


def parse_nvidia(table: str, query: str) -> NvidiaFacts:
    """`nvidia-smi`'s header (the driver's CUDA version) and `--query-gpu=name,compute_cap` lines (or
    `--query-gpu=name` lines, from a driver too old to name the compute capability)."""
    found = re.search(r"CUDA (?:UMD )?Version:\s*(\d+)\.(\d+)", table)
    cards = []
    for line in query.splitlines():
        if not line.strip():
            continue
        name, _, cap = line.rpartition(",")
        if not name.strip():
            name, cap = cap, ""
        number = re.fullmatch(r"\s*(\d+)\.(\d+)\s*", cap)
        cards.append(Card(name.strip(), (int(number[1]), int(number[2])) if number else None))
    return NvidiaFacts((int(found[1]), int(found[2])) if found else None, tuple(cards))


def _smi(smi: str, *args: str) -> subprocess.CompletedProcess[str] | None:
    try:
        return subprocess.run(
            [smi, *args], capture_output=True, text=True, timeout=60, check=False, stdin=subprocess.DEVNULL
        )
    except (OSError, subprocess.SubprocessError):
        return None


def nvidia_facts() -> NvidiaFacts | None:
    """What the NVIDIA driver says (nvidia-smi, also where Windows' driver puts it off the PATH); without an
    answer, the NVIDIA cards the system lists (answered False); None when there is no NVIDIA card."""
    finder = nitro_module("nvidia_smi")
    smi = finder.find() if finder is not None else shutil.which("nvidia-smi")
    table = _smi(smi) if smi else None
    if table is not None and table.returncode == 0:
        query = _smi(smi, "--query-gpu=name,compute_cap", "--format=csv,noheader") if smi else None
        if query is None or query.returncode != 0:  # a driver too old for compute_cap
            query = _smi(smi, "--query-gpu=name", "--format=csv,noheader") if smi else None
        lines = query.stdout if query is not None and query.returncode == 0 else ""
        facts = parse_nvidia(table.stdout, lines)
        if facts.cards or facts.driver_cuda is not None:
            return facts
    names = finder.adapters() if finder is not None else []
    return NvidiaFacts(None, tuple(Card(name, None) for name in names), answered=False) if names else None


def _capability(card: Card) -> tuple[int, int] | None:
    if card.capability is not None:
        return card.capability
    if re.search(r"RTX\s*50\d\d|RTX PRO \d+ Blackwell", card.name, re.IGNORECASE):
        return (12, 0)  # an old driver that cannot say it
    return None


@dataclass(frozen=True)
class Build:
    """One of PyTorch's graphics-card builds of TORCH_VERSION: its index name, the CUDA version it is made
    for, and the cards it has code for (compute capability `lowest` up to, not including, `beyond`)."""

    name: str
    cuda: tuple[int, int]
    lowest: tuple[int, int]
    beyond: tuple[int, int] | None = None


# PyTorch's graphics-card builds of 2.14.1, as download.pytorch.org lists them for Python 3.11 on Windows and
# Linux: cu126, cu130 and cu132 (no cu128 or cu129 build of 2.14). cu126 is the build NitroLearn's speeds
# were measured with, but it has no code for compute capability 10 and newer (RTX 50). CUDA 13 dropped the
# cards older than capability 7.5 (Maxwell, Pascal, Volta).
GPU_BUILDS = (
    Build("cu126", (12, 6), (5, 0), (10, 0)),
    Build("cu130", (13, 0), (7, 5)),
    Build("cu132", (13, 2), (7, 5)),
)
TORCH_VARIANTS = ("cpu", *(build.name for build in GPU_BUILDS))
DRIVERS = "https://www.nvidia.com/drivers"
TRY_LATER = "To try again later, run the installer again into the same folder. Your bots stay."


def runs_build(driver: tuple[int, int] | None, build: Build) -> bool:
    """Whether a driver that runs CUDA `driver` runs `build`: any driver of the same CUDA major version or
    newer does (CUDA's minor version compatibility); an unknown version is given the benefit of the doubt."""
    return driver is None or driver[0] >= build.cuda[0]


@dataclass(frozen=True)
class TorchPlan:
    """The graphics-card builds to try for this PC, best first (none: PyTorch for the processor), what to tell
    the user about them, why there is no graphics-card build ("" when there is one), and what to do to get one
    when the install ends on the processor build."""

    builds: tuple[str, ...]
    notes: tuple[str, ...] = ()
    no_card: str = ""
    later: str = ""
    detail: str = ""  # for the log


def torch_reinstall(variant: str) -> str:
    """How to install one PyTorch build, typed in NitroLearn's folder (for the log)."""
    if WINDOWS:
        return f'& ".\\Install NitroLearn.cmd" -Torch {variant}'
    return f"bash install.sh --torch {variant}"


def plan_torch(facts: NvidiaFacts | None) -> TorchPlan:
    """The PyTorch builds for this PC. Most cards: cu126 (the measured build), then cu130 and cu132 for a card
    and driver they run on. Capability 10 and newer (RTX 50): cu130, then cu132, never cu126 (it has no code
    for them). A build the driver is too old for is left out, and the driver named; no NVIDIA driver, or a
    card too old for PyTorch: the processor build."""
    if facts is None:
        return TorchPlan(
            (),
            (
                "No NVIDIA graphics card was found, so bots train on the processor, many times slower. If "
                "this PC has an NVIDIA card, install its driver from "
                f"{DRIVERS}, restart, and run the installer again.",
            ),
            "no NVIDIA card was found",
        )
    names = [card.name for card in facts.cards if card.name]
    if not facts.answered:
        card = names[0] if names else "an NVIDIA graphics card"
        return TorchPlan(
            (),
            (
                f"This PC has an NVIDIA graphics card ({card}), but its driver is missing or does not "
                "answer, so bots train on the processor for now, many times slower. "
                f"Install or update the NVIDIA driver ({DRIVERS}, or the NVIDIA app), restart the PC, then "
                "run the installer again: bots then train on the graphics card.",
            ),
            "the NVIDIA card's driver is missing or does not answer",
        )
    caps = [cap for cap in map(_capability, facts.cards) if cap is not None]
    if caps and max(caps) < (5, 0):
        return TorchPlan(
            (),
            ("This PC's NVIDIA card is too old to train on, so bots train on the processor (slower).",),
            "this NVIDIA card is too old",
        )
    newest = max(caps) if caps else None
    fits = [
        build
        for build in GPU_BUILDS
        if newest is None or (build.lowest <= newest and (build.beyond is None or newest < build.beyond))
    ]
    driver = facts.driver_cuda
    runs = [build for build in fits if runs_build(driver, build)]
    have = ".".join(map(str, driver)) if driver else ""
    update = f"update the NVIDIA driver ({DRIVERS}, or the NVIDIA app) and restart the PC"
    if not runs:
        need = min(fits, key=lambda b: b.cuda) if fits else GPU_BUILDS[0]
        return TorchPlan(
            (),
            (
                "The driver of this PC's NVIDIA graphics card is too old, so bots train on the processor for "
                f"now, many times slower. To train on the graphics card, {update}, then run the installer "
                "again.",
            ),
            "the NVIDIA driver is too old",
            detail=f"the NVIDIA driver runs CUDA {have}; PyTorch's {need.name} build needs CUDA "
            f"{need.cuda[0]}.{need.cuda[1]} or newer",
        )
    notes = []
    best = runs[0]
    if driver is not None and driver < best.cuda:
        notes.append(
            "The driver of this PC's NVIDIA graphics card is a little old. Training works, but for best "
            f"results {update}. Nothing needs installing again."
        )
    if caps and min(caps) < best.lowest:
        notes.append(
            "This PC also has an older graphics card that cannot train bots: they train on the newer card."
        )
    by_hand = f"by hand: {torch_reinstall(best.name)}"
    return TorchPlan(tuple(build.name for build in runs), tuple(notes), "", TRY_LATER, by_hand)


def choose_torch(facts: NvidiaFacts | None) -> tuple[str, list[str]]:
    """The first PyTorch build to try for this PC (plan_torch), with the notes for the user."""
    plan = plan_torch(facts)
    return (plan.builds[0] if plan.builds else "cpu"), list(plan.notes)


def installed_version(name: str) -> str | None:
    try:
        return importlib.metadata.version(name)
    except importlib.metadata.PackageNotFoundError:
        return None


def torch_command(uv: Path, variant: str, reinstall: bool = False) -> list[str | Path]:
    again: list[str | Path] = ["--reinstall-package", "torch"] if reinstall else []
    return [
        uv,
        "pip",
        "install",
        "--python",
        sys.executable,
        *again,
        f"torch=={TORCH_VERSION}+{variant}",
        "--index-url",
        TORCH_INDEX + variant,
    ]


def site_builds(read: Callable[[str], bytes] | None = None) -> list[str] | None:
    """The PyTorch builds of TORCH_VERSION download.pytorch.org has for this Python on this kind of PC (of
    TORCH_VARIANTS), or None when its lists cannot be read."""
    read = read or (lambda url: fetch(url, attempts=1))
    python = f"cp{sys.version_info[0]}{sys.version_info[1]}"
    system = "win_amd64" if WINDOWS else "x86_64"
    found = []
    for variant in TORCH_VARIANTS:
        try:
            page = read(f"{TORCH_INDEX}{variant}/torch/").decode("utf-8", errors="replace")
        except (urllib.error.URLError, OSError):
            return None
        wheel = rf"torch-{re.escape(TORCH_VERSION)}(?:\+|%2B){variant}-{python}-{python}-[\w.]*{system}\.whl"
        if re.search(wheel, page):
            found.append(variant)
    return found


def install_torch(uv: Path, builds: Sequence[str], forced: str | None = None) -> str:
    """PyTorch: the first of the graphics-card `builds` PyTorch's site has (a build it does not have is said
    and the next one tried), else for the processor (no `builds`, or none of them on the site). A download
    that fails on the network is tried again (attempt); any other failure stops setup with its reason.
    Returns the build installed."""
    tried: list[str] = []
    for variant in dict.fromkeys([*builds, "cpu"]):
        wanted = f"{TORCH_VERSION}+{variant}"
        if installed_version("torch") == wanted:
            note(f"PyTorch {wanted} is already installed.")
            return variant
        size = "about 200 MB" if variant == "cpu" else "about 3 GB"
        say(f"Installing PyTorch ({size} to download the first time)")
        detail(f"PyTorch {wanted}")
        found = attempt(
            torch_command(uv, variant),
            f"Installing PyTorch {wanted}",
            TORCH_MINUTES,
            heartbeat="PyTorch",
            writes_gb=1.5 if variant == "cpu" else 9,  # its download included
        )
        if found is None:
            return variant
        if found.kind != "missing":
            raise Stop(found.text, f"Installing PyTorch {wanted}: {found.reason}")
        tried.append(variant)
        if variant == forced:
            known = site_builds()
            listed = f"; the builds it has for this PC: {', '.join(known)}" if known else ""
            detail(f"PyTorch {TORCH_VERSION} has no {variant} build on PyTorch's site{listed}")
            tell(
                "The PyTorch version chosen earlier for this PC does not exist any more, so setup picks the "
                "right one by itself. There is nothing to do."
            )
        else:
            note(f"PyTorch's site has no {wanted} build; trying the next one.")
    none = ", ".join(tried)
    raise Stop(
        f"Installing PyTorch did not work: {WHY['missing']}. {HELP_HINT}",
        f"PyTorch's site has none of these builds: {none}",
    )


def keep_torch(uv: Path, variant: str) -> None:
    """Installing NitroLearn must not have swapped PyTorch for another build; if it did, put it back."""
    if installed_version("torch") != f"{TORCH_VERSION}+{variant}":
        note("PyTorch was changed by another package: installing the right build again.")
        again = torch_command(uv, variant, reinstall=True)
        run(again, minutes=TORCH_MINUTES, what="Installing PyTorch")


# ---------- NitroLearn itself ----------


def project_version(root: Path) -> str:
    """The version in Cargo.toml (the release's tag is v<version>)."""
    text = (root / "Cargo.toml").read_text(encoding="utf-8")
    found = re.search(
        r'^\[workspace\.package\][^\[]*?^version\s*=\s*"([^"]+)"', text, re.MULTILINE | re.DOTALL
    )
    if found is None:
        raise Stop(INCOMPLETE, "Cargo.toml names no version")
    return found[1]


def platform_tag() -> str | None:
    """Which of the release's ready-made files fit this PC: 'windows-x64', 'linux-x64', or None."""
    if sys.platform == "win32":
        machine = os.environ.get("PROCESSOR_ARCHITECTURE", "")
        return "windows-x64" if machine.upper() in ("AMD64", "X86_64") else None
    if sys.platform.startswith("linux") and os.uname().machine == "x86_64":
        return "linux-x64"
    return None


def release_files(sums: str, version: str, platform: str) -> tuple[str, str] | None:
    """The core's wheel and the programs' archive for `platform` in SHA256SUMS.txt's lines."""
    names = [line.split()[-1].lstrip("*") for line in sums.splitlines() if len(line.split()) == 2]
    wheel_end = "win_amd64.whl" if platform == "windows-x64" else "x86_64.whl"
    wheels = [
        name
        for name in names
        if name.startswith(f"nitrolearn-{version}-")
        and name.endswith(wheel_end)
        and (platform == "windows-x64" or "linux" in name)
    ]
    archive = f"nitrolearn-programs-{version}-{platform}.{'zip' if platform == 'windows-x64' else 'tar.gz'}"
    if not wheels or archive not in names:
        return None
    return wheels[0], archive


def sums_table(text: str) -> dict[str, str]:
    table = {}
    for line in text.splitlines():
        parts = line.split()
        if len(parts) == 2:
            table[parts[1].lstrip("*")] = parts[0].lower()
    return table


def fetch(url: str, attempts: int = 4) -> bytes:
    """A download, retried a few times; urllib.error.HTTPError for a missing file (404)."""
    for attempt in range(attempts):
        try:
            with urllib.request.urlopen(url, timeout=300) as answer:
                if not PROGRESS[0]:
                    whole: bytes = answer.read()
                    return whole
                data = bytearray()
                while chunk := answer.read(1 << 18):
                    data += chunk
                    stop_if_asked()
                if answer.length:  # read in pieces, a connection that closes early is no error by itself
                    raise http.client.IncompleteRead(bytes(data), answer.length)
                return bytes(data)
        except urllib.error.HTTPError as err:
            if err.code == 404 or attempt == attempts - 1:
                raise
        except (urllib.error.URLError, OSError):
            if attempt == attempts - 1:
                raise
        except http.client.HTTPException as err:  # cut off part way (IncompleteRead): an OSError to callers
            if attempt == attempts - 1:
                raise ConnectionError(
                    f"the connection closed before the download finished ({err!r})"
                ) from None
        pause_for(2 * (attempt + 1))
    raise AssertionError("unreachable")


def fetch_checked(url: str, sha256: str, target: Path) -> Path:
    try:
        data = fetch(url)
    except (urllib.error.URLError, OSError) as err:
        raise Stop(
            f"A part of NitroLearn could not be downloaded. {DOWNLOAD_HINT}", f"{url}: {err}"
        ) from None
    if hashlib.sha256(data).hexdigest() != sha256:
        raise Stop(DAMAGED, f"{url} did not match its SHA-256 hash: nothing from it was used")
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_bytes(data)
    return target


def site_packages() -> Path:
    return Path(sysconfig.get_paths()["purelib"])


def use_source_folder(site: Path, root: Path) -> Path:
    """After installing the release's wheel: its compiled core moves next to the Python code in `root`'s
    python/nitro, the installed copy of that code goes, and a .pth file points Python at `root`'s python
    folder (as an editable install does), so NitroLearn finds its folder (settings, runs, crates) as when
    built from its code. Returns the core's new place."""
    installed = site / "nitro"
    cores = sorted(installed.glob("_core.*"))
    if not cores:
        raise Stop(DAMAGED, f"the ready-made core is not in {installed}")
    target = root / "python" / "nitro"
    for old in target.glob("_core.*"):
        if old.suffix in (".pyd", ".so"):
            try:
                old.unlink()
            except OSError:
                raise Stop(
                    "NitroLearn is still running, or a bot is training: stop the bot, close NitroLearn, then "
                    "run the installer again."
                ) from None
    placed = target / cores[0].name
    shutil.copy2(cores[0], placed)
    # The core's notices travel with it; none in the wheel leaves none that could describe another core.
    notices = installed / CORE_NOTICES
    if notices.is_file():
        shutil.copy2(notices, target / CORE_NOTICES)
    else:
        (target / CORE_NOTICES).unlink(missing_ok=True)
    shutil.rmtree(installed)
    (site / FOLDER_PTH).write_text(pth_line(site, root / "python"), encoding="ascii")
    return placed


def pth_line(site: Path, folder: Path) -> str:
    """A .pth line that puts `folder` on Python's path, in plain ASCII whatever the folder is called.
    Python 3.11 reads .pth files in the system's code page, not UTF-8, so a path line with a letter like é
    or Ł (a user name in the default folder) would point nowhere or stop Python from starting. This line is
    run instead: the path is relative to `sitedir` (the .pth file's folder, as Python names it while it
    reads the file) and any other letter is written as an escape."""
    try:
        relative = os.path.relpath(folder, site)
    except ValueError:  # another drive
        relative = str(folder)
    return (
        f"import os, sys; p = os.path.normpath(os.path.join(sitedir, {relative!a})); "
        "p in sys.path or sys.path.append(p)\n"
    )


def ascii_pth_files(site: Path) -> list[str]:
    """Rewrites the path lines of every .pth file in `site` that is not plain ASCII (an editable install
    writes its folder as UTF-8) as pth_line does; returns the names rewritten."""
    rewritten = []
    for pth in sorted(site.glob("*.pth")):
        try:
            data = pth.read_bytes()
            text = data.decode("utf-8-sig")
        except (OSError, UnicodeDecodeError):
            continue
        if data.isascii():
            continue
        lines = []
        for line in text.splitlines():
            plain = not line.strip() or line.startswith(("#", "import ", "import\t"))
            lines.append(line if plain else pth_line(site, site / line.rstrip()).rstrip("\n"))
        pth.write_text("\n".join(lines) + "\n", encoding="utf-8")
        rewritten.append(pth.name)
    return rewritten


def unpack_programs(archive: Path, folder: Path) -> list[str]:
    """The release's programs (with prebuilt.json and their notices) from `archive` into `folder`, emptied
    first; only those names are taken from it."""
    wanted = {f"{name}.exe" if WINDOWS else name for name in PROGRAMS} | {"prebuilt.json", PROGRAMS_NOTICES}
    if folder.exists():
        shutil.rmtree(folder)
    folder.mkdir(parents=True)
    taken = []
    if archive.name.endswith(".zip"):
        with zipfile.ZipFile(archive) as zipped:
            for info in zipped.infolist():
                name = info.filename.rsplit("/", 1)[-1]
                if name in wanted and not info.is_dir():
                    (folder / name).write_bytes(zipped.read(info))
                    taken.append(name)
    else:
        with tarfile.open(archive, "r:gz") as tar:
            for member in tar.getmembers():
                name = member.name.rsplit("/", 1)[-1]
                source = tar.extractfile(member) if member.isfile() else None
                if name in wanted and source is not None:
                    (folder / name).write_bytes(source.read())
                    (folder / name).chmod(0o755)
                    taken.append(name)
    return sorted(taken)


def core_matches_code(python: str = sys.executable) -> bool:
    """Whether the compiled core was built from the Rust code in this folder (nitro.build_info)."""
    return run([python, "-m", "nitro.build_info"], check=False) == 0


def bundles() -> ModuleType:
    """tools/bundles.py: the names of the release's own copies of what an install downloads."""
    module = _load(ROOT / "tools" / "bundles.py", "nitro_bundles_for_installer")
    if module is None:
        raise Stop(INCOMPLETE, "tools/bundles.py is missing")
    return module


def sha256_of(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as file:
        while chunk := file.read(1 << 20):
            digest.update(chunk)
    return digest.hexdigest()


@dataclass(frozen=True)
class Release:
    """This version's release files: SHA256SUMS.txt's table, and where the files are (a folder of them, else
    the release on GitHub)."""

    version: str
    url: str
    folder: Path | None
    hashes: Mapping[str, str]

    def get(self, name: str, target: Path) -> Path:
        """The file, checked against its hash: the folder's copy as it is, else downloaded to `target`."""
        wanted = self.hashes[name]
        local = self.folder / name if self.folder is not None else None
        if local is not None and local.is_file():
            if sha256_of(local) != wanted:
                raise Stop(
                    f"{local.name} beside the installer is damaged, so it was not used. Download it again, "
                    "or delete it: setup then downloads it by itself. Then run the installer again.",
                    f"{local} does not match the release's SHA-256 hash for it",
                )
            return local
        return fetch_checked(self.url + name, wanted, target)


def release_folder(root: Path, given: Path | None) -> Path | None:
    """The folder of the release's files to install from: --bundles, else `release-files` in the folder."""
    if given is not None:
        return given.resolve()
    found = root / RELEASE_FOLDER
    return found if found.is_dir() else None


def of_version(hashes: Mapping[str, str], version: str) -> bool:
    """Whether SHA256SUMS.txt's table lists NitroLearn's own files of `version` (nitrolearn-<version>-...,
    nitrolearn-programs-<version>-..., ...), not another version's."""
    mark = re.compile(rf"^nitrolearn-(?:[a-z]+-)?{re.escape(version)}[-.]")
    return any(mark.match(name) for name in hashes)


def read_release(root: Path, base: str, folder: Path | None) -> Release | None:
    """This version's release files: their list from `folder` when it has one, else downloaded (only the
    list); None, and why, when there is none."""
    version = project_version(root)
    url = base.format(version=version)
    if folder is not None and (folder / SUMS).is_file():
        hashes = sums_table((folder / SUMS).read_text(encoding="utf-8"))
        if of_version(hashes, version):
            note(f"Using the release's files in {folder}")
            return Release(version, url, folder, hashes)
        note(f"The release files in {folder} are not version {version}'s: they are not used.")
    try:
        sums = fetch(url + SUMS).decode("utf-8")
    except (urllib.error.URLError, OSError) as err:
        note(
            f"No release files for version {version} could be fetched ({err}); a release that is not "
            "published yet has none. NitroLearn is built from its code instead, with its packages from PyPI "
            "and crates.io: about 30 minutes the first time."
        )
        return None
    return Release(version, url, None, sums_table(sums))


@dataclass(frozen=True)
class ReadyMade:
    """The release's ready-made core (wheel) and programs (archive) for this version and PC."""

    release: Release
    wheel: str
    archive: str


def find_ready_made(release: Release | None) -> ReadyMade | None:
    """The release's core and programs for this PC; None, and why, when there are none."""
    if release is None:
        return None
    platform = platform_tag()
    if platform is None:
        note("No ready-made files for this kind of PC: NitroLearn is built from its code.")
        return None
    names = release_files(
        "\n".join(f"{h}  {n}" for n, h in release.hashes.items()), release.version, platform
    )
    if names is None:
        note(
            f"The release of version {release.version} has no ready-made files for {platform}: building from "
            "the code."
        )
        return None
    return ReadyMade(release, names[0], names[1])


def from_wheels(wheels: Path | None) -> list[str]:
    """uv's options to take packages only from the release's copy of them (none without it)."""
    return [] if wheels is None else ["--no-index", "--find-links", str(wheels)]


def unpack_wheels(root: Path, release: Release | None) -> Path | None:
    """The release's copy of the Python packages for this PC (every one an install takes from PyPI, except
    PyTorch) in .tmp/wheels, or None when it has none (they then come from PyPI)."""
    platform = platform_tag()
    if release is None or platform is None:
        return None
    names = bundles()
    name = str(names.wheels_asset(release.version, platform))
    if name not in release.hashes:
        note("The release has no copy of the Python packages for this PC: they come from PyPI.")
        return None
    say("NitroLearn's Python packages, from the release's own copy")
    archive = release.get(name, root / ".tmp" / "release" / name)
    folder = root / ".tmp" / "wheels"
    shutil.rmtree(folder, ignore_errors=True)
    folder.mkdir(parents=True)
    with zipfile.ZipFile(archive) as zipped:
        for info in zipped.infolist():
            base = info.filename
            plain = "/" not in base and "\\" not in base and not base.startswith(".")
            if plain and (base.endswith(".whl") or base in (names.REQUIREMENTS, names.WHEELS_LIST)):
                (folder / base).write_bytes(zipped.read(info))
    if not (folder / names.REQUIREMENTS).is_file():
        raise Stop(DAMAGED, f"{name} holds no {names.REQUIREMENTS}: not one of NitroLearn's release files")
    return folder


def install_wheels(uv: Path, wheels: Path) -> None:
    """Every package the release's copy holds, each checked against the hash its requirements.txt pins."""
    requirements = wheels / str(bundles().REQUIREMENTS)
    command: list[str | Path] = [uv, "pip", "install", "--python", sys.executable, *from_wheels(wheels)]
    run(
        [*command, "--require-hashes", "-r", requirements],
        minutes=PACKAGES_MINUTES,
        what="Installing NitroLearn's packages",
    )


PACKAGES_RECORD = Path(".tools") / "release-packages.json"  # the release's copy last installed: hash, pins


def pinned_versions(requirements: str) -> dict[str, str]:
    """name -> version for each `name==version` line of the release copy's requirements.txt."""
    return dict(re.findall(r"^([A-Za-z0-9][A-Za-z0-9._-]*)==([^\s;]+)", requirements, re.MULTILINE))


def record_wheels(root: Path, release: Release, wheels: Path) -> None:
    """After the release's copy was installed: its hash and the versions it pins, so a later install (the
    next version's update, when its copy is the very same file) need not download it again."""
    platform = platform_tag()
    name = str(bundles().wheels_asset(release.version, platform)) if platform else ""
    try:
        pins = pinned_versions((wheels / str(bundles().REQUIREMENTS)).read_text(encoding="utf-8"))
        record = {"sha256": release.hashes[name], "pins": pins}
        (root / PACKAGES_RECORD).parent.mkdir(parents=True, exist_ok=True)
        (root / PACKAGES_RECORD).write_text(json.dumps(record, indent=1) + "\n", encoding="utf-8")
    except (OSError, KeyError):
        (root / PACKAGES_RECORD).unlink(missing_ok=True)


def recorded_pins(root: Path) -> list[str]:
    """The packages the release's copy last installed pins (PACKAGES_RECORD), by name; none without it."""
    try:
        record = json.loads((root / PACKAGES_RECORD).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return []
    pins = record.get("pins") if isinstance(record, dict) else None
    return [str(name) for name in pins] if isinstance(pins, dict) else []


def wheels_in_place(root: Path, release: Release | None) -> bool:
    """Whether the release's copy of the packages is installed already: the release lists the same file
    (same SHA-256) as the copy last installed, and every package it pins is in .venv at its pinned version.
    Only for a copy that would be downloaded: a folder of the release's files is installed from as always."""
    platform = platform_tag()
    if release is None or platform is None:
        return False
    name = str(bundles().wheels_asset(release.version, platform))
    if name not in release.hashes or (release.folder is not None and (release.folder / name).is_file()):
        return False
    try:
        record = json.loads((root / PACKAGES_RECORD).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return False
    pins = record.get("pins") if isinstance(record, dict) else None
    if record.get("sha256") != release.hashes[name] or not isinstance(pins, dict) or not pins:
        return False
    return all(installed_version(str(package)) == version for package, version in pins.items())


VENDOR_STAMP = ".from-release"  # in .tools/vendor: the hash of the crates archive it was unpacked from


def cargo_config(root: Path) -> Path:
    return root / ".tools" / "cargo" / "config.toml"


def ours(config: Path) -> bool:
    try:
        return config.read_text(encoding="utf-8").startswith("# Written by NitroLearn's installer")
    except OSError:
        return False


def use_vendored_crates(root: Path, release: Release | None) -> bool:
    """With Rust in the folder: the release's copy of every Rust crate in .tools/vendor, and cargo told to
    take crates only from there (.tools/cargo/config.toml), so no build needs crates.io. Without that copy,
    an earlier one and its setting are removed, and cargo uses crates.io."""
    names = bundles()
    config, vendor = cargo_config(root), root / ".tools" / str(names.VENDOR)
    name = str(names.crates_asset(release.version)) if release is not None else ""
    if release is None or name not in release.hashes:
        if ours(config):
            config.unlink()
            shutil.rmtree(vendor, ignore_errors=True)
            note("The release has no copy of the Rust crates: cargo downloads them from crates.io.")
        return False
    if config.exists() and not ours(config):
        note(f"{config} has settings of its own, so cargo keeps them and downloads crates from crates.io.")
        return False
    wanted = release.hashes[name]
    stamp = vendor / VENDOR_STAMP
    if not (stamp.is_file() and stamp.read_text(encoding="utf-8").strip() == wanted):
        say("The Rust crates, from the release's own copy (no crates.io needed)")
        archive = release.get(name, root / ".tmp" / "release" / name)
        unpacked = root / ".tools" / "vendor.new"
        shutil.rmtree(unpacked, ignore_errors=True)
        prefix = f"{names.VENDOR}/"
        with tarfile.open(archive, "r:gz") as tar:
            members = [
                m for m in tar.getmembers() if m.name.startswith(prefix) or m.name == names.VENDOR_LIST
            ]
            tar.extractall(unpacked, members=members, filter="data")
        shutil.rmtree(vendor, ignore_errors=True)
        (unpacked / str(names.VENDOR)).rename(vendor)
        if (unpacked / str(names.VENDOR_LIST)).is_file():
            (unpacked / str(names.VENDOR_LIST)).replace(vendor / str(names.VENDOR_LIST))
        shutil.rmtree(unpacked, ignore_errors=True)
        stamp.write_text(wanted + "\n", encoding="utf-8")
    config.parent.mkdir(parents=True, exist_ok=True)
    config.write_text(str(names.CARGO_CONFIG).format(vendor=names.VENDOR), encoding="utf-8")
    return True


READY_RECORD = Path(".tools") / "ready-made.json"  # the release's core and programs last installed


def ready_made_record(root: Path, found: ReadyMade) -> dict[str, str]:
    """What install_ready_made records once it has installed `found`: the release files' hashes, and the
    hash of the core it placed (a core built again since, with one's own Rust rewards, no longer matches)."""
    cores = sorted(
        path for path in (root / "python" / "nitro").glob("_core.*") if path.suffix in (".pyd", ".so")
    )
    return {
        "wheel": found.release.hashes[found.wheel],
        "archive": found.release.hashes[found.archive],
        "core": sha256_of(cores[0]) if len(cores) == 1 else "",
    }


def programs_in_place(root: Path) -> bool:
    """Whether every one of the release's programs is in .tools/prebuilt, none of them empty, with
    prebuilt.json (antivirus may have taken one away since)."""
    folder = root / ".tools" / "prebuilt"
    names = [f"{name}.exe" if WINDOWS else name for name in PROGRAMS] + ["prebuilt.json"]
    try:
        return all((folder / name).is_file() and (folder / name).stat().st_size > 0 for name in names)
    except OSError:
        return False


def ready_made_in_place(root: Path, found: ReadyMade, extras: str) -> bool:
    """Whether `found` is installed already, so nothing need be downloaded or installed again (running the
    installer again for the same version): the same release files as last time, NitroLearn of that
    version with the same extras in .venv, every one of its programs, and the very core placed then, built
    from this folder's code."""
    try:
        record = json.loads((root / READY_RECORD).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return False
    if not isinstance(record, dict) or record.get("extras") != extras:
        return False
    if {key: record.get(key) for key in ("wheel", "archive", "core")} != ready_made_record(root, found):
        return False
    there = programs_in_place(root)
    return there and installed_version("nitrolearn") == found.release.version and core_matches_code()


def install_ready_made(
    uv: Path, root: Path, found: ReadyMade, extras: str, wheels: Path | None = None, no_deps: bool = False
) -> bool:
    """The release's core and programs; False (and why) when the core is for other code than this folder's.
    `no_deps`: the packages it needs are installed already (wheels_in_place), so only NitroLearn is."""
    if ready_made_in_place(root, found, extras):
        note(f"NitroLearn {found.release.version}'s ready-made core and programs are installed already.")
        return True
    (root / READY_RECORD).unlink(missing_ok=True)
    say(f"NitroLearn {found.release.version}'s ready-made core and programs")
    downloads = root / ".tmp" / "release"
    wheel = found.release.get(found.wheel, downloads / found.wheel)
    archive = found.release.get(found.archive, downloads / found.archive)
    run(
        [
            uv,
            "pip",
            "install",
            "--python",
            sys.executable,
            *from_wheels(wheels),
            *(["--no-deps"] if no_deps else []),
            "--reinstall-package",
            "nitrolearn",
            f"nitrolearn[{extras}] @ {wheel.resolve().as_uri()}",
        ],
        minutes=PACKAGES_MINUTES,
        what="Installing NitroLearn",
    )
    use_source_folder(site_packages(), root)
    taken = unpack_programs(archive, root / ".tools" / "prebuilt")
    note(f"Ready-made programs: {', '.join(taken)}")
    shutil.rmtree(downloads, ignore_errors=True)
    if not core_matches_code():
        note("The ready-made core is for other code than this folder's (a changed or newer copy).")
        return False
    with contextlib.suppress(OSError, KeyError):
        record = ready_made_record(root, found) | {"extras": extras}
        (root / READY_RECORD).write_text(json.dumps(record, indent=1) + "\n", encoding="utf-8")
    return True


def msvc_found() -> bool:
    """Windows: Microsoft's C++ build tools (Visual Studio or its Build Tools, with the C++ workload)."""
    vswhere = (
        Path(os.environ.get("PROGRAMFILES(X86)", r"C:\Program Files (x86)"))
        / "Microsoft Visual Studio"
        / "Installer"
        / "vswhere.exe"
    )
    if not vswhere.is_file():
        return False
    done = subprocess.run(
        [
            str(vswhere),
            "-latest",
            "-products",
            "*",
            "-requires",
            "Microsoft.VisualStudio.Component.VC.Tools.x86.x64",
            "-property",
            "installationPath",
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    return done.returncode == 0 and bool(done.stdout.strip())


def compiler_problem() -> str | None:
    """What is missing to compile NitroLearn's Rust code (which also compiles some C), or None."""
    if WINDOWS:
        if msvc_found():
            return None
        return (
            "This needs Microsoft's C++ build tools, which this installer never installs (they change "
            "Windows itself). Install 'Build Tools for Visual Studio 2022' from "
            f"{BUILD_TOOLS_URL} (under 'Tools for Visual Studio'), tick 'Desktop development with C++', then "
            "run the installer again. Only your own Rust rewards and developers need them."
        )
    if any(shutil.which(name) for name in ("cc", "gcc", "clang")):
        return None
    return (
        "Building NitroLearn from its code needs a C compiler: install your system's build tools (on "
        "Ubuntu or Debian: sudo apt install build-essential), then run the installer again."
    )


def cargo_path() -> Path:
    return Path(os.environ["CARGO_HOME"]) / "bin" / ("cargo.exe" if WINDOWS else "cargo")


def rust_pin() -> tuple[str, list[str]]:
    """The Rust version rust-toolchain.toml pins (every build uses it) and the components it lists."""
    with (ROOT / "rust-toolchain.toml").open("rb") as file:
        toolchain = tomllib.load(file)["toolchain"]
    return str(toolchain["channel"]), [str(name) for name in toolchain.get("components", [])]


def rust_toolchains(rustup: Path) -> list[str]:
    """The toolchains installed in the folder's rustup (names like 1.97.0-x86_64-pc-windows-msvc)."""
    try:
        done = subprocess.run([str(rustup), "toolchain", "list"], capture_output=True, text=True, check=False)
    except OSError:
        return []
    # "no installed toolchains" when there are none
    return [
        line.split()[0] for line in done.stdout.splitlines() if line.strip() and not line.startswith("no ")
    ]


RUST_STEP = "Installing the tools to build your own Rust rewards"


def ensure_rust(root: Path) -> None:
    """The pinned Rust (rust-toolchain.toml) in NitroLearn's folder (.tools; RUSTUP_HOME and CARGO_HOME point
    there, PATH is not changed), as rustup's default there too, so builds outside the folder use it as well.
    Another Rust left in the folder by an earlier install is removed: nothing builds with it."""
    step("rust", "start")
    _ensure_rust(root)
    step("rust", "done")


def _ensure_rust(root: Path) -> None:
    channel, components = rust_pin()
    with_components = [part for name in components for part in ("--component", name)]
    rustup = cargo_path().with_name("rustup.exe" if WINDOWS else "rustup")
    if rustup.exists():
        installed = rust_toolchains(rustup)
        if not any(name.startswith(f"{channel}-") for name in installed):
            say(f"Installing Rust {channel} into this folder")
            run(
                [
                    rustup,
                    "toolchain",
                    "install",
                    channel,
                    "--profile",
                    "minimal",
                    "--no-self-update",
                    *with_components,
                ],
                minutes=RUST_MINUTES,
                what=RUST_STEP,
            )
        else:
            note(f"Rust {channel} is in this folder.")
        run([rustup, "default", channel], what=RUST_STEP)
        for name in installed:
            if not name.startswith(f"{channel}-"):
                note(f"Removing {name} from this folder: NitroLearn builds with Rust {channel}.")
                run([rustup, "toolchain", "uninstall", name], check=False)
        return
    say("Installing the tools to build your own Rust rewards (about 1.5 GB)")
    triple = "x86_64-pc-windows-msvc" if WINDOWS else "x86_64-unknown-linux-gnu"
    url = RUSTUP.format(triple=triple, exe=".exe" if WINDOWS else "")
    try:
        expected = fetch(url + ".sha256").decode("utf-8").split()[0].lower()
    except (urllib.error.URLError, OSError) as err:
        raise Stop(
            f"The tools to build your own Rust rewards could not be downloaded. {DOWNLOAD_HINT}",
            f"{url}.sha256: {err}",
        ) from None
    installer = fetch_checked(
        url, expected, root / ".tmp" / ("rustup-init.exe" if WINDOWS else "rustup-init")
    )
    installer.chmod(0o755)
    options = ["-y", "--no-modify-path", "--profile", "minimal", "--default-toolchain", channel]
    run([installer, *options, *with_components], minutes=RUST_MINUTES, what=RUST_STEP)
    installer.unlink()
    note(RUSTUP_PATH_NOTE)


def add_dev_components() -> None:
    """--dev: rustfmt and clippy in the folder's pinned Rust, for the code checks (tools/check.ps1,
    tools/check.sh). rust-toolchain.toml lists them, so this only adds them to a Rust installed without."""
    rustup = cargo_path().with_name("rustup.exe" if WINDOWS else "rustup")
    if not rustup.exists():
        note("Rust is not in this folder, so rustfmt and clippy were not added: the code checks need them.")
        return
    channel, _ = rust_pin()
    say(f"Adding rustfmt and clippy to Rust {channel} in this folder (for the code checks)")
    run([rustup, "component", "add", "--toolchain", channel, "rustfmt", "clippy"], minutes=RUST_MINUTES)


def folder_rust(root: Path) -> bool:
    """Whether Rust is in NitroLearn's folder (its rustup)."""
    return (root / ".tools" / "cargo" / "bin" / ("rustup.exe" if WINDOWS else "rustup")).is_file()


def remove_rust(root: Path) -> None:
    """Rust switched off on an install of the ready-made core: the folder's Rust goes (its rustup and cargo
    folders, inside NitroLearn's folder only)."""
    say("Removing Rust from this folder (switched off; this frees about 1.5 GB)")
    for name in ("rustup", "cargo", "vendor"):
        shutil.rmtree(root / ".tools" / name, ignore_errors=True)


# ---------- the windowless Python ----------

# A Windows program's subsystem (its PE header): 2 is a windowed program, 3 one that needs a console.
GUI_PROGRAM = 2
CONSOLE_PROGRAM = 3


def program_subsystem(path: Path) -> int | None:
    """The subsystem a Windows program (.exe) declares in its header; None when it is not one."""
    try:
        with path.open("rb") as file:
            head = file.read(4096)
    except OSError:
        return None
    if head[:2] != b"MZ" or len(head) < 0x40:
        return None
    pe = int.from_bytes(head[0x3C:0x40], "little")
    field = pe + 24 + 68  # the optional header follows the 4-byte signature and the 20-byte file header
    if head[pe : pe + 4] != b"PE\0\0" or len(head) < field + 2:
        return None
    return int.from_bytes(head[field : field + 2], "little")


def windowless_python(prefix: Path, base_prefix: Path) -> str:
    """Makes the environment's pythonw.exe a windowed program again: "fixed", "fine", or why it stays.

    uv makes .venv's python.exe and pythonw.exe as small console programs that start the base Python's
    python.exe, so a pythonw.exe started from the Start menu or the setup's Finish page opened an empty
    console window behind the dashboard. Python's own windowed launcher for environments (in its
    Lib/venv/scripts/nt) takes its place: it reads pyvenv.cfg's home and starts the base pythonw.exe there."""
    target = prefix / "Scripts" / "pythonw.exe"
    if program_subsystem(target) != CONSOLE_PROGRAM:
        return "fine"
    source = base_prefix / "Lib" / "venv" / "scripts" / "nt" / "pythonw.exe"
    if program_subsystem(source) != GUI_PROGRAM:
        return f"{source} is not Python's windowed launcher"
    new, old = target.with_name("pythonw.exe.new"), target.with_name("pythonw.exe.old")
    try:
        shutil.copyfile(source, new)
        old.unlink(missing_ok=True)
        target.replace(old)  # a program that is running (an open dashboard) can be renamed, not replaced
    except OSError as err:
        new.unlink(missing_ok=True)
        return f"pythonw.exe could not be changed ({err})"
    try:
        new.replace(target)
    except OSError as err:
        old.replace(target)
        return f"pythonw.exe could not be changed ({err})"
    with contextlib.suppress(OSError):
        old.unlink()  # still running: deleted by the next install
    return "fixed"


def install_from_code(
    uv: Path, root: Path, extras: str, release: Release | None = None, wheels: Path | None = None
) -> None:
    problem = compiler_problem()
    if problem is not None:
        raise Stop(problem)
    say(
        "Building NitroLearn from its code: about 30 minutes the first time (Rust is set up in this folder, "
        "then it compiles NitroLearn's core), a few minutes after that"
    )
    ensure_rust(root)
    use_vendored_crates(root, release)
    (site_packages() / FOLDER_PTH).unlink(missing_ok=True)  # left by an install of the ready-made core
    run(
        [
            uv,
            "pip",
            "install",
            "--python",
            sys.executable,
            *from_wheels(wheels),
            "--editable",
            f"{root}[{extras}]",
        ],
        minutes=BUILD_MINUTES,
        what="Building NitroLearn",
    )
    ascii_pth_files(site_packages())  # the editable install's .pth names the folder, maybe with é or Ł
    write_core_notices(root)


def write_core_notices(root: Path) -> None:
    """After a build from the code: the core's third-party notices beside it, from the build's own crates."""
    tool = root / "python" / "nitro" / "notices.py"
    out = root / "python" / "nitro" / CORE_NOTICES
    if run([sys.executable, tool, "core", "--out", out], check=False) != 0:
        note(
            f"The core's licence notices could not be written. Write them later with: python {tool} core "
            f"--out {out}"
        )


OWN_REWARDS = Path("my-settings") / "rust-files.txt"  # the user's own Rust rewards (nitro.rebuild's list)


def rebuild_own_rewards(rust: bool, nitro: Callable[..., int] | None = None) -> bool:
    """The release's ready-made core has none of the user's own Rust rewards: with Rust in the folder and
    the build tools on the PC, they are built in again (`nitro rebuild`); otherwise it says how. True when
    they were built in."""
    if not rust:
        tell(
            "Your own Rust rewards are not built in any more; your files are kept. To build them in, run the "
            'installer again with "Tools to build your own Rust rewards" ticked: it does it by itself.'
        )
        return False
    problem = compiler_problem()
    if problem is not None:
        tell(f"Your own Rust rewards were not built in again; your files are kept. {problem}")
        return False
    say("Building your own Rust rewards into NitroLearn again (a few minutes)")
    command = [sys.executable, "-m", "nitro", "rebuild"]
    code = nitro("rebuild") if nitro is not None else run(command, check=False, minutes=BUILD_MINUTES)
    if code != 0:
        tell(
            "Your own Rust rewards could not be built in. NitroLearn works without them, and your files are "
            "kept. Open NitroLearn and press Build on the Resources page: it says what is wrong."
        )
        return False
    return True


# ---------- what to install: the optional parts ----------

CHOICES_RECORD = Path(".tools") / "install_choices.json"  # the parts chosen at the last install
SHORTCUTS_RECORD = Path(".tools") / "shortcuts.json"  # the shortcuts tools/app_shortcuts.ps1 made
# The optional parts in the menu's order (Windows-only ones are left out elsewhere).
PARTS = ("gpu", "rlbot", "start_menu", "desktop", "rust", "dev", "recordings")
WINDOWS_ONLY = frozenset({"rlbot", "start_menu", "desktop"})
RLBOT_SITE = "https://rlbot.org"
RECORDINGS_MINUTES = 30


@dataclass(frozen=True)
class Found:
    """What the installer finds before it downloads anything: what the menu starts from."""

    windows: bool
    person: bool  # someone at the console can answer
    card: str  # the NVIDIA card PyTorch will use ("" when there is none)
    no_card: str  # why PyTorch is for the processor ("" when there is a card)
    ready_made: bool  # the release has NitroLearn's ready-made core for this version and PC
    from_source: bool  # --from-source
    first: bool  # no install has recorded its choices or made shortcuts here yet
    has: Mapping[str, bool]  # the parts here already ("torch": any PyTorch; "gpu": a graphics-card one)
    rlbot4: str = ""  # an RLBot v4 install found ("" when none)


def shown_parts(found: Found) -> list[str]:
    """The parts the menu lists, numbered from 1 in this order."""
    return [part for part in PARTS if found.windows or part not in WINDOWS_ONLY]


def rust_required(found: Found, wishes: Mapping[str, bool]) -> bool:
    """NitroLearn is built from its code (no ready-made core, --from-source, or developer tools): Rust is
    needed then, not optional."""
    return not found.ready_made or found.from_source or wishes.get("dev", False)


def default_wishes(found: Found, recorded: Mapping[str, object]) -> dict[str, bool]:
    """What the menu starts with: the parts installed already, and those chosen at the last install
    (.tools/install_choices.json) that are not there yet (an install that stopped before making them); for
    the rest, the first install's defaults with a person at the console (the Start menu shortcut and RLBot
    v5), and graphics-card PyTorch when there is a card. Without a person nothing outside the folder is made
    unless a switch or an earlier choice asks for it."""
    has = found.has
    offer = found.first and found.person

    def kept(part: str) -> bool:
        return has.get(part, False) or recorded.get(part) is True

    return {
        "gpu": bool(found.card) and (has.get("gpu", False) if has.get("torch") else True),
        "rlbot": kept("rlbot") or offer,
        "start_menu": kept("start_menu") or offer,
        "desktop": kept("desktop"),
        "rust": kept("rust"),
        "dev": recorded.get("dev") is True,
        "recordings": kept("recordings"),
    }


def effective(found: Found, wishes: Mapping[str, bool]) -> dict[str, bool]:
    """The parts that will be there: the wishes, with what cannot be otherwise (no card: no graphics-card
    PyTorch; RLBot v5 installed stays; the desktop shortcut comes with the Start menu one; Rust when
    NitroLearn is built from its code; Windows-only parts only on Windows)."""
    out = {part: bool(wishes.get(part, False)) for part in PARTS}
    out["gpu"] = out["gpu"] and bool(found.card)
    out["rlbot"] = out["rlbot"] or found.has.get("rlbot", False)
    out["start_menu"] = out["start_menu"] or out["desktop"]
    out["rust"] = out["rust"] or rust_required(found, out)
    if not found.windows:
        out |= dict.fromkeys(WINDOWS_ONLY, False)
    return out


def locked(found: Found, wishes: Mapping[str, bool], part: str) -> str:
    """Why `part` cannot be switched now ("" when it can)."""
    if part == "gpu" and not found.card:
        return f"{found.no_card}, so PyTorch for the processor is installed."
    if part == "rlbot" and found.has.get("rlbot"):
        return "RLBot v5 is installed. It is its own program: remove it from Windows' Apps list."
    if part == "rust" and rust_required(found, wishes):
        return "Rust is needed: NitroLearn is built from its code on this PC."
    return ""


def toggle(found: Found, wishes: Mapping[str, bool], part: str) -> tuple[dict[str, bool], str]:
    """The wishes with `part` switched, and "" (or why it cannot be switched, the wishes unchanged)."""
    new = dict(wishes)
    why = locked(found, new, part)
    if why:
        return new, why
    new[part] = not effective(found, new)[part]
    if part == "start_menu" and not new[part]:
        new["desktop"] = False  # the desktop shortcut comes with the Start menu one
    if part == "desktop" and new[part]:
        new["start_menu"] = True
    return new, ""


def switched(args: argparse.Namespace) -> dict[str, bool]:
    """The parts set on the command line; with any of them, the menu is not shown. --parts sets every part
    (those it names on, the rest off), as the setup wizard's choices do."""
    if getattr(args, "parts", None) is not None:
        named = set(parts_list(args.parts))
        return {part: part in named for part in PARTS}
    out = {}
    if args.torch == "cpu":
        out["gpu"] = False
    elif args.torch != "auto":
        out["gpu"] = True
    if args.rlbot:
        out["rlbot"] = True
    if args.no_rlbot:
        out["rlbot"] = False
    if args.no_shortcuts:
        out |= {"start_menu": False, "desktop": False}
    if args.desktop:
        out |= {"start_menu": True, "desktop": True}
    if getattr(args, "start_menu", False):
        out |= {"start_menu": True, "desktop": False}
    if getattr(args, "gpu", False):
        out["gpu"] = True
    for part in ("rust", "dev", "recordings"):
        if getattr(args, part):
            out[part] = True
    return out


def part_text(found: Found, wishes: Mapping[str, bool], part: str) -> str:
    """A part's line in the menu, after its number."""
    if part == "gpu":
        if not found.card:
            return (
                f"PyTorch for the graphics card: {found.no_card}, so PyTorch for the processor (about 1.5 GB "
                "on disk)"
            )
        return f"PyTorch for the graphics card, {found.card} (9 GB on disk; off: for the processor, 1.5 GB)"
    if part == "rlbot":
        if found.has.get("rlbot"):
            return "RLBot v5, to play your bots in Rocket League (installed)"
        text = "RLBot v5, to play your bots in Rocket League (its own installer opens; a few MB)"
        if found.rlbot4:
            text += (
                f"\n         (RLBot v4 is at {found.rlbot4}: NitroLearn's bots need v5, which installs next "
                "to it)"
            )
        return text
    if part == "start_menu":
        return "Start menu shortcut"
    if part == "desktop":
        return "Desktop shortcut (with the Start menu one)"
    if part == "rust":
        if rust_required(found, wishes):
            return "Rust in NitroLearn's folder: required, as NitroLearn is built from its code here (1.5 GB)"
        return "Tools to build your own Rust rewards (Rust in NitroLearn's folder, about 1.5 GB)"
    if part == "dev":
        return "Developer tools: tests, rustfmt and clippy (builds NitroLearn from its code, with Rust)"
    return "RocketSim's game recordings now (119 MB; else downloaded the first time a feature needs them)"


def menu_text(found: Found, wishes: Mapping[str, bool]) -> str:
    on = effective(found, wishes)
    core = "built from its code" if rust_required(found, on) else "ready-made"
    lines = [
        "",
        "What to install",
        "  Always installed: Python and NitroLearn's private environment, NitroLearn's core and programs",
        f"  ({core}), and the arena files.",
        "  PyTorch comes from PyTorch's site and the arena files from RLGym; the rest from NitroLearn's",
        "  release (or from its original site).",
    ]
    if not found.first:
        lines.append("  Ticked parts are here now: switch one off to remove it, or on to add it.")
    lines.append("")
    for number, part in enumerate(shown_parts(found), 1):
        lines.append(f"  [{'x' if on[part] else ' '}] {number}  {part_text(found, on, part)}")
    lines += ["", "Type a number to switch it on/off (or several: 3 4), Enter to install."]
    return "\n".join(lines)


def read_numbers(text: str, count: int) -> list[int] | None:
    """The part numbers typed ("3", "3 4", "3,4"); [] for Enter alone; None for anything else."""
    words = text.replace(",", " ").split()
    if not all(word.isdigit() and 1 <= int(word) <= count for word in words):
        return None
    return [int(word) for word in words]


def choose_parts(
    found: Found,
    wishes: Mapping[str, bool],
    ask: Callable[[str], str],
    show: Callable[[str], None] = print,
) -> dict[str, bool]:
    """The menu: shown again after each change until Enter alone (or the end of the input)."""
    current = dict(wishes)
    parts = shown_parts(found)
    while True:
        show(menu_text(found, current))
        try:
            answer = ask("> ")
        except EOFError:
            answer = ""
        numbers = read_numbers(answer, len(parts))
        if numbers is None:
            show(f"Type a number from 1 to {len(parts)}, or press Enter to install.")
            continue
        if not numbers:
            return current
        for number in numbers:
            current, why = toggle(found, current, parts[number - 1])
            if why:
                show(f"{number}: {why}")


def decide(
    found: Found,
    recorded: Mapping[str, object],
    switches: Mapping[str, bool],
    ask: Callable[[str], str],
    show: Callable[[str], None] = print,
) -> dict[str, bool]:
    """The parts to have after this install: the menu with a person and no switches; else the current state
    (first install: the defaults) with the switches."""
    wishes = default_wishes(found, recorded) | dict(switches)
    if found.person and not switches:
        wishes = choose_parts(found, wishes, ask, show)
    return effective(found, wishes)


def read_record(root: Path) -> dict[str, object]:
    try:
        data = json.loads((root / CHOICES_RECORD).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}
    return data if isinstance(data, dict) else {}


def write_record(root: Path, choices: Mapping[str, bool]) -> None:
    file = root / CHOICES_RECORD
    file.parent.mkdir(parents=True, exist_ok=True)
    file.write_text(json.dumps(dict(choices), indent=1) + "\n", encoding="utf-8")


def nitro_module(name: str) -> ModuleType | None:
    """One of NitroLearn's standard-library-only modules (rlbot_find, recordings, folder_env), loaded from
    this folder's code before NitroLearn is installed."""
    return _load(ROOT / "python" / "nitro" / f"{name}.py", f"nitro_{name}_for_installer")


def _load(path: Path, name: str) -> ModuleType | None:
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        return None
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module  # dataclasses look their module up
    try:
        spec.loader.exec_module(module)
    except (OSError, ImportError):
        sys.modules.pop(name, None)
        return None
    return module


def shortcuts_made(root: Path) -> tuple[bool, bool]:
    """(Start menu, desktop) shortcuts that tools/app_shortcuts.ps1 recorded and that are still there: one
    deleted since counts as missing, so the install makes it again. The record names the desktop one; in
    a record without that name (older versions), the desktop one is the second."""
    try:
        data = json.loads((root / SHORTCUTS_RECORD).read_text(encoding="utf-8"))
        made = data.get("shortcuts", [])
        desktop = data.get("desktop")
    except (OSError, ValueError, AttributeError):
        return False, False
    listed = made if isinstance(made, list) else []
    links = [link for link in listed if isinstance(link, str)]
    if isinstance(desktop, str) and desktop in links:
        start = any(Path(link).is_file() for link in links if link != desktop)
        return start, Path(desktop).is_file()
    there = [isinstance(link, str) and Path(link).is_file() for link in listed[:2]]
    there += [False] * (2 - len(there))
    return there[0], there[1]


def look_around(
    root: Path, windows: bool, person: bool, card: str, no_card: str, ready: bool, from_source: bool
) -> Found:
    """What is installed here already, for the menu."""
    torch = installed_version("torch") or ""
    start, desktop = shortcuts_made(root)
    has = {
        "torch": bool(torch),
        "gpu": bool(torch) and not torch.endswith("+cpu"),
        "start_menu": start,
        "desktop": desktop,
        "rust": folder_rust(root),
    }
    recordings = nitro_module("recordings")
    has["recordings"] = bool(recordings and recordings.downloaded(root / "rocketsim_recordings"))
    older = ""
    if windows:
        finder = nitro_module("rlbot_find")
        local = os.environ.get("LOCALAPPDATA")
        local_path = Path(local) if local else None
        if finder is not None:
            has["rlbot"] = finder.find_v5(local_path) is not None
            older = str(finder.find_older(local_path) or "")
    first = not (root / CHOICES_RECORD).is_file() and not (root / SHORTCUTS_RECORD).is_file()
    return Found(windows, person, card, no_card, ready, from_source, first, has, older)


# ---------- room on the disk ----------


def space_needed_gb(found: Found, choices: Mapping[str, bool], torch: str, wanted: str) -> float:
    """About how much more room this install takes (downloads kept in .cache included): PyTorch when it is
    not the build wanted yet (about 9 GB for the graphics card, 1.5 GB for the processor), NitroLearn and
    its packages on a first install, Rust and the recordings when they are added."""
    needed = 0.0 if found.has.get("torch") else 0.5
    if torch != wanted:
        needed += 9.0 if not wanted.endswith("+cpu") else 1.5
    if choices.get("rust") and not found.has.get("rust"):
        needed += 1.5
    if choices.get("recordings") and not found.has.get("recordings"):
        needed += 0.15
    return needed


def check_space(root: Path, needed: float, free: float | None = None) -> None:
    """Stops before anything is downloaded when the disk cannot hold what this install adds."""
    free = free_gb(root) if free is None else free
    if free is None or needed <= 0 or free >= needed + LOW_DISK_GB:
        return
    disk, more = root.anchor or root, max(1, round(needed))
    raise Stop(
        f"Not enough free disk space: this install needs about {more} GB more on {disk}, which has "
        f"{free:.1f} GB free. Free up space, or install NitroLearn on a drive with more room, then run the "
        "installer again."
    )


# ---------- the whole setup ----------


def parse(argv: Sequence[str]) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="NitroLearn's installer steps (run by install.ps1 / install.sh)"
    )
    parser.add_argument("--uv", type=Path, required=True, help="the uv program in .tools/uv")
    parser.add_argument("--torch", choices=("auto", *TORCH_VARIANTS), default="auto", help="PyTorch build")
    parser.add_argument("--cpu", action="store_true", help="PyTorch for the processor (as --torch cpu)")
    parser.add_argument("--rust", action="store_true", help="also put Rust in the folder (own Rust rewards)")
    parser.add_argument("--from-source", action="store_true", help="build NitroLearn from its code")
    parser.add_argument("--dev", action="store_true", help="developer install (tests and code checkers)")
    parser.add_argument("--recordings", action="store_true", help="download RocketSim's recordings now")
    parser.add_argument("--no-launch", action="store_true", help="do not open the dashboard at the end")
    parser.add_argument(
        "--rlbot", action="store_true", help="also install RLBot v5 with its own installer (Windows)"
    )
    parser.add_argument("--no-rlbot", action="store_true", help="do not install RLBot v5 (Windows)")
    parser.add_argument("--desktop", action="store_true", help="Start menu and desktop shortcuts (Windows)")
    parser.add_argument("--start-menu", action="store_true", help="a Start menu shortcut only (Windows)")
    parser.add_argument("--no-shortcuts", action="store_true", help="no shortcuts; removes earlier ones")
    parser.add_argument(
        "--gpu", action="store_true", help="PyTorch for the graphics card (when there is one)"
    )
    parser.add_argument(
        "--parts",
        help=f"exactly these optional parts, comma-separated, the rest off ({','.join(PARTS)}; none for "
        "none); the setup wizard passes its choices so",
    )
    parser.add_argument(
        "--bundles",
        type=Path,
        help=f"a folder of the release's files to install from (default: {RELEASE_FOLDER})",
    )
    parser.add_argument("--progress", action="store_true", help="a line per step, for the setup wizard")
    args = parser.parse_args(argv)
    if args.cpu:
        args.torch = "cpu"
    if args.parts is not None:
        unknown = sorted(set(parts_list(args.parts)) - set(PARTS))
        if unknown:
            parser.error(f"--parts: no such part: {', '.join(unknown)} (the parts: {', '.join(PARTS)})")
    return args


def parts_list(text: str) -> list[str]:
    """The parts named in --parts ("none" for none)."""
    return [part.strip() for part in text.split(",") if part.strip() not in ("", "none")]


def torch_choice(root: Path, asked: str) -> str | None:
    """A PyTorch build chosen with --torch is remembered, so running the installer again keeps it."""
    remembered = root / ".tools" / "torch-choice.txt"
    if asked != "auto":
        remembered.parent.mkdir(parents=True, exist_ok=True)
        remembered.write_text(asked + "\n", encoding="utf-8")
        return asked
    try:
        text = remembered.read_text(encoding="utf-8").strip()
    except OSError:
        return None
    return text if text in TORCH_VARIANTS else None


# ---------- tidying up after an older version ----------


def tidy_module() -> ModuleType:
    """tools/install_tidy.py: removes what an older version installed that this one no longer uses."""
    module = _load(ROOT / "tools" / "install_tidy.py", "nitro_install_tidy_for_installer")
    if module is None:
        raise Stop(INCOMPLETE, "tools/install_tidy.py is missing")
    return module


def own_venv(root: Path) -> bool:
    """Whether this Python is the folder's own .venv: the only environment whose packages are tidied."""
    try:
        return os.path.samefile(sys.prefix, root / ".venv")
    except OSError:
        return False


def package_versions(root: Path) -> dict[str, str]:
    """The packages in .venv now (name -> version), to tell afterwards which were replaced."""
    if not own_venv(root):
        return {}
    try:
        found = tidy_module().installed([site_packages()])
    except Exception:  # only used to tidy up: never stops an install
        return {}
    return {name: str(dist.version) for name, dist in found.items()}


def seed_package_record(root: Path) -> None:
    """Before anything is installed: the record of the installer's packages for a folder an older
    installer set up (install_tidy.seed_record), so the tidy afterwards removes only what NitroLearn put
    there. Never stops the install."""
    if not own_venv(root):
        return
    with contextlib.suppress(Exception):  # only used to tidy up
        tidy_module().seed_record(root, [site_packages()], pinned=recorded_pins(root))


def wanted_packages(extras: str, wheels: Path | None, pinned: Iterable[str] = ()) -> dict[str, list[str]]:
    """What this version installs into .venv (name -> extras), whose requirements are kept with them:
    NitroLearn with its extras, PyTorch, maturin (`nitro rebuild`), the dashboard's Qt window on Linux
    (kept whether or not this install has a desktop to show it on), and every package the release's copy
    pins: from its requirements in `wheels`, or `pinned` (recorded_pins) when that copy was installed
    already."""
    wanted: dict[str, list[str]] = {
        "nitrolearn": extras.split(","),
        "torch": [],
        "maturin": [],
    }
    if sys.platform.startswith("linux"):
        wanted["pywebview"] = ["qt"]
    names = list(pinned)
    if wheels is not None:
        with contextlib.suppress(OSError):
            listed = (wheels / str(bundles().REQUIREMENTS)).read_text(encoding="utf-8")
            names += re.findall(r"^([A-Za-z0-9][A-Za-z0-9._-]*)==", listed, re.MULTILINE)
    for name in names:
        wanted.setdefault(name, [])
    return wanted


def tidy_up(uv: Path, root: Path, wanted: Mapping[str, Sequence[str]], before: Mapping[str, str]) -> None:
    """Removes what an older version installed in the folder that this one no longer uses
    (tools/install_tidy.py), and says in one line what went and the room it freed. Never stops the
    install: what could not be removed is said, and the next install tries again."""
    say("Tidying up what an older version left that this one no longer uses")
    try:
        tidy = tidy_module()
        places = [site_packages()] if own_venv(root) else []
        rust = rust_pin()[0] if folder_rust(root) else None
        found = tidy.plan(root, places, wanted, before, rust=rust)
        if found.packages.by_hand:
            note(f"Kept, installed by hand (not by the installer): {', '.join(found.packages.by_hand)}.")
        free_before = free_gb(root)

        def uv_run(arguments: list[str]) -> int:
            return run([uv, *arguments], check=False)

        done = tidy.carry_out(found, root, uv_run, places)
        free_after = free_gb(root)
        freed = None if free_before is None or free_after is None else free_after - free_before
        note(tidy.summary(done, freed))
        if done.packages and not WINDOWS:
            note("Packages were removed: if NitroLearn's dashboard is open, close it and open it again.")
        for problem in done.problems:
            note(f"Not removed: {problem}. The next install tries again.")
    except Exception as err:  # tidying up never stops an install
        note(f"Tidying up stopped early ({err}). NitroLearn is installed; the next install tries again.")


UPDATE_BACKUPS = Path("update") / "replaced"  # in .tmp: an update's copies of files the user had changed


def clear_temporary(folder: Path) -> None:
    """Empties the temporary folder, except the copies an update (nitro.update) kept of changed files."""
    keep = folder / UPDATE_BACKUPS
    found = list(folder.iterdir()) if folder.is_dir() else []
    while found:
        path = found.pop()
        if path in keep.parents:
            found += [inner for inner in path.iterdir() if inner != keep]
        elif path.is_dir() and not path.is_symlink():
            shutil.rmtree(path, ignore_errors=True)
        else:
            with contextlib.suppress(OSError):
                path.unlink()
    folder.mkdir(exist_ok=True)


CHECK_FAILED = 2  # main's code when NitroLearn is installed but `nitro doctor` found problems


@dataclass(frozen=True)
class Done:
    code: int  # nitro doctor's
    found: Found
    choices: Mapping[str, bool]


def setup(
    args: argparse.Namespace,
    root: Path = ROOT,
    releases: str = RELEASES,
    facts: Callable[[], NvidiaFacts | None] = nvidia_facts,
    person: bool = False,
    ask: Callable[[str], str] = input,
) -> Done:
    PROGRESS[0] = bool(getattr(args, "progress", False))
    step("pc", "start")
    say("Setting up NitroLearn")
    detail(f"Python {sys.version.split()[0]} in {Path(sys.prefix)}")
    if WINDOWS:
        windowless = windowless_python(Path(sys.prefix), Path(sys.base_prefix))
        if windowless not in ("fine", "fixed"):
            note("NitroLearn may open with an empty black window behind it; leave that open.")
            detail(windowless)
    say("Looking at this PC")
    nvidia = facts()
    plan = plan_torch(nvidia)
    for text in plan.notes:
        (note if nvidia is None else tell)(text)
    if plan.detail:
        detail(plan.detail)
    remembered = torch_choice(root, args.torch)
    forced = remembered if remembered not in (None, "cpu") else None
    gpu_builds = list(dict.fromkeys([forced, *plan.builds])) if forced else list(plan.builds)
    card = ""
    if gpu_builds:
        names = [item.name for item in nvidia.cards if item.name] if nvidia else []
        card = names[0] if names else "an NVIDIA card"
    folder = release_folder(root, getattr(args, "bundles", None))
    if folder is not None:
        os.environ[RELEASE_FILES_ENV] = str(folder)
    release = read_release(root, releases, folder)
    ready_made = None
    if args.from_source:
        note("Building NitroLearn from its code (--from-source).")
    else:
        ready_made = find_ready_made(release)
    found = look_around(root, WINDOWS, person, card, plan.no_card, ready_made is not None, args.from_source)
    choices = decide(found, read_record(root), switched(args), ask)
    before = package_versions(root)
    seed_package_record(root)

    variant = gpu_builds[0] if choices["gpu"] else "cpu"
    check_space(
        root, space_needed_gb(found, choices, installed_version("torch") or "", f"{TORCH_VERSION}+{variant}")
    )
    step("pc", "done")

    step("torch", "start")
    if remembered is not None and (remembered == "cpu") == choices["gpu"]:
        (root / ".tools" / "torch-choice.txt").unlink(missing_ok=True)  # switched in the menu since
    elif forced is not None and args.torch == "auto":
        note(f"Using the PyTorch build chosen earlier with --torch: {forced}")
    variant = install_torch(args.uv, gpu_builds if choices["gpu"] else [], forced)
    if forced is not None and choices["gpu"] and variant != forced:
        (root / ".tools" / "torch-choice.txt").unlink(missing_ok=True)  # PyTorch has no such build
    if choices["gpu"] and variant == "cpu":
        tell(
            "The files to train on this graphics card could not be found, so bots train on the processor for "
            f"now: NitroLearn works, but trains many times slower. {plan.later or TRY_LATER}"
        )
        detail(f"PyTorch's site has none of these builds: {', '.join(gpu_builds)}; {plan.detail}")
        step("torch", "fail")
    else:
        step("torch", "done")

    step("core", "start")
    extras = "dev" if choices["dev"] else EXTRAS
    # The release's copy of the packages (not for a developer install: its tools come from PyPI); not
    # downloaded again when the very same copy is installed already.
    wheels, packaged = None, False
    if not choices["dev"] and ready_made is not None and wheels_in_place(root, release):
        note("NitroLearn's Python packages are installed already (the release's copy is unchanged).")
        packaged = True
    elif not choices["dev"]:
        wheels = unpack_wheels(root, release)
        if wheels is not None and release is not None:
            install_wheels(args.uv, wheels)
            record_wheels(root, release, wheels)
            packaged = True
    ready = False
    if ready_made is not None and not choices["dev"]:
        ready = install_ready_made(args.uv, root, ready_made, extras, wheels, packaged and wheels is None)
    if not ready:
        if packaged and wheels is None:  # the build takes its build tools from the release's copy
            wheels = unpack_wheels(root, release)
        install_from_code(args.uv, root, extras, release, wheels)
    elif choices["rust"]:
        problem = compiler_problem()
        ensure_rust(root)
        use_vendored_crates(root, release)
        if problem is not None:
            note(problem)
    elif found.has.get("rust"):
        remove_rust(root)
    if choices["dev"]:
        add_dev_components()
    keep_torch(args.uv, variant)
    # maturin: `nitro rebuild` (own Rust rewards) builds the core in place with it (in the release's copy).
    if not packaged:
        run(
            [args.uv, "pip", "install", "--python", sys.executable, "maturin>=1.15,<2"],
            minutes=PACKAGES_MINUTES,
            what="Installing NitroLearn's packages",
        )
    if sys.platform.startswith("linux") and (os.environ.get("DISPLAY") or os.environ.get("WAYLAND_DISPLAY")):
        # The dashboard's window on a Linux desktop: Qt is GPL/LGPL software, so it always comes from PyPI.
        qt = [args.uv, "pip", "install", "--python", sys.executable, "pywebview[qt]>=5.3"]
        if run(qt, check=not packaged, minutes=PACKAGES_MINUTES) != 0:
            tell("A part that draws NitroLearn's window could not be downloaded: run the installer again.")
    if ready and (root / OWN_REWARDS).is_file():
        rebuild_own_rewards(choices["rust"])
    step("core", "done")

    step("meshes", "start")
    say("The arena files")
    if fetch_arena():
        step("meshes", "done")
    else:
        tell(NO_ARENA)
        step("meshes", "fail")
    if choices["recordings"] and not found.has.get("recordings"):
        step("recordings", "start")
        say("RocketSim's game recordings")
        fetched = [sys.executable, "-m", "nitro", "fetch-recordings"]
        if run(fetched, check=False, minutes=RECORDINGS_MINUTES) != 0:
            note("They could not be fetched now: they download the first time a feature needs them.")
            step("recordings", "fail")
        else:
            step("recordings", "done")
    elif not choices["recordings"] and found.has.get("recordings"):
        recordings = nitro_module("recordings")
        if recordings is not None:
            recordings.remove_downloaded(root / "rocketsim_recordings")
            note("RocketSim's game recordings were removed (switched off): they download again when needed.")

    # The release's copy installed already (not unpacked this time): its pins as last recorded.
    pinned = recorded_pins(root) if packaged and wheels is None else []
    tidy_up(args.uv, root, wanted_packages(extras, wheels, pinned), before)
    clear_temporary(root / ".tmp")
    step("check", "start")
    say("Checking that everything works")
    code = run([sys.executable, "-m", "nitro", "doctor"], check=False, explained=True)
    if missing := missing_webview2():
        tell(f"{missing} When NitroLearn opens, it offers to open that page: press Yes.")
    step("check", "done" if code == 0 else "fail")
    return Done(code, found, choices)


# Said when the arena files could not be downloaded; the names of NitroLearn's own buttons.
NO_ARENA = (
    "The arena files (the stadium bots play in) could not be downloaded, so bots cannot train yet. Once the "
    'internet works, open NitroLearn, press "Check this PC" at the top, then "Get the arena files".'
)
ARENA_WAITS = (5, 20)  # seconds before each new try


def fetch_arena() -> bool:
    """The arena files, tried a few times: a small download, without which nothing trains."""
    command = [sys.executable, "-m", "nitro", "fetch-meshes"]
    for pause in (*ARENA_WAITS, None):
        if run(command, check=False, minutes=MESHES_MINUTES, explained=pause is not None) == 0:
            return True
        if pause is not None:
            note(f"The arena files did not come through. Trying again in {pause} seconds.")
            time.sleep(pause)
    return False


def missing_webview2() -> str:
    """Windows: what to do when this PC lacks WebView2, which draws NitroLearn's window (in nitro.doctor's
    words); "" when it is there. Asked of the Python NitroLearn is installed for by now."""
    if not WINDOWS:
        return ""
    code = "from nitro.doctor import missing_webview2; print(missing_webview2())"
    try:
        asked = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, timeout=60)
        return asked.stdout.strip() if asked.returncode == 0 else ""
    except (OSError, subprocess.SubprocessError):
        return ""


# ---------- after a successful install ----------


def interactive() -> bool:
    """Whether a person can answer here: input and output are a console window, not a file or nothing
    (`Install NitroLearn.cmd < nul > log`). On Windows the NUL device passes for a terminal, so the console
    itself is asked."""
    try:
        if not (sys.stdin.isatty() and sys.stdout.isatty()):
            return False
    except (AttributeError, ValueError):
        return False
    if sys.platform == "win32":
        import ctypes
        import msvcrt

        mode = ctypes.c_uint32()
        handle = msvcrt.get_osfhandle(sys.stdin.fileno())
        return bool(ctypes.windll.kernel32.GetConsoleMode(handle, ctypes.byref(mode)))
    return True


def powershell(root: Path, script: str, *args: str) -> int:
    """Runs one of NitroLearn's PowerShell scripts (`script`, relative to `root`)."""
    command = ["powershell", "-NoProfile", "-ExecutionPolicy", "Bypass", "-File", str(root / script), *args]
    try:
        return subprocess.run(command, cwd=root, check=False).returncode
    except OSError:
        return 1


def nitro_command(*args: str) -> int:
    """`nitro <args>` with this folder's Python (NitroLearn is installed by now), its output shown."""
    try:
        return subprocess.run([sys.executable, "-m", "nitro", *args], check=False).returncode
    except OSError:
        return 1


def make_shortcuts(root: Path, done: Done, run_script: Callable[..., int] = powershell) -> None:
    """Windows, once NitroLearn is installed: the shortcuts as chosen (tools/app_shortcuts.ps1 makes or
    removes them, only when that changed)."""
    found, choices = done.found, done.choices
    if not found.windows:
        return
    wanted = (choices["start_menu"], choices["desktop"])
    step("shortcuts", "start")
    shortcuts = "done"
    if wanted != (found.has.get("start_menu", False), found.has.get("desktop", False)):
        made = ("-Desktop",) if choices["desktop"] else () if choices["start_menu"] else ("-Remove",)
        if run_script(root, "tools/app_shortcuts.ps1", *made) != 0:
            shortcuts = "fail"
            tell(
                'The shortcuts could not be changed. "Open the dashboard" in the Shortcuts folder of '
                "NitroLearn's folder opens it too."
            )
    step("shortcuts", shortcuts)


def opens_from(root: Path) -> str:
    """Where this NitroLearn can be opened from, by the shortcuts that are really there (one may not have been
    chosen, or could not be made): start_menu, desktop, or folder, which has its own."""
    start, desktop = shortcuts_made(root)
    return "start_menu" if start else "desktop" if desktop else "folder"


def how_to_start(root: Path) -> str:
    if not WINDOWS:
        return "run ./nitro.sh dashboard (./nitro.sh --help lists every command)"
    folder = 'double-click "Open the dashboard" in the Shortcuts folder'
    shortcut = {"start_menu": "from the Start menu", "desktop": "with its shortcut on the desktop"}
    where = opens_from(root)
    return f"open NitroLearn {shortcut[where]}, or {folder}" if where in shortcut else f"{folder} of {root}"


def after_install(
    root: Path,
    no_launch: bool,
    done: Done,
    rlbot_switch: bool = False,
    run_script: Callable[..., int] = powershell,
    nitro: Callable[..., int] = nitro_command,
) -> None:
    """Windows, once NitroLearn is installed (also when the final check found something to fix, which the
    window's Check this PC shows with its buttons) and its shortcuts are made: RLBot v5
    with its own installer when chosen and not installed (`nitro install-rlbot`), then, with a person at
    the console and unless `no_launch`, the dashboard opens as its in-folder shortcut does. Off Windows,
    --rlbot only says where to get RLBot."""
    found, choices = done.found, done.choices
    if not found.windows:
        if rlbot_switch:
            note(f"RLBot v5's installer is for Windows: see {RLBOT_SITE} for this system.")
        return
    if choices["rlbot"] and not found.has.get("rlbot"):
        step("rlbot", "start")
        say("RLBot v5")
        if nitro("install-rlbot") != 0:
            step("rlbot", "fail")
            tell(
                "RLBot was not installed; it is only needed to play your bots in Rocket League. You can add "
                'it later: in NitroLearn, press "Check this PC" at the top, then "Install RLBot v5".'
            )
        else:
            step("rlbot", "done")
    if found.person and not no_launch:
        print("\nOpening NitroLearn.", flush=True)
        if run_script(root, "Shortcuts/shortcuts.ps1", "dashboard") != 0:
            note('NitroLearn did not open: double-click "Open the dashboard" in the Shortcuts folder.')


LOG = "install-log.txt"  # in NitroLearn's folder, as the setup wizard and an update write it


class Logged:
    """The console, with everything printed also added to the log: a run by hand can then be read later."""

    def __init__(self, stream: Any, log: IO[str]) -> None:
        self._stream, self._log = stream, log

    def write(self, text: str) -> int:
        self.keep(text)
        return int(self._stream.write(text))

    def keep(self, text: str) -> None:
        """`text` in the log only."""
        with contextlib.suppress(OSError, ValueError):
            self._log.write(text)

    def __getattr__(self, name: str) -> Any:
        return getattr(self._stream, name)


@contextlib.contextmanager
def logged(root: Path, by_hand: bool) -> Iterator[None]:
    """A run by hand keeps its log too; the setup wizard and an update write it themselves."""
    log: IO[str] | None = None
    if by_hand:
        with contextlib.suppress(OSError):
            log = (root / LOG).open("a", encoding="utf-8", errors="backslashreplace", buffering=1)
    if log is None:
        yield
        return
    log.write(f"\n---- installer, {time.strftime('%Y-%m-%d %H:%M')} ----\n")
    screen = sys.stdout
    sys.stdout = Logged(screen, log)
    try:
        yield
    finally:
        sys.stdout = screen
        log.close()


# Said when something nobody foresaw stops setup; what it was is in the log.
UNEXPECTED = f"Something unexpected stopped setup. Your bots are safe. {HELP_HINT}"


def stop_for(err: Exception) -> Stop:
    """Any error that ends setup, in plain words."""
    if isinstance(err, Stop):
        return err
    said = "".join(traceback.format_exception(err)).rstrip()
    if isinstance(err, OSError) and out_of_space(err):
        return Stop(disk_full(ROOT), said)
    if isinstance(err, PermissionError):
        return Stop(f"A file in NitroLearn's folder is in use. {LOCKED_HINT}", said)
    return Stop(UNEXPECTED, said)


def main(argv: Sequence[str] | None = None, env: Mapping[str, str] | None = None) -> int:
    args = parse(sys.argv[1:] if argv is None else argv)
    by_hand = not args.progress and "NITRO_INSTALL_LOGGED" not in os.environ and interactive()
    with logged(ROOT, by_hand):
        return install(args, env)


def install(args: argparse.Namespace, env: Mapping[str, str] | None = None) -> int:
    """The whole setup with its last words; the exit code (0, 1 stopped, CHECK_FAILED)."""
    for stream in (sys.stdout, sys.stderr):
        # Output to a file is in the system's code page: a folder name it has no letter for must not stop
        # the install.
        with contextlib.suppress(AttributeError, ValueError):
            stream.reconfigure(errors="backslashreplace")  # type: ignore[union-attr]
    try:
        os.environ.update(folder_env(ROOT) if env is None else env)
        module = nitro_module("folder_env")
        if module is not None:
            module.native_safe(os.environ)  # a cache path NVIDIA's driver can read, for the final check
        os.chdir(ROOT)
        done = setup(args, releases=os.environ.get("NITRO_RELEASES") or RELEASES, person=interactive())
        write_record(ROOT, done.choices)
    except Exception as err:
        stop = stop_for(err)
        if stop.detail:
            detail(stop.detail)
        print(f"\nSETUP STOPPED: {stop}", flush=True)
        return 1
    make_shortcuts(ROOT, done)
    start = how_to_start(ROOT)
    step("open", opens_from(ROOT))
    if done.code == 0:
        print(f"\nNitroLearn is installed. To start: {start}.", flush=True)
        after_install(ROOT, args.no_launch, done, args.rlbot)
        return 0
    # The first words are how the setup wizard knows this from a setup that stopped.
    print(
        "\nNitroLearn is installed, but its final check found something to fix. In NitroLearn, press "
        f'"Check this PC" at the top: it says what, with the button that fixes it. To start: {start}.',
        flush=True,
    )
    after_install(ROOT, args.no_launch, done, args.rlbot)
    return CHECK_FAILED


if __name__ == "__main__":
    sys.exit(main())
