"""What this PC is doing right now, for a bot that trains on it: on its battery or not, and how much of the
processor and the graphics card other programs use. It only reads; what the system does not say is None."""

from __future__ import annotations

import ctypes
import subprocess
import sys
import time
from collections.abc import Callable
from contextlib import suppress
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from nitro import nvidia_smi

SUPPLIES = Path("/sys/class/power_supply")  # Linux
STAT = Path("/proc/stat")  # Linux


@dataclass(frozen=True)
class Power:
    laptop: bool | None = None  # it has a battery
    on_battery: bool | None = None
    percent: int | None = None  # what the battery holds
    saver: bool | None = None  # Windows' battery saver


def power(kernel32: Any = None, supplies: Path = SUPPLIES) -> Power:
    if kernel32 is not None or sys.platform == "win32":
        with suppress(OSError, AttributeError):
            return _windows_power(kernel32 or ctypes.windll.kernel32)  # type: ignore[attr-defined, unused-ignore]
        return Power()
    if sys.platform == "linux":
        with suppress(OSError):
            return _linux_power(supplies)
    return Power()


def _windows_power(kernel32: Any) -> Power:
    from nitro.winprocess import _PowerStatus

    status = _PowerStatus()
    if not kernel32.GetSystemPowerStatus(ctypes.byref(status)):
        return Power()
    flag = status.BatteryFlag  # 128: no battery; 255: unknown
    laptop = None if flag == 255 else not flag & 128
    known = status.ACLineStatus in (0, 1)
    percent = status.BatteryLifePercent
    return Power(
        laptop,
        status.ACLineStatus == 0 if known else None,
        percent if laptop and percent <= 100 else None,
        status.SystemStatusFlag == 1,
    )


def _linux_power(supplies: Path) -> Power:
    if not supplies.is_dir():
        return Power()
    mains: list[bool] = []
    percent, laptop = None, False
    for one in sorted(supplies.iterdir()):
        kind = _word(one / "type")
        if kind == "Battery" and _word(one / "scope") != "Device":  # a mouse's battery is one too
            laptop = True
            with suppress(ValueError):
                percent = int(_word(one / "capacity"))
        elif kind in ("Mains", "USB") and (online := _word(one / "online")):
            mains.append(online != "0")
    return Power(laptop, laptop and bool(mains) and not any(mains), percent)


def _word(file: Path) -> str:
    try:
        return file.read_text(encoding="utf-8", errors="replace").strip()
    except OSError:
        return ""


def _processor_times(kernel32: Any = None) -> tuple[float, float] | None:
    """(idle, all) time of the processor since the PC started, in one unit."""
    if kernel32 is not None or sys.platform == "win32":
        idle, kernel, user = (ctypes.c_ulonglong() for _ in range(3))  # a FILETIME: 64 bits, low half first
        library = kernel32 or ctypes.windll.kernel32  # type: ignore[attr-defined, unused-ignore]
        if not library.GetSystemTimes(ctypes.byref(idle), ctypes.byref(kernel), ctypes.byref(user)):
            return None
        return float(idle.value), float(kernel.value + user.value)  # the kernel's time holds the idle one
    if sys.platform != "linux":
        return None
    times = [float(word) for word in STAT.read_text(encoding="ascii").split("\n", 1)[0].split()[1:9]]
    return times[3] + times[4], sum(times)


def processor_busy(
    seconds: float = 1.0,
    times: Callable[[], tuple[float, float] | None] = _processor_times,
    wait: Callable[[float], None] = time.sleep,
) -> float | None:
    """The share of the whole processor (0 to 1) every program together uses while this one only waits."""
    try:
        before = times()
        wait(seconds)
        after = times()
    except (OSError, ValueError, IndexError, AttributeError):
        return None
    if before is None or after is None or after[1] <= before[1]:
        return None
    return min(1.0, max(0.0, 1.0 - (after[0] - before[0]) / (after[1] - before[1])))


@dataclass(frozen=True)
class Card:
    """What every program together uses of one graphics card."""

    name: str = ""
    busy: float | None = None  # the share of the last second some program used it
    used: float | None = None  # bytes in use, by every program
    total: float | None = None


QUERY = "--query-gpu=name,utilization.gpu,memory.used,memory.total"


def read_cards(printed: str) -> list[Card]:
    """The lines of `nvidia-smi QUERY --format=csv,noheader,nounits` (percent and MiB) as cards."""

    def number(text: str, times: float) -> float | None:
        try:
            return float(text) * times
        except ValueError:  # "[N/A]": this card does not say
            return None

    cards = []
    for line in printed.splitlines():
        cells = [cell.strip() for cell in line.split(",")]
        if len(cells) == 4:
            name, busy, used, total = cells
            cards.append(Card(name, number(busy, 0.01), number(used, 2.0**20), number(total, 2.0**20)))
    return cards


def cards() -> list[Card]:
    """The NVIDIA cards as their driver's own program tells it; none when it does not answer."""
    smi = nvidia_smi.find()
    if smi is None:
        return []
    try:
        done = subprocess.run(
            [smi, QUERY, "--format=csv,noheader,nounits"],
            capture_output=True, text=True, errors="replace", timeout=10, check=False,
            stdin=subprocess.DEVNULL, creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
        )  # fmt: skip
    except (OSError, subprocess.SubprocessError):
        return []
    return read_cards(done.stdout) if done.returncode == 0 else []


def card(name: str, among: list[Card] | None = None) -> Card:
    """The card called `name` (PyTorch's word for the one it trains on), else the first."""
    found = cards() if among is None else among
    return next((c for c in found if c.name == name), found[0] if found else Card())
