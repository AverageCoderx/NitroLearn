"""The dashboard's side of keeping this PC awake while a bot trains: whether to ask for it, and the user's
choice (App settings has the switch; off until chosen). The trainer does the keeping
(nitro.winprocess.while_training), so it goes on when the dashboard's window is closed. Windows only."""

from __future__ import annotations

import ctypes
import json
import sys
import uuid
from pathlib import Path
from typing import Any

from nitro import winprocess

PREF = "keep_awake"  # in the dashboard's preferences: True or False; missing until the user chose
ASKED = "keep_awake_asked"  # when the dashboard last asked, in seconds (set by the page)
ASK_AGAIN = 24 * 3600.0  # "Not now": asked again at a start this many seconds later at the soonest

_SLEEP_GROUP = uuid.UUID("238c9fa8-0aad-41ed-83f4-97be242c8f20")  # the power plan's "Sleep" part
_SLEEP_AFTER = uuid.UUID("29f6c1db-86da-48c5-9fdb-f2b67b1f44da")  # its "Sleep after", in seconds (0: never)


def available() -> bool:
    """Whether NitroLearn can keep this computer awake."""
    return sys.platform == "win32"


def sleeps_by_itself() -> bool | None:
    """Whether the active power plan puts this PC to sleep when nobody uses it while plugged in (on battery
    NitroLearn lets it sleep). None when that cannot be read."""
    if sys.platform != "win32":
        return None
    try:
        return _plan_sleeps()
    except (OSError, AttributeError):
        return None


def _plan_sleeps() -> bool | None:
    power, kernel = winprocess._library("powrprof"), winprocess._library("kernel32")
    group, after = (
        (ctypes.c_ubyte * 16).from_buffer_copy(guid.bytes_le) for guid in (_SLEEP_GROUP, _SLEEP_AFTER)
    )
    plan, seconds = ctypes.c_void_p(), ctypes.c_uint32()
    if power.PowerGetActiveScheme(None, ctypes.byref(plan)) != 0:
        return None
    try:
        failed = power.PowerReadACValueIndex(
            None, plan, ctypes.byref(group), ctypes.byref(after), ctypes.byref(seconds)
        )
        return None if failed else seconds.value != 0
    finally:
        kernel.LocalFree(plan)


def should_ask(prefs: dict[str, Any], now: float) -> bool:
    """Whether to ask at a start of training: not once the user chose, at most once a day, and only on a PC
    that would go to sleep by itself."""
    if PREF in prefs or not available():
        return False
    asked = prefs.get(ASKED)
    if isinstance(asked, int | float) and 0 <= now - asked < ASK_AGAIN:
        return False
    return sleeps_by_itself() is True


def wanted(prefs: Path) -> bool:
    """Whether the switch is on in this preferences file of a dashboard."""
    try:
        kept = json.loads(prefs.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return False
    return isinstance(kept, dict) and kept.get(PREF) is True
