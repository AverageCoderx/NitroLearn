"""Keeping Windows from its idle sleep while a bot trains, when the user switched that on in the dashboard's
App settings (nitro.awake). The request is about this process alone and ends with it; no setting of the PC
changes. On other systems nothing happens. A request Windows refuses is logged and training goes on."""

from __future__ import annotations

import contextlib
import ctypes
import logging
import os
import sys
import threading
from collections.abc import Iterator
from pathlib import Path
from typing import Any

log = logging.getLogger("nitro")

_ES_CONTINUOUS = 0x80000000
_ES_SYSTEM_REQUIRED = 0x00000001
_POWER_CHECK_SECONDS = 60.0
# The preferences file of the dashboard that started this trainer: its App settings hold the switch.
AWAKE_PREFS = "NITRO_AWAKE_PREFS"


class _PowerStatus(ctypes.Structure):
    """SYSTEM_POWER_STATUS."""

    _fields_ = (
        ("ACLineStatus", ctypes.c_uint8),
        ("BatteryFlag", ctypes.c_uint8),
        ("BatteryLifePercent", ctypes.c_uint8),
        ("SystemStatusFlag", ctypes.c_uint8),
        ("BatteryLifeTime", ctypes.c_uint32),
        ("BatteryFullLifeTime", ctypes.c_uint32),
    )


def _library(name: str) -> Any:
    return ctypes.WinDLL(name, use_last_error=True)  # type: ignore[attr-defined, unused-ignore]


def _on_mains(kernel32: Any) -> bool:
    status = _PowerStatus()
    return bool(kernel32.GetSystemPowerStatus(ctypes.byref(status))) and status.ACLineStatus == 1


def _stay_awake(done: threading.Event, prefs: Path) -> None:
    """Keeps the PC from going to sleep on its idle timer while it is on mains and the switch in `prefs` is
    on, until `done`. The request belongs to the thread that makes it, so this thread lives as long as the
    training."""
    from nitro import awake

    kernel32 = _library("kernel32")
    kernel32.SetThreadExecutionState.argtypes = (ctypes.c_uint32,)
    kernel32.SetThreadExecutionState.restype = ctypes.c_uint32
    held = False
    while True:
        wanted = awake.wanted(prefs)
        mains = wanted and _on_mains(kernel32)
        if mains != held:
            if not kernel32.SetThreadExecutionState(_ES_CONTINUOUS | (_ES_SYSTEM_REQUIRED if mains else 0)):
                log.warning("Windows refused App settings' choice: the PC may go to sleep while it trains.")
                return
            held = mains
            log.info(
                "The PC stays awake while this trains (App settings)."
                if mains
                else "Not on mains power: the PC may go to sleep as usual (App settings)."
                if wanted
                else "Switched off: the PC may go to sleep as usual (App settings)."
            )
        if done.wait(_POWER_CHECK_SECONDS):
            break
    kernel32.SetThreadExecutionState(_ES_CONTINUOUS)


@contextlib.contextmanager
def while_training() -> Iterator[None]:
    """Around a run's training: follows the dashboard's switch to stay awake until the end."""
    prefs = os.environ.get(AWAKE_PREFS)
    if sys.platform != "win32" or not prefs:
        yield
        return
    done = threading.Event()
    awake = threading.Thread(
        target=_stay_awake, args=(done, Path(prefs)), name="nitro-keep-awake", daemon=True
    )
    awake.start()
    try:
        yield
    finally:
        done.set()
        awake.join(timeout=5)
