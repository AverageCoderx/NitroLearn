"""Keeping Windows from its idle sleep while a bot trains, against a stand-in for kernel32 that records the
calls. The flags are those of Microsoft's documentation, written out here."""

from __future__ import annotations

import contextlib
import ctypes
import json
import logging
import sys
import threading
import time
from collections.abc import Callable, Iterator
from pathlib import Path
from typing import Any

import pytest

from nitro import awake, cli, winprocess
from nitro.dashboard import edits
from nitro.runs import RunFolder

KEEP = 0x80000001  # ES_CONTINUOUS | ES_SYSTEM_REQUIRED
RELEASE = 0x80000000  # ES_CONTINUOUS


class Call:
    """A library function: called through ctypes' argtypes, as a real one."""

    def __init__(self, run: Callable[..., int]) -> None:
        self.run = run
        self.argtypes: tuple[Any, ...] = ()
        self.restype: Any = ctypes.c_int

    def __call__(self, *args: Any) -> int:
        assert not self.argtypes or len(args) == len(self.argtypes)
        return self.run(*args)


class FakeWindows:
    def __init__(self, takes: bool = True, mains: int = 1) -> None:
        self.takes = takes
        self.mains = mains
        self.awake: list[tuple[int, str]] = []
        self.SetThreadExecutionState = Call(self._set_state)
        self.GetSystemPowerStatus = Call(self._power)

    def _set_state(self, flags: int) -> int:
        self.awake.append((flags, threading.current_thread().name))
        return RELEASE if self.takes else 0

    def _power(self, status: Any) -> int:
        assert ctypes.sizeof(status._obj) == 12
        status._obj.ACLineStatus = self.mains
        return 1


@pytest.fixture
def windows(monkeypatch: pytest.MonkeyPatch) -> FakeWindows:
    fake = FakeWindows()
    monkeypatch.setattr(sys, "platform", "win32")
    monkeypatch.setattr(winprocess, "_library", lambda name: fake)
    return fake


@pytest.fixture
def switch(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """The preferences of the dashboard that started this trainer, with the switch on."""
    prefs = tmp_path / "prefs.json"
    choose(prefs, True)
    monkeypatch.setenv(winprocess.AWAKE_PREFS, str(prefs))
    return prefs


def choose(prefs: Path, value: object) -> None:
    edits.save(prefs, json.dumps({"theme": "dark", awake.PREF: value}))


def until(happened: Callable[[], bool]) -> None:
    end = time.monotonic() + 10
    while not happened() and time.monotonic() < end:
        time.sleep(0.005)
    assert happened()


def test_nothing_is_asked_off_windows(monkeypatch: pytest.MonkeyPatch, switch: Path) -> None:
    def no_library(name: str) -> Any:
        raise AssertionError(name)

    monkeypatch.setattr(sys, "platform", "linux")
    monkeypatch.setattr(winprocess, "_library", no_library)
    with winprocess.while_training():
        pass


def test_nothing_is_asked_of_a_trainer_no_dashboard_started(windows: FakeWindows) -> None:
    with winprocess.while_training():
        pass
    assert not windows.awake


def test_a_refusal_never_stops_the_work(
    windows: FakeWindows, switch: Path, caplog: pytest.LogCaptureFixture
) -> None:
    windows.takes = False
    trained = False
    with winprocess.while_training():
        until(lambda: "Windows refused" in caplog.text)
        trained = True
    assert trained and [flags for flags, _ in windows.awake] == [KEEP]  # refused once, not asked again


def test_awake_on_mains_only_and_released_at_the_end(
    windows: FakeWindows, switch: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(winprocess, "_POWER_CHECK_SECONDS", 0.01)

    def flags() -> list[int]:
        return [state for state, _ in windows.awake]

    with winprocess.while_training():
        until(lambda: flags() == [KEEP])
        windows.mains = 0  # the charger is unplugged
        until(lambda: flags() == [KEEP, RELEASE])
        windows.mains = 1
        until(lambda: flags() == [KEEP, RELEASE, KEEP])
        time.sleep(0.05)
        assert len(windows.awake) == 3  # asked at a change only
    assert flags() == [KEEP, RELEASE, KEEP, RELEASE]
    # The request belongs to the thread that made it: one thread asks and releases.
    assert {name for _, name in windows.awake} == {"nitro-keep-awake"}
    assert "nitro-keep-awake" not in {thread.name for thread in threading.enumerate()}


@pytest.mark.parametrize("mains", [0, 255])  # on battery; unknown
def test_not_kept_awake_without_mains(windows: FakeWindows, switch: Path, mains: int) -> None:
    windows.mains = mains
    with winprocess.while_training():
        time.sleep(0.05)
    assert all(flags == RELEASE for flags, _ in windows.awake)


def test_released_when_training_fails(windows: FakeWindows, switch: Path) -> None:
    with pytest.raises(RuntimeError), winprocess.while_training():
        until(lambda: len(windows.awake) == 1)
        raise RuntimeError("stopped")
    assert [flags for flags, _ in windows.awake] == [KEEP, RELEASE]


def test_a_run_trains_inside_the_request(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """`nitro train` and `resume`: from after train.log opens until training ends."""
    (tmp_path / "bot.toml").write_text("[run]\nseed = 1\n", encoding="utf-8")
    folder = RunFolder.create(tmp_path / "runs", "bot", tmp_path / "bot.toml")
    said: list[object] = []

    @contextlib.contextmanager
    def recorded() -> Iterator[None]:
        said.append(folder.log.is_file())
        yield
        said.append("released")

    def trains(*given: object) -> int:
        said.append("trains")
        return 0

    monkeypatch.setattr(winprocess, "while_training", recorded)
    monkeypatch.setattr(cli, "_train_until_stopped", trains)
    monkeypatch.setattr(logging, "raiseExceptions", logging.raiseExceptions)
    logger = logging.getLogger("nitro")
    monkeypatch.setattr(logger, "handlers", list(logger.handlers))
    assert cli._run_until_stopped(folder.load_settings(), folder, None, None, False) == 0
    assert said == [True, "trains", "released"]
