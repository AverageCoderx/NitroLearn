"""The dashboard's stop.request is taken safely while it is still being written: on Windows the trainer's
delete fails while the dashboard has the file open (WinError 32), which used to end the trainer at its start
or silently end the thread that watches for Stop and Apply."""

from __future__ import annotations

import os
import time
from pathlib import Path

import pytest

from nitro.dashboard.bots import take_request


def test_a_request_is_read_and_removed(tmp_path: Path) -> None:
    request = tmp_path / "stop.request"
    assert take_request(request) is None
    request.write_text("apply\n", encoding="utf-8")
    assert take_request(request) == "apply"
    assert not request.exists()


def test_a_request_still_open_elsewhere_is_taken_next_time(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    request = tmp_path / "stop.request"
    request.write_text("stop\n", encoding="utf-8")
    unlink = Path.unlink

    def locked(self: Path, missing_ok: bool = False) -> None:
        raise PermissionError(32, "being used by another process")

    monkeypatch.setattr(Path, "unlink", locked)
    assert take_request(request) is None  # no error: asked again later
    assert request.exists()
    monkeypatch.setattr(Path, "unlink", unlink)
    assert take_request(request) == "stop"
    assert not request.exists()


def test_waiting_takes_it_once_the_writer_lets_go(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    request = tmp_path / "stop.request"
    request.write_text("stop\n", encoding="utf-8")
    unlink = Path.unlink
    tries = {"n": 0}

    def locked_twice(self: Path, missing_ok: bool = False) -> None:
        tries["n"] += 1
        if tries["n"] <= 2:
            raise PermissionError(32, "in use")
        unlink(self, missing_ok=missing_ok)

    monkeypatch.setattr(Path, "unlink", locked_twice)
    assert take_request(request, wait=2.0) == "stop"
    assert tries["n"] == 3


def test_an_empty_request_waits_while_new_and_is_a_stop_once_old(tmp_path: Path) -> None:
    request = tmp_path / "stop.request"
    request.write_text("", encoding="utf-8")
    assert take_request(request) is None and request.exists()  # being written
    old = time.time() - 60
    os.utime(request, (old, old))
    assert take_request(request) == "stop" and not request.exists()
