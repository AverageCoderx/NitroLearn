"""`nitro paused` (nitro.paused): a command on a bot that trains, which saves and stops for it and carries on;
and the Tools that use it."""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path
from typing import Any

import pytest

from nitro import ending, paused
from nitro.dashboard import bots, jobs
from nitro.dashboard.api import Api
from nitro.runs import RunFolder
from test_dashboard import ROOT, make_bot

POPEN = subprocess.Popen


@pytest.fixture
def trainer(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Any:
    """A bot that "trains" until its stop is asked for, and what was started for it: `(folder, started,
    how)`; `how["ends"]` is how its training ends."""
    folder = make_bot(tmp_path / "runs", "one", saves=2)
    how: dict[str, Any] = {"ends": "stopped", "trains": True}
    started: list[list[str]] = []

    def running(asked: RunFolder) -> dict[str, Any] | None:
        request = asked.root / bots.STOP_REQUEST
        if how["trains"] and request.exists():
            request.unlink()
            how["trains"] = False
            ending.note(asked.root, how["ends"], "the card ran out of memory")
        return {"pid": 0, "started": 1.0} if how["trains"] else None

    monkeypatch.setattr(bots, "running", running)
    monkeypatch.setattr(jobs, "spawn", lambda args, *_, **__: started.append(args))
    monkeypatch.setattr(paused, "_LOOK", 0.01)
    return folder, started, how


def ran(monkeypatch: pytest.MonkeyPatch, code: str) -> None:
    """The command is this piece of Python."""
    monkeypatch.setattr(
        paused.subprocess, "Popen", lambda _, **more: POPEN([sys.executable, "-c", code], **more)
    )


def test_the_bot_carries_on_whether_the_command_works_or_not(
    trainer: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    folder, started, how = trainer
    for code in (0, 3):
        how["trains"] = True
        ran(monkeypatch, f"raise SystemExit({code})")
        assert paused.run(folder, ["skills", "one"]) == code
        assert started.pop()[:2] == ["resume", "one"] and not started


def test_the_bot_carries_on_when_the_command_cannot_start_or_a_mark_cannot_go(
    trainer: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    folder, started, how = trainer
    first = int(folder.complete_checkpoints()[0].name)

    def refused(*_: Any, **__: Any) -> None:
        raise OSError("no memory for another program")

    monkeypatch.setattr(paused.subprocess, "Popen", refused)
    with pytest.raises(OSError, match="no memory"):
        paused.run(folder, ["skills", "one"])
    assert started.pop()[:2] == ["resume", "one"]

    how["trains"] = True
    ran(monkeypatch, "raise SystemExit(0)")
    keep = RunFolder.keep_save

    def held_open(self: RunFolder, steps: int, words: str | None) -> None:
        if words is None:
            raise PermissionError(13, "in use")
        keep(self, steps, words)

    monkeypatch.setattr(RunFolder, "keep_save", held_open)
    assert paused.run(folder, ["eval", "one"], first) == 0
    assert started.pop()[:2] == ["resume", "one"]


def test_stop_ends_the_command_and_not_the_training(trainer: Any, monkeypatch: pytest.MonkeyPatch) -> None:
    folder, started, _ = trainer
    code = f"open({str(folder.root / paused.STOP)!r}, 'w').close(); import time; time.sleep(60)"
    ran(monkeypatch, code)
    assert paused.run(folder, ["skills", "one"]) == 1
    assert len(started) == 1 and not (folder.root / paused.STOP).exists()


def test_a_bot_a_problem_stopped_or_that_did_not_train_is_not_started(
    trainer: Any, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    folder, started, how = trainer
    ran(monkeypatch, "raise SystemExit(0)")
    how["ends"] = "problem"
    assert paused.run(folder, ["skills", "one"]) == 1 and started == []
    assert "ran out of memory" in capsys.readouterr().err
    assert paused.run(folder, ["skills", "one"]) == 1 and started == [], "it does not train any more"


def test_the_save_it_needs_is_held_only_meanwhile(trainer: Any, monkeypatch: pytest.MonkeyPatch) -> None:
    folder, _, how = trainer
    first = folder.complete_checkpoints()[0]
    mark = first / "kept"
    ran(monkeypatch, f"import os; raise SystemExit(0 if os.path.exists({str(mark)!r}) else 7)")
    assert paused.run(folder, ["eval", "one"], int(first.name)) == 0
    assert not mark.exists()
    folder.keep_save(int(first.name), "mine")
    how["trains"] = True
    assert paused.run(folder, ["eval", "one"], int(first.name)) == 0
    assert folder.kept_words(first) == "mine", "one the person keeps stays kept"
    how["trains"] = True
    assert paused.run(folder, ["eval", "one"], 77) == 1 and how["trains"], "gone: nothing was stopped for it"


def test_the_tools_offer_to_pause_a_bot_that_trains(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    runs = tmp_path / "runs"
    folder = make_bot(runs, "one", saves=3)
    oldest = int(folder.complete_checkpoints()[0].name)
    marker = {"pid": os.getpid(), "started": 1.0, "command": ["resume"]}
    (folder.root / bots.RUNNING).write_text(json.dumps(marker), encoding="utf-8")
    monkeypatch.setattr(bots, "_is_python", lambda pid: True)
    api = Api(ROOT, runs)
    started: list[list[str]] = []

    class Going:
        pid = os.getpid()

        def __init__(self, args: list[str]) -> None:
            self.args = args

        def poll(self) -> None:
            return None

        def terminate(self) -> None:
            raise AssertionError("that would leave the bot stopped")

    def spawn(args: list[str], *_: Any, **__: Any) -> Going:
        started.append(args)
        return Going(args)

    monkeypatch.setattr(jobs, "spawn", spawn)
    plan = api.tool_command("one", "eval", {})
    assert plan["pauses"] and not plan["blocked"]
    assert "training: stop it first" in api.tool_start("one", "eval", {})["error"], "never without being told"
    assert "training: stop it first" in api.tool_command("one", "surgery", {})["blocked"]
    assert api.tool_start("one", "eval", {"pause": True})["started"]
    (args,) = started
    assert args[0] == "paused" and args[args.index("--hold") + 1] == str(oldest)
    assert args[args.index("--vs-at") + 1] == str(oldest), "the oldest save now, not after the pause"
    assert api.bot_tools("one")["jobs"]["eval"]["paused"]
    assert api.tool_stop("one", "eval")["stopped"] and (folder.root / paused.STOP).is_file()


def test_several_bots_wait_for_one_command(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    one, two = make_bot(tmp_path / "runs", "one", saves=1), make_bot(tmp_path / "runs", "two", saves=1)
    trains, started = {"one", "two"}, []

    def running(asked: RunFolder) -> dict[str, Any] | None:
        if (asked.root / bots.STOP_REQUEST).exists():
            (asked.root / bots.STOP_REQUEST).unlink()
            trains.discard(asked.root.name)
        return {"pid": 0, "started": 1.0} if asked.root.name in trains else None

    monkeypatch.setattr(bots, "running", running)
    monkeypatch.setattr(jobs, "spawn", lambda args, *_, **__: started.append(args[1]))
    monkeypatch.setattr(paused, "_LOOK", 0.01)
    ran(monkeypatch, "pass")
    assert paused.run(one, ["ladder", "play"], also=[two]) == 0 and started == ["one", "two"]
    # The second one had ended meanwhile: the first carries on, nothing was run.
    started.clear()
    trains.add("one")
    ran(monkeypatch, "raise SystemExit(7)")
    assert paused.run(one, ["ladder", "play"], also=[two]) == 1 and started == ["one"]


def test_only_the_tools_own_lines_are_shown() -> None:
    from nitro.dashboard.tools import _tail

    training = "Next save in about 13 min\n"
    asked = f"{training}one {paused.SAVES}\nSaved. Press Carry on training on its page\n"
    assert _tail(training + "$ nitro x\n") == training.strip()
    assert _tail(asked) == f"one {paused.SAVES}"
    assert _tail(f"{asked}{paused.PAUSED}\nPlaying\n\n$ nitro resume one\nLoading\n") == "Playing"
