from __future__ import annotations

import json
import os
import re
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from nitro import __version__, cli
from nitro.cli import main
from nitro.typed import COMMAND


def test_version_flag(capsys: pytest.CaptureFixture[str]) -> None:
    with pytest.raises(SystemExit) as info:
        main(["--version"])
    assert info.value.code == 0
    assert __version__ in capsys.readouterr().out


MESHES = Path(os.environ.get("NITRO_TEST_MESHES", Path(__file__).parents[1] / "collision_meshes"))


@pytest.mark.skipif(not (MESHES / "soccar").is_dir(), reason=f"no collision meshes in {MESHES}")
def test_check_settings_accepts_a_valid_file(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    file = tmp_path / "bot.toml"
    file.write_text(f"[paths]\ncollision_meshes = {json.dumps(str(MESHES))}\n", encoding="utf-8")
    assert main(["check-settings", str(file)]) == 0
    assert "no problems found" in capsys.readouterr().out


def test_check_settings_reports_missing_meshes_as_doctor_does(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """A run cannot start without the arena meshes, so the check names the folder and how to fix it."""
    file = tmp_path / "bot.toml"
    file.write_text('[run]\nseed = 1\n[paths]\ncollision_meshes = "meshes"\n', encoding="utf-8")
    assert main(["check-settings", str(file)]) == 1
    out, err = capsys.readouterr()
    assert "no problems found" not in out and "Networks:" in out
    assert f"1 problem in {file}:" in err and "line 4, paths.collision_meshes:" in err
    assert f"{tmp_path / 'meshes'} does not exist" in err and f"hint: run {COMMAND} fetch-meshes" in err


def test_check_settings_explains_mistakes(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    file = tmp_path / "bot.toml"
    file.write_text('[paths]\ncollision_mesh = "meshes"\n', encoding="utf-8")
    assert main(["check-settings", str(file)]) == 1
    error = capsys.readouterr().err
    assert "line 2, paths.collision_mesh" in error
    assert "did you mean 'collision_meshes'?" in error


def test_doctor_reports_a_bad_settings_file(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    file = tmp_path / "bot.toml"
    file.write_text("[paths]\ncollision_meshes = 5\n", encoding="utf-8")
    assert main(["doctor", str(file)]) == 1
    assert "must be a folder or file path" in capsys.readouterr().err


def test_export_writes_a_bot_folder_from_the_newest_save(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    import torch

    from nitro.learner import Learner
    from nitro.model import ActorCritic
    from nitro.runs import RunFolder, fixed_settings

    settings = tmp_path / "bot.toml"
    settings.write_text('[run]\ndevice = "cpu"\n[model]\npolicy = [8]\nvalue = [8]\n', encoding="utf-8")
    runs = tmp_path / "runs"
    assert main(["export", "ghost", "--runs", str(runs), "--no-build"]) == 1
    assert "no run called 'ghost'" in capsys.readouterr().err

    folder = RunFolder.create(runs, "my-bot", settings)
    assert main(["export", "my-bot", "--runs", str(runs), "--no-build"]) == 1
    assert "no save yet" in capsys.readouterr().err

    config = folder.load_settings()
    model = ActorCritic(148, 90, config.model)
    state = {
        "learner": Learner(model, config.ppo, 0.99, torch.device("cpu"), fp16=False).state_dict(),
        "rng_cpu": torch.get_rng_state(),
        "rng_cuda": torch.empty(0, dtype=torch.uint8),
        "checkpoint": 1,
        "agent_steps": 500,
        "iterations": 1,
        "settings": fixed_settings(config),
    }
    folder.save_checkpoint(state, 500, keep=5, milestone_steps=0)
    out = tmp_path / "bots" / "my-bot"
    assert main(["export", "my-bot", "--runs", str(runs), "--out", str(out), "--no-build"]) == 0
    printed = capsys.readouterr().out
    assert "policy.nwt" in printed and "--no-build" in printed
    assert (out / "bot.toml").is_file() and (out / "policy.nwt").is_file()


def test_unknown_command_is_a_usage_error() -> None:
    with pytest.raises(SystemExit) as info:
        main(["fly"])
    assert info.value.code == 2


def test_a_run_the_games_stop_ends_with_the_resume_line(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    """The core stops the games during a run (e.g. the graphics card's physics): no traceback, the
    reason and how to go on from the last save, as for a TrainingProblem."""
    import logging
    import signal

    from nitro import _core, cli, training
    from nitro.runs import RunFolder

    class Stops:
        device_note = "cuda (FP32)"

        def __init__(self, *args: object, **kwargs: object) -> None:
            pass

        def run(self, stop: object, until_steps: int | None = None) -> None:
            raise _core.EnvError("the physics of group 1 failed: a game ran into a problem")

    settings = tmp_path / "bot.toml"
    settings.write_text('[run]\ndevice = "cpu"\n', encoding="utf-8")
    folder = RunFolder.create(tmp_path / "runs", "my-bot", settings)
    monkeypatch.setattr(training, "TrainingRun", Stops)
    logger = logging.getLogger("nitro")
    handlers, previous = list(logger.handlers), signal.getsignal(signal.SIGINT)
    try:
        assert cli._run_until_stopped(folder.load_settings(), folder, None, None, False) == 1
    finally:
        for handler in logger.handlers[len(handlers) :]:
            logger.removeHandler(handler)
            handler.close()
        signal.signal(signal.SIGINT, previous)
    err = capsys.readouterr().err
    assert "Training stopped: the physics of group 1 failed" in err
    resume = f'{COMMAND} resume my-bot --runs "{tmp_path / "runs"}"'
    assert f"No save yet. Fix it in the settings file it was started from ({settings.resolve()})" in err
    assert f"then start it again with: {resume}. It has no save yet, so it reads" in err, "a fresh run"
    assert "Training stopped: the physics of group 1" in folder.log.read_text(encoding="utf-8")
    # With a save, the line says to go on from it.
    (folder.checkpoints / f"{1000:012d}").mkdir(parents=True)
    (folder.checkpoints / f"{1000:012d}" / "state.pt").write_bytes(b"")
    try:
        assert cli._run_until_stopped(folder.load_settings(), folder, None, None, False) == 1
    finally:
        for handler in logger.handlers[len(handlers) :]:
            logger.removeHandler(handler)
            handler.close()
        signal.signal(signal.SIGINT, previous)
    assert f"To continue from the last save: {resume}" in capsys.readouterr().err


def test_a_file_that_cannot_be_written_stops_a_run_plainly(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    """A full disk (or another failed write) during a run: a plain message and how to go on, no traceback."""
    import errno
    import logging
    import signal
    import sys

    from nitro import cli, training
    from nitro.runs import RunFolder

    failure: list[OSError] = []

    class Fails:
        device_note = "cpu (FP32)"

        def __init__(self, *args: object, **kwargs: object) -> None:
            pass

        def run(self, stop: object, until_steps: int | None = None) -> None:
            raise failure[0]

    settings = tmp_path / "bot.toml"
    settings.write_text('[run]\ndevice = "cpu"\n', encoding="utf-8")
    folder = RunFolder.create(tmp_path / "runs", "my-bot", settings)
    monkeypatch.setattr(training, "TrainingRun", Fails)
    monkeypatch.setattr(logging, "raiseExceptions", logging.raiseExceptions)
    monkeypatch.setattr(sys, "stdout", sys.stdout)
    logger = logging.getLogger("nitro")
    handlers, previous = list(logger.handlers), signal.getsignal(signal.SIGINT)

    def stopped(error: OSError) -> str:
        failure[:] = [error]
        try:
            assert cli._run_until_stopped(folder.load_settings(), folder, None, None, False) == 1
        finally:
            for handler in logger.handlers[len(handlers) :]:
                logger.removeHandler(handler)
                handler.close()
            signal.signal(signal.SIGINT, previous)
        return capsys.readouterr().err

    resume = f'{COMMAND} resume my-bot --runs "{tmp_path / "runs"}"'
    err = stopped(OSError(errno.ENOSPC, "No space left on device"))
    assert f"Training stopped: the disk is full (the disk that holds {folder.root})." in err
    assert f"Nothing was saved yet; free some space on that disk, then start again with: {resume}" in err
    save = folder.checkpoints / f"{1000:012d}"
    save.mkdir(parents=True)
    (save / "state.pt").write_bytes(b"")
    err = stopped(PermissionError(errno.EACCES, "Permission denied", str(folder.report)))
    assert f"Training stopped: a file could not be written ({folder.report}): Permission denied." in err
    assert f"The last good save is at 1,000 agent steps ({save}); fix that, then start again with" in err
    assert "Traceback" not in err


def test_resume_goes_on_from_the_save_before_one_that_does_not_read(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    """A newest save cut short: a plain warning naming it, and the run goes on from the one before; with no
    save that reads, a plain message and no traceback."""
    from nitro import cli
    from nitro.runs import RunFolder, fixed_settings

    settings = tmp_path / "bot.toml"
    settings.write_text('[run]\ndevice = "cpu"\n', encoding="utf-8")
    runs = tmp_path / "runs"
    folder = RunFolder.create(runs, "my-bot", settings)
    fixed = fixed_settings(folder.load_settings())
    for steps in (300, 700):
        folder.save_checkpoint({"agent_steps": steps, "settings": fixed}, steps, keep=5, milestone_steps=0)
    newest = folder.checkpoints / f"{700:012d}" / "state.pt"
    newest.write_bytes(newest.read_bytes()[:100])
    resumed: list[Any] = []
    monkeypatch.setattr(cli, "_run", lambda config, folder, state, *rest, **more: resumed.append(state) or 0)
    assert main(["resume", "my-bot", "--runs", str(runs)]) == 0
    assert resumed[0]["agent_steps"] == 300
    err = capsys.readouterr().err
    assert f"WARNING: The save of 'my-bot' at 700 agent steps ({newest}) cannot be read" in err
    assert "It was left where it is; 'my-bot' goes on from the save before, at 300 agent steps." in err
    (folder.checkpoints / f"{300:012d}" / "state.pt").write_bytes(b"")
    assert main(["resume", "my-bot", "--runs", str(runs)]) == 1
    err = capsys.readouterr().err
    assert "2 saves of 'my-bot'" in err and "has no other save" in err and "Traceback" not in err


def test_a_run_started_by_the_dashboard_says_nothing_of_ctrl_c(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    """The dashboard's Console tab shows the run's output, where Ctrl+C means nothing: a run it started
    (NITRO_JOB set) leaves the Ctrl+C hints out; one started in a terminal keeps them."""
    import logging
    import signal
    import sys

    from nitro import cli, training
    from nitro.dashboard.jobs import JOB_TOKEN
    from nitro.runs import RunFolder

    class Stopped:
        device_note = "cpu (FP32)"
        agent_steps = 0
        exploiter_next = exploiter_scores = None  # exploiters off

        def __init__(self, *args: object, **kwargs: object) -> None:
            pass

        def run(self, stop: object, until_steps: int | None = None) -> None:
            signal.raise_signal(signal.SIGINT)  # Ctrl+C, or the dashboard's Stop

    settings = tmp_path / "bot.toml"
    settings.write_text('[run]\ndevice = "cpu"\n', encoding="utf-8")
    folder = RunFolder.create(tmp_path / "runs", "my-bot", settings)
    monkeypatch.setattr(training, "TrainingRun", Stopped)
    monkeypatch.setattr(logging, "raiseExceptions", logging.raiseExceptions)
    monkeypatch.setattr(sys, "stdout", sys.stdout)
    logger = logging.getLogger("nitro")
    handlers, previous = list(logger.handlers), signal.getsignal(signal.SIGINT)

    def output() -> str:
        try:
            assert cli._run_until_stopped(folder.load_settings(), folder, None, None, False) == 0
        finally:
            for handler in logger.handlers[len(handlers) :]:
                logger.removeHandler(handler)
                handler.close()
            signal.signal(signal.SIGINT, previous)
        return capsys.readouterr().out

    monkeypatch.delenv(JOB_TOKEN, raising=False)
    terminal = output()
    assert f"Training 'my-bot'. Progress: {folder.report} (open it in a browser). Ctrl+C stops." in terminal
    assert "Stopping after this iteration and saving. Press Ctrl+C again to quit at once" in terminal
    monkeypatch.setenv(JOB_TOKEN, "")  # as the dashboard's spawn sets it, a restart after Apply too
    dashboard = output()
    assert "Training 'my-bot'.\n" in dashboard and "Stopping after this iteration and saving.\n" in dashboard
    assert "Ctrl+C" not in dashboard


def test_a_trainer_started_again_after_apply_knows_it(monkeypatch: pytest.MonkeyPatch) -> None:
    """Only the trainer the one before it started after the dashboard's Apply is given that process to wait
    for: it says its changes as applied."""
    from nitro import cli
    from nitro.dashboard.jobs import AFTER_PID

    monkeypatch.delenv(AFTER_PID, raising=False)
    assert cli._wait_for_previous_trainer() is False
    monkeypatch.setenv(AFTER_PID, str(os.getpid()))
    assert cli._wait_for_previous_trainer(limit=0.0) is True
    assert AFTER_PID not in os.environ, "not passed on to what this trainer starts"


def test_new_makes_a_bot_without_starting_it(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    file = tmp_path / "bot.toml"
    file.write_text('[paths]\ncollision_meshes = "meshes"\n', encoding="utf-8")
    runs = tmp_path / "runs"
    assert main(["new", str(file), "--name", "fresh", "--runs", str(runs)]) == 0
    assert f"{COMMAND} resume fresh" in capsys.readouterr().out
    folder = runs / "fresh"
    assert (folder / "settings.toml").read_text(encoding="utf-8") == file.read_text(encoding="utf-8")
    assert (folder / "run.json").is_file() and not any((folder / "checkpoints").iterdir())
    assert main(["new", str(file), "--name", "fresh", "--runs", str(runs)]) == 1  # never over a bot
    assert "already exists" in capsys.readouterr().err


def test_new_refuses_a_settings_file_with_mistakes(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    file = tmp_path / "bot.toml"
    file.write_text('[paths]\ncollision_mesh = "meshes"\n', encoding="utf-8")
    assert main(["new", str(file), "--name", "fresh", "--runs", str(tmp_path / "runs")]) == 1
    assert "collision_mesh" in capsys.readouterr().err
    assert not (tmp_path / "runs" / "fresh").exists()


def test_training_output_survives_a_closed_pipe() -> None:
    """`nitro train | tee train.log` and Ctrl+C: tee is gone, and a print must not stop training mid-iteration
    (with several cards the others would wait for it)."""
    from nitro.cli import _Unbroken

    class Gone:
        def write(self, text: str) -> int:
            raise BrokenPipeError

        def flush(self) -> None:
            raise BrokenPipeError

    stream = _Unbroken(Gone())
    assert stream.write("Stopping after this iteration") == len("Stopping after this iteration")
    stream.flush()
    print("and later prints too", file=stream, flush=True)


def test_the_dashboard_without_a_window_toolkit_says_how_to_get_one(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    """Linux without Qt or GTK for Python: a plain message with the install hint, no traceback."""
    from webview.errors import WebViewException

    from nitro.dashboard import app

    def no_window(*args: object, **kwargs: object) -> int:
        raise WebViewException("You must have either QT or GTK with Python extensions installed")

    monkeypatch.setattr(app, "run", no_window)
    monkeypatch.setattr("sys.platform", "linux")
    assert main(["dashboard", "--runs", str(tmp_path / "runs")]) == 1
    err = capsys.readouterr().err
    assert "could not open its window" in err and "You must have either QT or GTK" in err
    assert 'pip install "pywebview[qt]"' in err


SMALL = '[run]\ndevice = "cpu"\n[model]\npolicy = [8]\nvalue = [8]\n[paths]\ncollision_meshes = "meshes"\n'


@pytest.fixture
def small(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """A settings file whose meshes folder is not there; commands run beside it."""
    monkeypatch.chdir(tmp_path)
    file = tmp_path / "small.toml"
    file.write_text(SMALL, encoding="utf-8")
    return file


@pytest.mark.parametrize("name", ["my bot", "bad:name?", "CON", "a/b", "..", ".hidden", "x" * 65])
def test_a_new_bot_needs_a_name_the_dashboard_opens(
    small: Path, name: str, capsys: pytest.CaptureFixture[str]
) -> None:
    """Every command that makes a bot says so before it does anything."""
    for command in (
        ["train", str(small), "--name", name],
        ["new", str(small), "--name", name],
        ["pretrain", str(small), "nothing.rlpr", "--name", name],
        ["surgery", "ghost", "--widen", "2", "--as", name],
    ):
        assert main(command) == 1, command
        assert "Nothing was made: " in capsys.readouterr().err, command
    assert [p.name for p in small.parent.iterdir()] == ["small.toml"]


def test_a_bot_already_named_with_a_space_gets_a_command_that_works() -> None:
    from nitro.runs import RunFolder, resume_command

    assert resume_command(RunFolder(Path("runs") / "my bot")) == f'{COMMAND} resume "my bot"'
    assert resume_command(RunFolder(Path("runs") / "my-bot")) == f"{COMMAND} resume my-bot"


def test_a_wrong_from_makes_nothing(small: Path, capsys: pytest.CaptureFixture[str]) -> None:
    assert main(["new", str(small), "--name", "racer"]) == 0
    assert main(["train", str(small), "--name", "z", "--from", "racr"]) == 1
    err = capsys.readouterr().err
    assert "Nothing was made. --from racr: there is no run or save called 'racr'" in err
    assert "Did you mean racer? Your bots: racer." in err
    assert main(["train", str(small), "--name", "z", "--from", "racer"]) == 1
    err = capsys.readouterr().err
    assert "'racer' has no save yet" in err and "Did you mean" not in err
    assert not (small.parent / "runs" / "z").exists()


@pytest.mark.skipif(not (MESHES / "soccar").is_dir(), reason=f"no collision meshes in {MESHES}")
def test_a_new_bot_that_cannot_start_from_its_source_is_told_what_helps(tmp_path: Path) -> None:
    """A source that is gone cannot be fixed in the settings file: --from is kept in run.json and wins over
    the file."""
    from nitro.runs import RunFolder

    def nitro(*command: str) -> subprocess.CompletedProcess[str]:
        # A process of its own: training takes over Ctrl+C and the console.
        return subprocess.run(
            [sys.executable, "-m", "nitro", *command], cwd=tmp_path, capture_output=True, text=True
        )

    def settings(name: str, size: int) -> None:
        (tmp_path / name).write_text(
            f'[run]\ndevice = "cpu"\n[paths]\ncollision_meshes = {json.dumps(str(MESHES))}\n'
            f"[env]\nnum_arenas = 8\nthreads = 2\n[model]\nshared = [{size}]\npolicy = [8]\nvalue = [8]\n"
            "[ppo]\nsteps_per_iteration = 320\nminibatches = 2\n",
            encoding="utf-8",
        )

    settings("small.toml", 16)
    made = nitro("train", "small.toml", "--name", "racer", "--steps", "320")
    assert made.returncode == 0, made.stderr
    # Made and stopped before its first save, then the bot it starts from is moved away.
    RunFolder.create(tmp_path / "runs", "z", tmp_path / "small.toml", {"run": "racer", "at": 0})
    away = (tmp_path / "runs" / "racer").rename(tmp_path / "away")
    gone = nitro("resume", "z")
    assert gone.returncode == 1 and "there is no run or save called 'racer'" in gone.stderr
    assert f"run {COMMAND} train again with the right --from" in gone.stderr
    assert "Fix it in the settings file" not in gone.stderr

    away.rename(tmp_path / "runs" / "racer")
    fixed = nitro("resume", "z", "--steps", "320")
    assert fixed.returncode == 0, fixed.stderr
    assert list((tmp_path / "runs" / "z" / "checkpoints").glob("*/state.pt"))


def test_missing_meshes_stop_a_new_run_before_it_is_made(
    small: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    assert main(["train", str(small), "--name", "nm"]) == 1
    err = capsys.readouterr().err
    assert err.startswith("Nothing was made. 1 problem in ")
    assert "line 7, paths.collision_meshes:" in err and "hint: " in err
    assert not (small.parent / "runs").exists()


def test_check_settings_reads_a_bots_own_copy_as_its_run_does(
    small: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """Relative paths in the copy mean what they meant beside the original file."""
    assert main(["new", str(small), "--name", "racer"]) == 0
    assert main(["check-settings", "runs/racer/settings.toml"]) == 1
    assert f"{small.parent / 'meshes'} does not exist" in capsys.readouterr().err


def test_resume_says_when_the_file_it_was_made_from_changed(
    small: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    """A bot with a save follows its own copy; editing the original does nothing, so resume says it."""
    import torch

    from nitro import cli
    from nitro.config.schema import PROJECT
    from nitro.runs import RunFolder

    folder = RunFolder.create(Path("runs"), "racer", small)
    save = folder.checkpoints / f"{1000:012d}"
    save.mkdir()
    torch.save({"agent_steps": 1000}, save / "state.pt")
    monkeypatch.setattr(RunFolder, "load_settings", lambda self, state=None, text=None: None)
    monkeypatch.setattr(cli, "_run", lambda *args, **more: 0)

    def resumed() -> str:
        assert main(["resume", "racer"]) == 0
        return capsys.readouterr().out

    assert "changed" not in resumed()
    small.write_text(SMALL + "[ppo]\npolicy_lr = 1e-4\n", encoding="utf-8")
    said = resumed()
    assert f"{small} changed, but this bot uses its own copy: {folder.settings}. Edit that one." in said
    assert folder.settings.read_text(encoding="utf-8") == SMALL, "the copy stays"
    folder.settings.write_text(small.read_text(encoding="utf-8"), encoding="utf-8")
    assert "changed" not in resumed(), "the same change was made in the copy"
    small.write_bytes("# für später\n".encode("cp1252") + small.read_bytes())
    assert f"{small} changed" in resumed(), "a file saved in another encoding never stops the resume"
    # A starter changes with updates of NitroLearn: that is no edit of the user's.
    info = json.loads(folder.info.read_text(encoding="utf-8"))
    info |= {"settings_dir": str(PROJECT / "configs" / "presets"), "settings_file": "1v1_starter.toml"}
    folder.info.write_text(json.dumps(info), encoding="utf-8")
    assert "changed" not in resumed()


def test_ctrl_c_ends_a_command_in_one_line(
    capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    from nitro import cli

    def pressed(*args: object) -> object:
        raise KeyboardInterrupt

    monkeypatch.setattr(cli, "run_checks", pressed)
    assert main(["doctor"]) == 130
    assert capsys.readouterr().err.strip() == "Stopped."


def test_a_mistyped_bot_or_file_names_the_right_one(small: Path, capsys: pytest.CaptureFixture[str]) -> None:
    assert main(["resume", "ghost"]) == 1
    assert "There are no bots there yet." in capsys.readouterr().err
    assert main(["new", str(small), "--name", "my-bot"]) == 0
    capsys.readouterr()
    where = f"in {(small.parent / 'runs').resolve()}. Did you mean my-bot? Your bots: my-bot."
    # Where My-Bot is the same folder (Windows), it is no mistake.
    other_case = "my-bo" if (small.parent / "runs" / "My-Bot").exists() else "My-Bot"
    for command in (
        ["resume", other_case], ["watch", "my-bo"], ["export", "runs/my-bot"], ["strength", "mybot"],
        ["skills", "my-bo"], ["gauntlet", "my-bo"], ["surgery", "my-bo", "--widen", "2"],
        ["pack", "my-bo"],
    ):  # fmt: skip
        assert main(command) == 1
        assert f"There is no run called '{command[1]}' {where}" in capsys.readouterr().err, command
    (small.parent / "my-settings").mkdir()
    (small.parent / "my-settings" / "flicks.toml").write_text(SMALL, encoding="utf-8")
    for command, hint in (
        (
            ["train", "my-bot"],
            f"hint: 'my-bot' is a bot you already have. To carry it on: {COMMAND} resume my-bot",
        ),
        (["new", "1v1"], "1v1_starter.toml?"),
        (["check-settings", "flick.toml"], f"hint: did you mean {Path('my-settings') / 'flicks.toml'}?"),
    ):
        assert main(command) == 1
        err = capsys.readouterr().err
        assert "the settings file does not exist" in err and hint in err, err
    assert main(["train", "qqqqqq"]) == 1
    assert "hint" not in capsys.readouterr().err


def test_nitro_alone_and_a_mistyped_command_say_what_to_type(capsys: pytest.CaptureFixture[str]) -> None:
    assert main([]) == 0
    out = capsys.readouterr().out
    for command in ("dashboard", "doctor", "new", "train", "resume", "watch", "export", "--help"):
        assert f"nitro {command}" in out
    for typed, said in (
        ("trian", "There is no command 'trian'. Did you mean train?"),
        ("qqqq", "There is no command 'qqqq'. nitro --help lists them all."),
    ):
        with pytest.raises(SystemExit) as info:
            main([typed])
        assert info.value.code == 2 and said in capsys.readouterr().err
    with pytest.raises(SystemExit):
        main(["--help"])
    out = capsys.readouterr().out
    assert not re.search(r"\bD\d{2,}", out), "the help has no internal codes"
    assert "rlgym-learn: a new bot with its rewards" in " ".join(out.split())


@pytest.mark.parametrize(
    "command",
    [
        ["train", "s.toml", "--steps", "-5"], ["new", "s.toml", "--steps", "0"],
        ["resume", "b", "--steps", "0"], ["eval", "b", "--games", "x"],
        ["watch", "b", "--seconds", "0"], ["watch", "b", "--seconds", "-3"],
        ["watch", "b", "--seconds", "nan"],
        ["watch", "b", "--fps", "0"], ["skills", "b", "--games", "0"], ["gauntlet", "b", "--games", "0"],
    ],
)  # fmt: skip
def test_numbers_that_make_no_sense_are_refused(
    command: list[str], capsys: pytest.CaptureFixture[str]
) -> None:
    with pytest.raises(SystemExit) as info:
        main(command)
    assert info.value.code == 2 and f"number above 0 (got {command[-1]})" in capsys.readouterr().err


def test_export_over_a_file_is_refused(small: Path, capsys: pytest.CaptureFixture[str]) -> None:
    assert main(["new", str(small), "--name", "my-bot"]) == 0
    assert main(["export", "my-bot", "--out", str(small)]) == 1
    assert f"{small} is a file: give a folder." in capsys.readouterr().err
    assert small.read_text(encoding="utf-8") == SMALL


def test_only_a_bot_that_trained_before_starts_again_from_the_beginning(tmp_path: Path) -> None:
    folder = SimpleNamespace(root=tmp_path, metrics=tmp_path / "metrics.csv")
    assert not cli._played(folder), "a new bot just starts"
    folder.metrics.write_text("iteration,steps\n", encoding="utf-8")
    assert not cli._played(folder), "stopped before its first round"
    folder.metrics.write_text("iteration,steps\n1,100\n", encoding="utf-8")
    assert cli._played(folder)


def test_a_long_match_says_now_and_then_how_far_it_is(capsys: pytest.CaptureFixture[str]) -> None:
    cli._still_playing()(3, 100)
    assert capsys.readouterr().out == "", "not in the first half minute"
    cli._still_playing(every=0.0)(3, 100)
    assert capsys.readouterr().out == "Still playing: 3 of 100 points are over.\n"
