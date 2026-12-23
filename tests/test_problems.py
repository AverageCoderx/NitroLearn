"""What went wrong, in plain words (nitro.problems), and the buttons that put it right (dashboard.fixing)."""

from __future__ import annotations

import errno
import json
import subprocess
import sys
import urllib.error
import zipfile
from pathlib import Path
from typing import Any

import pytest

from nitro import cli, problems, update
from nitro.config.loader import ConfigError, ConfigIssue
from nitro.dashboard import bots, fixing, jobs
from nitro.dashboard.api import Api
from nitro.dashboard.safe import safe
from nitro.typed import COMMAND
from test_dashboard import TINY, make_bot, wait_for

TRACE = 'Traceback (most recent call last):\n  File "C:\\\\x\\\\cli.py", line 1, in main\n    f()\n'


def clean(problem: problems.Problem) -> None:
    assert problem.text and not problems.is_raw(problem.text), problem.text
    assert not problems.has_command(problem.text), problem.text


@pytest.mark.parametrize(
    ("raw", "words", "does"),
    [
        ("OSError: [Errno 28] No space left on device", "The disk is full", ""),
        ("torch.OutOfMemoryError: CUDA out of memory. Tried to allocate 2 GiB", "graphics card ran out", ""),
        ("MemoryError: Unable to allocate 4.00 GiB for an array", "The PC ran out of memory", ""),
        ("_core.EnvError: collision mesh folder /x does not exist", "arena files", "get_arena"),
        ("RuntimeError: Found no NVIDIA driver on your system.", "none can be used", "check_pc"),
        ("ImportError: DLL load failed while importing _core: not found", "A part of NitroLearn", "repair"),
        ("json.decoder.JSONDecodeError: Expecting value: line 1 column 1 (char 0)", "files is damaged", ""),
        (
            "RuntimeError: mat1 and mat2 shapes cannot be multiplied (4x8 and 9x2)",
            "fault in NitroL",
            "report",
        ),
        ("urllib.error.URLError: <urlopen error [Errno 11001] getaddrinfo failed>", "from the internet", ""),
        ("zipfile.BadZipFile: File name in directory differs", "This file is damaged", ""),
        ("PermissionError: [WinError 32] The process cannot access the file", "Close programs", "check_pc"),
    ],
)
def test_a_crash_is_told_in_plain_words(raw: str, words: str, does: str) -> None:
    found = problems.from_output(f"Playing 40 points\n{TRACE}{raw}\n", 1)
    clean(found)
    assert words in found.text and raw in found.details
    assert (does in [a["do"] for a in found.actions]) == bool(does)


def test_a_disk_that_filled_first_is_the_reason() -> None:
    text = (
        f"{TRACE}OSError: [Errno 28] No space left on device\n\nDuring handling of the above exception, "
        "another "
        f"exception occurred:\n\n{TRACE}KeyError: 'x'\n"
    )
    assert "disk is full" in problems.from_output(text, 1).text


def test_what_a_command_said_itself_is_kept_and_a_closed_one_is_told_apart() -> None:
    said = "Cannot pack one: it is training here: stop it first"
    assert problems.from_output(f"Reading\n{said}\n", problems.SAID).text == said
    for code in (-9, 1):
        closed = problems.from_output("Playing 4000 points each way: tiny as Blue...\n", code)
        assert closed.text == problems.CLOSED and "4000 points" in closed.details
    assert problems.from_output("", 1).text == problems.CLOSED


def test_commands_and_setting_paths_never_reach_the_window() -> None:
    said = "Learning may have stalled; look at it (nitro watch). Or lower ppo.policy_lr (ppo.value_lr)."
    words = problems.plain_words(said)
    assert "nitro" not in words and "ppo." not in words and "Learning may have stalled" in words
    assert (
        problems.without_commands("Done: 'x' is made. Continue with: .\\nitro resume x")
        == "Done: 'x' is made."
    )
    assert problems.plain_words(f"Get them with {COMMAND} fetch-meshes") == ""
    assert not problems.has_command('ends the game ("terminal")')


def test_the_buttons_name_their_bot_or_are_left_out() -> None:
    raw = "It could not start: runs/nope is not a folder (pretrain.replays)"
    found = problems.from_words(raw, "tiny")
    clean(found)
    assert "nope" in found.text and found.details == raw
    assert found.actions[0] == {
        "do": "open_setting",
        "path": "pretrain.replays",
        "label": "Choose a folder",
        "bot": "tiny",
    }
    assert [a["do"] for a in problems.from_words(raw).actions] == ["download_replays"]
    wanted = 'a.replay has not been converted yet: convert its folder first: "C:\\Demos"'
    convert = problems.from_output(wanted, problems.SAID, "tiny").actions
    assert convert == [{"do": "convert_folder", "folder": "C:\\Demos", "label": "Convert its folder"}]


def test_a_settings_mistake_names_the_setting_not_the_file() -> None:
    err = ConfigError(
        Path("/x/settings.toml"), [ConfigIssue("ppo.epochs", "must be at least 1, but is 0", 9)]
    )
    found = problems.from_error(err)
    clean(found)
    assert "settings.toml" not in found.text and "ppo.epochs" not in found.text and "at least 1" in found.text
    assert "line 9" in found.details


@pytest.mark.parametrize(
    "err",
    [
        TypeError("'NoneType' object is not subscriptable"),
        RuntimeError("Bad CRC-32 for file 'run/state.pt'"),
        zipfile.BadZipFile("Bad CRC-32 for file 'x'"),
        KeyError("x"),
        ValueError("invalid literal for int() with base 10: 'x'"),
        UnicodeDecodeError("utf-8", b"\xff", 0, 1, "invalid start byte"),
        IsADirectoryError(errno.EISDIR, "Is a directory", "/x/emptydir"),
        PermissionError(errno.EACCES, "Permission denied", "/root/x/y"),
        OSError(errno.EIO, "Input/output error", "/x/a.bin"),
        urllib.error.URLError("timed out"),
        Exception(),
    ],
)
def test_no_call_of_the_window_ever_crashes_or_talks_python(err: Exception) -> None:
    @safe
    def fails() -> None:
        raise err

    answer = fails()
    clean(problems.Problem(answer["error"]))
    assert answer["details"] and problems.newest() is not None


def test_a_sentence_of_our_own_stays_as_it_is() -> None:
    assert problems.from_error(ValueError("there is no bot called ghost")).view() == {
        "error": "there is no bot called ghost"
    }


def test_a_mistake_in_a_setting_is_not_taken_for_its_failure(tmp_path: Path) -> None:
    listed = "1 problem in C:\\x\\tiny.toml:\n  - line 3, opponents.bot: must be a folder's name"
    found = problems.from_output(listed, problems.SAID, "tiny")
    clean(found)
    assert "a mistake" in found.text and "last_settings" in [a["do"] for a in found.actions]


def test_a_call_about_a_bot_names_it_on_its_buttons(tmp_path: Path) -> None:
    make_bot(tmp_path, "one", TINY, saves=1)
    file = tmp_path / "one" / "settings.toml"
    file.write_bytes("# caf\xe9\n".encode("cp1252"))
    told = Api(tmp_path, tmp_path).rewards("one")
    assert told["actions"] == [{"do": "repair_settings", "label": "Repair the file", "bot": "one"}]
    file.unlink()
    told = Api(tmp_path, tmp_path).tool_start("one", "eval")
    assert "settings file is missing" in told["error"] and told["actions"][0]["bot"] == "one"


def test_a_sentence_said_after_a_crash_is_the_one_shown() -> None:
    said = "The replays do not fit this bot's game size. Pick others."
    crash = f"{TRACE}ValueError: {said}\n\n{said}\n"
    found = problems.from_output(crash, problems.SAID)
    assert found.text == said and "Traceback" in found.details
    assert problems.from_output(crash, 1).text == problems.FAULT, "only when the command ended by saying it"


def test_a_missing_bot_program_is_repaired_not_built_by_hand() -> None:
    raw = "The bot program is missing: cargo build failed:\nerror[E0433]: failed to resolve"
    found = problems.from_output(raw, problems.SAID, "tiny")
    clean(found)
    assert [a["do"] for a in found.actions] == ["repair"] and "E0433" in found.details


def test_a_command_from_the_window_ends_with_the_sentence(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    def breaks(args: Any) -> int:
        print(f"Next: {COMMAND} resume x")
        raise RuntimeError("mat1 and mat2 shapes cannot be multiplied")

    monkeypatch.setattr(cli, "_strength", breaks)
    monkeypatch.setenv(jobs.JOB_TOKEN, "")
    assert cli.main(["strength", "x"]) == 1
    out, err = capsys.readouterr()
    assert COMMAND not in out and "Traceback" in err and err.strip().endswith(problems.FAULT)
    monkeypatch.delenv(jobs.JOB_TOKEN)
    with pytest.raises(RuntimeError):  # in a terminal it stays as it was
        cli.main(["strength", "x"])


def test_the_exit_code_says_that_the_reason_was_given(tmp_path: Path) -> None:
    args = ["strength", "ghost", "--runs", str(tmp_path)]
    process = jobs.spawn(args, tmp_path / "ghost", tmp_path, "t")
    assert process.wait(120) == problems.SAID
    job = jobs.Job("ghost", "x", args, tmp_path / "ghost" / jobs.CONSOLE, process)
    found = jobs.ending(job)
    clean(found)
    assert "ghost" in found.text


# ---------- the buttons ----------
def test_a_settings_file_in_another_encoding_is_repaired(tmp_path: Path) -> None:
    folder = make_bot(tmp_path / "runs", "ansi", "# caf\xe9\n" + TINY)
    api = Api(tmp_path, tmp_path / "runs")
    for encoding in ("cp1252", "utf-16"):
        text = "# caf\xe9\n" + TINY
        folder.settings.write_bytes(text.encode(encoding))
        shown = api.bot("ansi")
        assert [a["do"] for a in shown["problem_actions"]] == ["repair_settings"], shown["problem"]
        clean(problems.Problem(shown["problem"]))
        assert api.repair_settings("ansi") == {"repaired": True}
        assert folder.settings.read_text(encoding="utf-8") == text and not api.bot("ansi")["problem"]
    assert len(list(folder.root.glob("settings-before-*.toml"))) >= 1
    folder.settings.write_bytes(b"\0\1\2")
    assert "damaged" in api.repair_settings("ansi")["error"]


def test_the_settings_of_the_last_save_come_back(tmp_path: Path) -> None:
    import torch

    from nitro.runs import all_settings, fixed_settings

    text = TINY + '\n[[rewards]]\nname = "touch_ball"\nweight = 2.5\n'
    folder = make_bot(tmp_path / "runs", "one", text)
    config = folder.load_settings()
    save = folder.checkpoints / f"{1000:012d}"
    save.mkdir(parents=True)
    state = {
        "agent_steps": 1000,
        "settings": fixed_settings(config),
        "all_settings": all_settings(config, folder.root),
    }
    torch.save(state, save / "state.pt")
    api = Api(tmp_path, tmp_path / "runs")
    folder.settings.write_text("[ppo\nepochs = ", encoding="utf-8")
    shown = api.bot("one")
    assert "last_settings" in [a["do"] for a in shown["problem_actions"]] and shown["problem_details"]
    assert api.last_settings("one") == {"restored": True, "from": "its save at 1,000 steps"}
    assert all_settings(folder.load_settings(), folder.root) == state["all_settings"]
    # A setting that is fixed once there is a save goes back to what the save has.
    written = folder.settings.read_text(encoding="utf-8")
    from nitro.dashboard import edits

    folder.settings.write_text(edits.written(written, {"model.policy": [48]}), encoding="utf-8")
    assert api.put_back("one")["restored"] and folder.load_settings().model.policy == config.model.policy
    assert "Nothing to put back" in api.put_back("one")["error"]
    # Its save reads, so it is never set aside.
    assert "can still be read" in api.set_aside_saves("one")["error"] and save.is_dir()


def test_only_damaged_saves_are_set_aside_and_they_are_kept(tmp_path: Path) -> None:
    folder = make_bot(tmp_path / "runs", "one", saves=2)  # empty files
    api = Api(tmp_path, tmp_path / "runs")
    kept = api.set_aside_saves("one")["kept"]
    assert len(list((folder.root / kept).iterdir())) == 2 and not folder.complete_checkpoints()
    assert "no saves" in api.set_aside_saves("one")["error"]


def test_locked_saves_are_never_called_damaged(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Advice to start again would cost someone their training."""
    from nitro.runs import RunFolder, UnreadableSave

    folder = make_bot(tmp_path / "runs", "one", saves=2)

    def locked(self: Any, path: Path) -> Any:
        raise PermissionError(errno.EACCES, "Permission denied", str(path))

    monkeypatch.setattr(RunFolder, "_load", locked)
    with pytest.raises(UnreadableSave) as caught:
        folder.load_latest()
    assert caught.value.locked and "not damaged" in caught.value.in_window
    found = problems.from_words(caught.value.in_window, "one")
    assert "aside" not in found.text and [a["do"] for a in found.actions] == ["carry_on"]


def test_the_arena_button_runs_the_download(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    api = Api(tmp_path, tmp_path / "runs")
    assert api.arena_state() == {"state": "none"}
    started: list[list[str]] = []

    def start(bot: str, kind: str, args: list[str], folder: Path) -> jobs.Job:
        started.append(args)
        code = "import sys; print('Fetching the meshes failed: it is offline'); sys.exit(3)"
        with (folder / jobs.CONSOLE).open("wb") as out:
            process = subprocess.Popen([sys.executable, "-c", code], stdout=out)
        job = jobs.Job(bot, kind, args, folder / jobs.CONSOLE, process)
        api._jobs._jobs[(bot, kind)] = job
        return job

    monkeypatch.setattr(api._jobs, "start", start)
    assert api.get_arena_files() == {"started": True}
    assert started == [["fetch-meshes", "--dest", str(tmp_path / "collision_meshes")]]
    wait_for(lambda: api.arena_state()["state"] == "failed", 30, "the job to end")
    assert api.arena_state()["why"]


def test_repair_closes_the_window_and_runs_the_installer(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    class Window:
        closed = 0

        def destroy(self) -> None:
            self.closed += 1

    (tmp_path / "runs").mkdir()
    api = Api(tmp_path, tmp_path / "runs")
    assert "install it again" in api.repair()["error"], "no window: it says what to do"
    ran: list[list[str]] = []
    monkeypatch.setattr(update, "start_detached", lambda command, cwd, console: ran.append(list(command)))
    monkeypatch.setattr(fixing.sys, "argv", ["nitro", "dashboard"])
    api._window = window = Window()
    monkeypatch.setattr(api, "_update_busy", lambda: "one is training: stop it before updating.")
    assert "stop it first" in api.repair()["error"] and not ran
    monkeypatch.setattr(api, "_update_busy", lambda: "")
    monkeypatch.setattr(update, "developer_install", lambda: False)
    monkeypatch.setattr(fixing, "CLOSE_SECONDS", 0.0)
    assert api.repair("rust") == {"closing": True}
    wait_for(lambda: window.closed == 1, 10, "the window to close")
    assert "install." in " ".join(ran[0]) and "rust" in " ".join(ran[0]) and "dashboard" in " ".join(ran[0])


def test_a_new_bot_that_could_not_be_made_leaves_its_name_free(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from nitro.dashboard import edits
    from test_dashboard import ROOT

    api = Api(ROOT, tmp_path / "runs")

    def full(*_: Any) -> None:
        raise OSError(errno.ENOSPC, "No space left on device")

    with monkeypatch.context() as patch:
        patch.setattr(edits, "save", full)
        assert "disk is full" in api.create_bot("new1", "1v1_starter", {})["error"]
    assert not (tmp_path / "runs" / "new1").exists()
    assert api.create_bot("new1", "1v1_starter", {})["made"] == "new1"


def test_a_start_without_the_arena_files_says_so_with_its_button(tmp_path: Path) -> None:
    make_bot(
        tmp_path / "runs", "one", TINY.split("[paths]")[0] + '\n[paths]\ncollision_meshes = "/nowhere"\n'
    )
    answer = Api(tmp_path, tmp_path / "runs").start("one")
    assert "arena files" in answer["error"] and answer["actions"][0]["do"] == "get_arena"


def test_the_report_carries_the_technical_text(tmp_path: Path) -> None:
    from nitro.dashboard import helping

    problems.keep(problems.from_error(TypeError("'NoneType' object is not subscriptable")))
    text = helping.report(tmp_path, tmp_path / "runs", None, None)
    assert "not subscriptable" in text and problems.FAULT in text


def test_the_last_ending_is_told_plainly_with_its_details(tmp_path: Path) -> None:
    from nitro import ending

    folder = make_bot(tmp_path / "runs", "one", saves=1)
    ending.note(folder.root, "problem", ending.unexpected(RuntimeError("something odd")))
    told = bots.summary(folder)["ended"]
    clean(problems.Problem(told["why"]))
    assert "something odd" in told["details"] and json.dumps(told)


def test_the_download_cards_own_words_stay_and_a_damaged_conversion_is_no_missing_part() -> None:
    from nitro.replay_dataset import CONVERTED_NOT_YET, NOT_YET, DatasetError

    for text in (CONVERTED_NOT_YET, NOT_YET):
        assert problems.from_error(DatasetError(text)).text.rstrip(".") == text.rstrip(".")
    wrong_size = "a nitro-replicar file of the wrong size (cut off?)"
    for raw in ("not a nitro-replicar file of version 1", wrong_size):
        found = problems.from_error(ValueError(raw))
        clean(found)
        assert "is damaged" in found.text and [a["do"] for a in found.actions] == ["download_replays"]


def test_warnings_in_the_window_name_settings_as_the_settings_tab_does(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from nitro import training

    raw = ["The value loss jumped to 9. If it keeps happening, lower ppo.value_lr."]
    monkeypatch.setattr(training, "in_window", lambda: False)
    assert training.shown_warnings(raw) == raw
    monkeypatch.setattr(training, "in_window", lambda: True)
    assert "ppo.value_lr" not in training.shown_warnings(raw)[0]
    assert "earning rate" in training.shown_warnings(raw)[0]
