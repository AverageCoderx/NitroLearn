"""Why a bot's training stopped: the file the trainer leaves, and what the bot's page says of it."""

from __future__ import annotations

import errno
import json
import logging
import os
import shutil
import signal
import subprocess
import sys
import threading
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest
import torch

from browser import open_bot, open_chromium, playwright_or_skip
from nitro import _core, cli, ending, exploiters, problems
from nitro.dashboard import bots, jobs
from nitro.dashboard.api import Api
from nitro.health import TrainingProblem
from nitro.runs import RunFolder
from nitro.typed import COMMAND
from test_dashboard import NEEDS_MESHES, ROOT, TINY, make_bot, wait_for
from test_dashboard_look import opened


def _train(
    folder: RunFolder, monkeypatch: pytest.MonkeyPatch, does: Callable[[threading.Event], None]
) -> int:
    """`nitro resume`'s own ending code around a training that only `does` this."""

    def train(config: Any, folder: Any, state: Any, stop: threading.Event, *rest: Any, **kwargs: Any) -> None:
        says = json.loads((folder.root / bots.RUNNING).read_text(encoding="utf-8"))
        assert says["pid"] == os.getpid() and ending.read(folder.root) is None, "an older ending is gone"
        does(stop)

    monkeypatch.setattr(exploiters, "train", train)
    monkeypatch.setattr(sys, "stdout", sys.stdout)
    logger = logging.getLogger("nitro")
    handlers, previous = list(logger.handlers), signal.getsignal(signal.SIGINT)
    try:
        return cli._run(folder.load_settings(), folder, None, None, False)
    finally:
        for handler in logger.handlers[len(handlers) :]:
            logger.removeHandler(handler)
            handler.close()
        signal.signal(signal.SIGINT, previous)


def _raise(err: BaseException) -> Callable[[threading.Event], None]:
    def does(stop: threading.Event) -> None:
        raise err

    return does


@pytest.mark.parametrize(
    ("does", "how", "why"),
    [
        (lambda stop: stop.set(), "stopped", ""),
        (lambda stop: None, "finished", ""),
        (_raise(KeyboardInterrupt()), "stopped", "without saving"),
        (_raise(TrainingProblem("Training problem: the losses are NaN.")), "problem", "the losses are NaN"),
        (_raise(_core.EnvError("the games stopped")), "problem", "the games stopped"),
        (_raise(OSError(errno.ENOSPC, "No space left")), "problem", "the disk is full"),
    ],
)
def test_the_trainer_notes_how_it_ended(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, does: Any, how: str, why: str
) -> None:
    folder = make_bot(tmp_path / "runs", "one", saves=2)
    ending.note(folder.root, "problem", "an older one")
    before = time.time()
    _train(folder, monkeypatch, does)
    said = bots.summary(folder)["ended"]
    assert (
        said["how"] == how
        and why in said["why"] + said.get("details", "")
        and before <= said["at"] <= time.time()
    )
    assert said["save"] == 2000 and said["saved"], "the save it carries on from"
    assert not (folder.root / bots.RUNNING).exists()


def test_an_ending_older_than_training_since_is_not_told(tmp_path: Path) -> None:
    """An older NitroLearn trains on without writing or removing the file."""
    folder = make_bot(tmp_path / "runs", "one", saves=2)
    ending.note(folder.root, "problem", "the disk was full")
    assert bots.summary(folder)["ended"]["how"] == "problem"
    state, later = folder.complete_checkpoints()[-1] / "state.pt", time.time() + 600
    os.utime(state, (later, later))
    assert bots.summary(folder)["ended"] is None


def test_an_error_nothing_expected_is_noted_and_still_raised(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    folder = make_bot(tmp_path / "runs", "one")
    with pytest.raises(RuntimeError, match="odd"):
        _train(folder, monkeypatch, _raise(RuntimeError("something odd")))
    said = bots.summary(folder)["ended"]
    assert said["how"] == "problem" and said["why"] == problems.FAULT_TRAINING
    assert said["details"].endswith("RuntimeError: something odd") and "Traceback" in said["details"]
    assert said["save"] is None
    assert "ran out of memory" in ending.unexpected(MemoryError())


def test_a_full_graphics_card_says_what_to_do(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    folder = make_bot(tmp_path / "runs", "one")
    games = folder.load_settings().env.num_arenas
    full = _raise(torch.cuda.OutOfMemoryError("CUDA out of memory. Tried to allocate 512.00 MiB"))
    assert _train(folder, monkeypatch, full) == 1
    err = capsys.readouterr().err
    assert "Training stopped: the graphics card ran out of memory. Close games and browsers" in err
    assert f"start again with: {COMMAND} resume one" in err and "Nothing was saved yet." in err
    assert "Traceback" not in err and "Tried to allocate" in folder.log.read_text(encoding="utf-8")
    make_save(folder)
    monkeypatch.setenv(jobs.JOB_TOKEN, "token")  # started from the window
    assert _train(folder, monkeypatch, full) == 1
    said = bots.summary(folder)["ended"]
    assert said["how"] == "problem"
    assert said["why"] == (
        "the graphics card ran out of memory. Close games and browsers, or lower Games played at once (now "
        f"{games:,}) in its settings, then press Carry on training on its page. Its last save is safe."
    )


@pytest.mark.parametrize(
    ("err", "words"),
    [
        (OSError(errno.ENOSPC, "No space left"), "Free some space on the disk your bots are on, then press"),
        (_core.EnvError("no .cmf files in C:/x; the folder must contain a 'soccar'"), "The arena files"),
        (TrainingProblem("the losses are NaN."), "The learning went wrong"),
    ],
)
def test_the_window_gets_no_commands_or_paths(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    err: Exception,
    words: str,
) -> None:
    folder = make_bot(tmp_path / "runs", "one")
    monkeypatch.setenv(jobs.JOB_TOKEN, "token")
    for start in ("Start training", "Carry on training"):
        _train(folder, monkeypatch, _raise(err))
        said = capsys.readouterr().err
        assert words in said and words in bots.summary(folder)["ended"]["why"]
        assert COMMAND not in said and str(tmp_path) not in said and ".cmf" not in said, said
        assert start in said or ("arena files" in said and start == "Start training"), said
        make_save(folder)


def test_the_message_names_its_real_button(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    folder = make_bot(tmp_path / "runs", "one", TINY + "\n[pretrain]\nenabled = true\n")
    monkeypatch.setenv(jobs.JOB_TOKEN, "token")
    said = cli._card_full(folder.load_settings(), folder, copying=True)
    assert "then press Copy replays on its page." in said

    def fails(_: RunFolder) -> dict[str, Any]:
        raise TypeError

    monkeypatch.setattr(bots, "summary", fails)
    assert "then start it again on its page." in cli._card_full(folder.load_settings(), folder, copying=True)


def make_save(folder: RunFolder) -> None:
    save = folder.checkpoints / f"{1000:012d}"
    save.mkdir(exist_ok=True)
    (save / "state.pt").write_bytes(b"")


def test_a_start_that_ends_before_training_is_noted_too(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    folder = make_bot(tmp_path / "runs", "one", saves=2)  # empty files: no save that reads
    monkeypatch.setenv(jobs.JOB_TOKEN, "token")
    command = ["resume", "one", "--runs", str(tmp_path / "runs")]
    assert cli.main(command) == 1
    ended = bots.summary(folder)["ended"]
    why = ended["why"]
    assert ended["unreadable"], "the page does not offer to carry on from a save that cannot be read"
    assert why.startswith("None of its 2 saves can be read.") and "then press Start training" in why
    said = capsys.readouterr().err
    assert why in said and COMMAND not in said
    monkeypatch.delenv(jobs.JOB_TOKEN)
    assert cli.main(command) == 1
    assert f"then run: {COMMAND} resume one" in capsys.readouterr().err, "a terminal still gets the command"


def test_apply_reads_as_an_apply(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    folder = make_bot(tmp_path / "runs", "one", saves=1)
    monkeypatch.setattr("nitro.dashboard.jobs.spawn", lambda *a, **k: None)

    def apply(stop: threading.Event) -> None:
        (folder.root / bots.STOP_REQUEST).write_text("apply\n", encoding="utf-8")
        wait_for(stop.is_set, 20, "the request to be taken")

    _train(folder, monkeypatch, apply)
    assert bots.summary(folder)["ended"]["how"] == "applied"


def _ended_process() -> int:
    gone = subprocess.Popen([sys.executable, "-c", "pass"])
    gone.wait()
    return gone.pid


def test_a_trainer_that_said_nothing_was_cut_off_and_an_older_ending_does_not_count(tmp_path: Path) -> None:
    folder = make_bot(tmp_path / "runs", "one", saves=1)
    assert bots.summary(folder)["ended"] is None, "nothing known: nothing said"
    ending.note(folder.root, "stopped")
    left = {"pid": _ended_process(), "started": time.time() + 1}  # started after that ending
    (folder.root / bots.RUNNING).write_text(json.dumps(left), encoding="utf-8")
    said = bots.summary(folder)["ended"]
    assert said["how"] == "cut_off" and said["at"] >= left["started"]
    # A trainer that ended its process at once (a failed graphics card) leaves the marker, but said why.
    ending.note(folder.root, "problem", "the card stopped answering")
    data = json.loads((folder.root / ending.FILE).read_text())
    (folder.root / ending.FILE).write_text(json.dumps({**data, "at": left["started"] + 1}))
    assert bots.summary(folder)["ended"]["how"] == "problem"
    # Training: nothing about how it ended before.
    (folder.root / bots.RUNNING).write_text(json.dumps({"pid": os.getpid(), "started": 1}))
    assert bots.summary(folder)["ended"] is None
    # Files that do not read are nothing, not an error.
    (folder.root / bots.RUNNING).write_text("{half")
    (folder.root / ending.FILE).write_text("{half")
    assert bots.summary(folder)["ended"] is None


@NEEDS_MESHES
def test_a_killed_trainer_reads_as_cut_off(tmp_path: Path) -> None:
    runs = tmp_path / "runs"
    folder = make_bot(runs, "live")
    api = Api(ROOT, runs)
    assert api.start("live") == {"started": True}
    wait_for(lambda: bots.newest(folder).get("iteration", 0) >= 2, 240, "iterations")
    assert api.home()["bots"][0]["ended"] is None
    state = bots.running(folder)
    assert state is not None
    os.kill(state["pid"], getattr(signal, "SIGKILL", signal.SIGTERM))
    wait_for(lambda: bots.running(folder) is None, 60, "the process to be gone")
    wait_for(lambda: api.home()["bots"][0]["status"] == "stopped", 60, "the page to notice")
    assert api.home()["bots"][0]["ended"]["how"] == "cut_off"


def test_the_page_says_why_it_stopped(tmp_path: Path) -> None:
    sync_api = playwright_or_skip()
    from nitro.dashboard.app import page

    runs = tmp_path / "runs"
    for name in ("asked", "crashed", "power-cut"):
        folder = make_bot(runs, name, saves=3)
        (folder.metrics).write_text("agent_steps,iteration\n3100,31\n", encoding="utf-8")
    ending.note(runs / "asked", "stopped")
    ending.note(
        runs / "crashed", "problem", "Training problem: a loss is NaN or infinite.\nCommon causes: .."
    )
    left = {"pid": _ended_process(), "started": time.time() - 3600}
    (runs / "power-cut" / bots.RUNNING).write_text(json.dumps(left), encoding="utf-8")
    api = Api(ROOT, runs)
    shots = os.environ.get("NITRO_SCREENSHOTS")
    errors: list[str] = []
    with sync_api.sync_playwright() as p:
        browser = open_chromium(p)
        try:
            for theme in ("dark", "light"):
                tab = browser.new_page(viewport={"width": 1280, "height": 620})
                tab.on("pageerror", lambda e: errors.append(str(e)))
                tab.expose_function("__py", lambda method, args: getattr(api, method)(*args))
                tab.add_init_script(
                    "window.__testApi = new Proxy({}, {get: (t, m) => (...a) => window.__py(m, a)});"
                )
                tab.goto("about:blank")
                tab.set_content(page(api))
                tab.evaluate(f"document.documentElement.dataset.theme = '{theme}'")
                tab.wait_for_selector("#bay-crashed .tag.bad >> text=Stopped by a problem")
                assert not tab.query_selector("#bay-power-cut .tag.bad, #bay-asked .tag.bad")
                for name, how, words in (
                    ("asked", "stopped", "It was stopped when you asked, just now"),
                    ("power-cut", "cut_off", "the PC was switched off or the program was closed"),
                    ("crashed", "problem", "a loss is NaN or infinite"),
                ):
                    open_bot(tab, name)
                    text = tab.text_content(f"#bothead [data-ended={how}]")
                    assert words in text and "carry on from its save at 3.0K steps" in text, text
                    alarmed = tab.query_selector("#bothead .banner.bad, #bothead .tag.bad, .board.waits")
                    assert (alarmed is not None) == (name == "crashed")
                    if shots:
                        tab.screenshot(path=str(Path(shots) / f"ended_{name}_{theme}.png"))
                tab.close()
        finally:
            browser.close()
    assert errors == []


def test_the_page_tells_a_new_failed_start_from_an_older_problem(tmp_path: Path) -> None:
    """A start that fails without noting why (a full disk) shows its own reason, not the older one; one that
    notes it shows it once. A bot that trains is never said to be unable to start."""
    sync_api = playwright_or_skip()
    runs = tmp_path / "runs"
    folder = make_bot(runs, "one", saves=1)
    old = {"how": "problem", "at": time.time() - 86400, "why": "the graphics card ran out of memory."}
    (folder.root / ending.FILE).write_text(json.dumps(old), encoding="utf-8")
    for file in (folder.metrics, folder.complete_checkpoints()[-1] / "state.pt"):
        if file.exists():
            os.utime(file, (old["at"], old["at"]))  # it did not train since
    api = Api(ROOT, runs)
    api.start = lambda _: {"started": True}  # type: ignore[method-assign]
    api.job = lambda *_: {"state": "failed", "why": "OSError: No space left"}  # type: ignore[method-assign]
    errors: list[str] = []
    with sync_api.sync_playwright() as p:
        browser = open_chromium(p)
        try:
            tab = opened(browser, api, errors)
            open_bot(tab, "one")
            tab.wait_for_selector("[data-ended=problem] >> text=ran out of memory")
            tab.click("#bothead [data-act=start]")
            tab.wait_for_selector("#bothead [data-failed] >> text=No space left")
            tab.evaluate("refreshBot()")
            assert "ran out of memory" not in tab.text_content("#bothead")
            tab.click("[data-act=failed-close]")
            tab.wait_for_selector("[data-ended=problem] >> text=ran out of memory")

            tab.click("#bothead [data-act=start]")
            ending.note(folder.root, "problem", "the losses are NaN.")
            tab.wait_for_selector(
                "#bothead [role=alert], [data-ended=problem] >> text=The learning went wrong"
            )
            tab.evaluate("refreshBot()")
            tab.wait_for_selector("[data-ended=problem] >> text=The learning went wrong")
            tab.wait_for_function("S.failed")
            tab.evaluate("updateHead()")
            assert not tab.query_selector("#bothead [data-failed]")

            (folder.root / bots.RUNNING).write_text(
                json.dumps({"pid": os.getpid(), "started": time.time()}), encoding="utf-8"
            )
            folder.settings.unlink()
            tab.evaluate("refreshBot()")
            tab.wait_for_selector("[data-problem] >> text=settings.toml is missing")
            assert tab.text_content("[data-status]") == "Training"
            assert "done" in tab.get_attribute("[data-botstep='1']", "class")
            tab.click(".tabs [data-tab=coach]")
            tab.wait_for_selector(".coach-stages")
            assert "cannot start" not in tab.text_content("#coach-page")

            # A bot whose files give nothing opens on every tab.
            (folder.root / bots.RUNNING).unlink()
            summary = bots.summary
            bots.summary = lambda _: [].get  # type: ignore[assignment, attr-defined]
            try:
                open_bot(tab, "one")
                tab.wait_for_selector("#bothead [data-problem] [data-act=folder]")
                names = tab.eval_on_selector_all(".tabs [data-tab]", "els => els.map(e => e.dataset.tab)")
                for name in names:
                    tab.click(f".tabs [data-tab={name}]")
                    tab.wait_for_timeout(150)
            finally:
                bots.summary = summary
        finally:
            browser.close()
    assert errors == []


def test_the_page_of_a_bot_that_cannot_start_or_is_gone(tmp_path: Path) -> None:
    """The Coach never says all is well after a crash; a bot with a damaged file still opens; one cut off
    before its first save is not "not trained yet"; one whose folder went outside the app is let go."""
    sync_api = playwright_or_skip()
    runs = tmp_path / "runs"
    for name in ("crashed", "cut", "mistake", "no-info", "no-settings"):
        make_bot(runs, name, saves=0 if name == "cut" else 1)
        (runs / name / "metrics.csv").write_text("agent_steps,iteration\n4100,3\n", encoding="utf-8")
    ending.note(runs / "crashed", "problem", "the graphics card ran out of memory.")
    mistaken = TINY.replace("threads = 2", "threads = -5  # processor threads")
    (runs / "mistake" / "settings.toml").write_text(mistaken, encoding="utf-8")
    (runs / "no-info" / "run.json").write_text('{"settings_dir": "/ho', encoding="utf-8")
    (runs / "no-settings" / "settings.toml").unlink()
    api = Api(ROOT, runs)
    errors: list[str] = []
    with sync_api.sync_playwright() as p:
        browser = open_chromium(p)
        try:
            tab = opened(browser, api, errors)
            open_bot(tab, "crashed")
            tab.click(".tabs [data-tab=coach]")
            tab.wait_for_selector("[data-coach-stopped] >> text=A problem stopped its training")
            assert "looks wrong" not in tab.text_content("#coach-page")
            open_bot(tab, "cut")
            tab.wait_for_selector(".board >> text=It stopped at 4.1K steps, before its first save")
            assert tab.text_content("[data-status]") == "Stopped"

            tab.click(".nav [data-go=home]")
            tab.click("#bay-act-mistake")
            tab.wait_for_selector("#tab [data-problem] >> text=must be at least")
            shown = tab.text_content("#main")
            assert tab.text_content("#tab .said").count("must be at least") == 1 and str(runs) not in shown
            assert "threads = -5" in shown and "processor threads" not in shown
            assert tab.is_visible("#tab [data-do*=open_settings_file]")
            settings = runs / "mistake" / "settings.toml"
            settings.write_text(TINY, encoding="utf-8")
            tab.evaluate("refreshBot()")
            tab.wait_for_selector("#settings-search")  # corrected: the settings show by themselves

            for name, file in (("no-info", "run.json"), ("no-settings", "settings.toml")):
                tab.click(".nav [data-go=home]")
                tab.click(f"#bay-act-{name}")
                text = tab.text_content("#bothead [data-problem]")
                assert tab.text_content("[data-status]") == "File problem"
                assert file in text and "still" in text, text
                assert tab.is_visible("#bothead [data-problem] [data-do*=open_bot_folder]")
                tab.click(".tabs [data-tab=rewards]")
                assert file in tab.text_content("#tab [data-problem]")

            open_bot(tab, "crashed")
            tab.wait_for_selector("#telemetry")
            answer = api.bot
            api.bot = lambda *_: {"error": "busy"}  # type: ignore[method-assign]
            tab.evaluate("refreshBot()")
            assert not tab.query_selector("[data-unread]"), "once is nothing"
            tab.evaluate("refreshBot()")
            tab.wait_for_selector("[data-unread]")
            api.bot = answer  # type: ignore[method-assign]
            tab.evaluate("refreshBot()")
            assert not tab.query_selector("[data-unread]")
            shutil.rmtree(runs / "crashed")
            tab.evaluate("loadHome().then(refreshBot).then(refreshBot)")
            tab.wait_for_selector(".toast >> text=crashed is no longer in your bots folder")
            assert tab.query_selector("#g-list") and not tab.query_selector("#bay-crashed")
        finally:
            browser.close()
    assert errors == []
