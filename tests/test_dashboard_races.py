"""The dashboard with slow answers, two things at once and pages left in the middle (pywebview runs every call
in a thread of its own): nothing is started twice, written half or shown on another bot's page."""

from __future__ import annotations

import os
import random
import re
import subprocess
import sys
import threading
import time
import types
from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest

from nitro.dashboard import app, edits, jobs
from nitro.dashboard.api import Api
from test_dashboard import ROOT, make_bot
from test_dashboard_charts import some_metrics
from test_dashboard_moving import opened


def at_once(count: int, run: Callable[[int], Any]) -> list[Any]:
    out: list[Any] = [None] * count
    gate = threading.Barrier(count)

    def work(i: int) -> None:
        gate.wait()
        out[i] = run(i)

    threads = [threading.Thread(target=work, args=(i,)) for i in range(count)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    return out


@pytest.fixture
def sleepers(monkeypatch: pytest.MonkeyPatch) -> Any:
    """Commands of the dashboard as processes that only sleep; ended after the test."""
    made: list[subprocess.Popen[bytes]] = []

    def spawn(args: list[str], folder: Path, cwd: Path, token: str = "", env: Any = None) -> Any:
        made.append(subprocess.Popen([sys.executable, "-c", "import time; time.sleep(60)"]))
        return made[-1]

    monkeypatch.setattr(jobs, "spawn", spawn)
    yield made
    for process in made:
        process.kill()
        process.wait()


def test_starts_pressed_at_once_make_one_trainer(tmp_path: Path, sleepers: list[Any]) -> None:
    make_bot(tmp_path / "runs", "one")
    api = Api(ROOT, tmp_path / "runs")
    said = at_once(6, lambda _: api.start("one"))
    assert len(sleepers) == 1 and sum("started" in out for out in said) == 1
    assert {out["error"] for out in said if "error" in out} == {"one is starting already"}


def test_apply_waits_for_a_bot_that_is_starting(tmp_path: Path, sleepers: list[Any]) -> None:
    folder = make_bot(tmp_path / "runs", "one")
    api = Api(ROOT, tmp_path / "runs")
    api.start("one")
    before = folder.settings.read_text(encoding="utf-8")
    assert api.stage("one", "ppo.epochs", 3)["pending"] == {"ppo.epochs": 3}
    assert "just starting" in api.apply("one")["error"], "its trainer may have read the old settings already"
    assert folder.settings.read_text(encoding="utf-8") == before
    assert api.bot("one")["pending"] == {"ppo.epochs": 3}
    sleepers[0].kill()
    sleepers[0].wait()
    assert api.apply("one")["applied"] == 1


def test_a_new_bot_does_not_take_over_how_a_deleted_one_ended(tmp_path: Path, sleepers: list[Any]) -> None:
    make_bot(tmp_path / "runs", "one")
    api = Api(ROOT, tmp_path / "runs")
    api.start("one")
    sleepers[0].kill()
    sleepers[0].wait()
    assert api.job("one", "train")["state"] == "failed"
    assert api.delete_bot("one")["deleted"]
    make_bot(tmp_path / "runs", "one")
    assert api.job("one", "train") == {"state": "none"}


def test_a_copy_its_owner_stopped_did_not_fail(tmp_path: Path, sleepers: list[Any]) -> None:
    """A copy of replays that is stopped ends with a code of its own: no "Copy replays did not work"."""
    from nitro import ending

    folder = make_bot(tmp_path / "runs", "one")
    api = Api(ROOT, tmp_path / "runs")
    ending.note(folder.root, "stopped")  # an older stop says nothing about this start
    time.sleep(0.05)
    api.start("one")
    sleepers[0].kill()
    sleepers[0].wait()
    assert api.job("one", "train")["state"] == "failed"
    ending.note(folder.root, "stopped")
    assert api.job("one", "train")["state"] == "done"


def test_a_bot_made_twice_at_once_is_there_once(tmp_path: Path) -> None:
    api = Api(ROOT, tmp_path / "runs")
    said = at_once(2, lambda _: api.create_bot("one", "1v1_starter", {}))
    assert sorted("made" in out for out in said) == [False, True]
    assert [out["error"] for out in said if "error" in out] == ["there is already a bot called one"]
    assert not api.home()["bots"][0]["problem"]


def test_saves_of_one_file_at_once_are_each_whole(tmp_path: Path) -> None:
    file = tmp_path / "settings.toml"
    texts = [f"{i}\n" * 20_000 for i in range(8)]

    def save(i: int) -> str:
        try:
            for _ in range(10):
                edits.save(file, texts[i])
        except OSError as err:
            return str(err)
        return ""

    assert at_once(8, save) == [""] * 8
    assert file.read_text(encoding="utf-8") in texts
    assert list(tmp_path.iterdir()) == [file]


def test_a_save_is_on_the_disk_before_it_replaces(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    done: list[str] = []
    sync, replace = os.fsync, os.replace
    names = {"fsync": lambda fd: (done.append("sync"), sync(fd)), "path": os.path}
    names["replace"] = lambda a, b: (done.append("replace"), replace(a, b))
    monkeypatch.setattr(edits, "os", types.SimpleNamespace(**names, getpid=os.getpid))
    edits.save(tmp_path / "settings.toml", "a = 1\n")
    assert done == ["sync", "replace"], "a power cut in between leaves the old file or the new one"


SLOW = """rules => { const real = window.__testApi; window.__slow = rules;
  window.__asked = {}; window.__open = {}; window.__most = {};
  window.__testApi = new Proxy({}, {get: (t, m) => async (...a) => {
    window.__asked[m] = (window.__asked[m] || 0) + 1; window.__open[m] = (window.__open[m] || 0) + 1;
    window.__most[m] = Math.max(window.__most[m] || 0, window.__open[m]);
    const wait = window.__slow[m] || 0, out = await real[m](...a);
    await new Promise(r => setTimeout(r, Array.isArray(wait) ? wait.shift() || 0 : wait));
    window.__open[m]--; return out; }}); }"""


def test_a_slow_disk_never_has_two_refreshes_at_once(tmp_path: Path) -> None:
    make_bot(tmp_path / "runs", "one")
    with opened(Api(ROOT, tmp_path / "runs"), []) as tab:
        # A call the page itself does not make meanwhile.
        tab.evaluate(SLOW, {"guide_pages": 700})
        tab.evaluate("every(100, () => call('guide_pages'))")
        tab.wait_for_function("window.__asked.guide_pages >= 3")
        assert tab.evaluate("window.__most.guide_pages") == 1


def test_an_older_answer_does_not_replace_a_newer_one(tmp_path: Path) -> None:
    make_bot(tmp_path / "runs", "one")
    with opened(Api(ROOT, tmp_path / "runs"), []) as tab:
        tab.evaluate(SLOW, {"home": [600]})
        tab.evaluate(
            "Promise.all([loadHome(), new Promise(r => setTimeout(r, 50)).then(loadHome).then(() => {"
            " S.home.newer = true; })])"
        )
        assert tab.evaluate("S.home.newer") is True


@pytest.mark.parametrize("act", ["unstage", "discard", "apply"])
def test_an_answer_that_comes_after_leaving_changes_no_other_page(tmp_path: Path, act: str) -> None:
    make_bot(tmp_path / "runs", "one")
    make_bot(tmp_path / "runs", "two")
    api = Api(ROOT, tmp_path / "runs")
    api.stage("one", "ppo.epochs", 3)
    api.stage("one", "ppo.gae_lambda", 0.9)
    run = {
        "unstage": "unstage('ppo.epochs')",
        "discard": "ACTIONS['discard-go']()",
        "apply": "ACTIONS['apply-go']()",
    }[act]
    for goes in ("openBot('two')", "document.querySelector('.nav [data-go=home]').click()"):
        with opened(api, []) as tab:
            tab.evaluate("openBot('one')")
            tab.wait_for_function("S.data && S.data.pending['ppo.gae_lambda']")
            tab.evaluate(SLOW, {act: 400})
            tab.evaluate(
                f"() => {{ window.__done = 0; {run}.then(() => {{ window.__done = 1; }}); {goes}; }}"
            )
            there = "S.view === 'home' || (S.data && S.data.name === 'two')"
            tab.wait_for_function(f"window.__done && ({there})")
            tab.wait_for_timeout(100)
            assert tab.evaluate("$('#pending').hidden") is True
            assert tab.evaluate("S.view === 'home' || !Object.keys(S.data.pending).length") is True
        api.stage("one", "ppo.epochs", 3)
        api.stage("one", "ppo.gae_lambda", 0.9)


def test_a_long_wait_says_what_it_is_for_and_gives_up_in_words(tmp_path: Path) -> None:
    make_bot(tmp_path / "runs", "one")
    # A function that returns nothing: Playwright would wait for a call that is held up here.
    ask = "([m, ...a]) => { window.__hold = m; call(m, ...a).then(() => { window.__came = 1; }); }"
    with opened(Api(ROOT, tmp_path / "runs"), []) as tab:
        assert tab.evaluate("$('#waiting')") is None
        tab.evaluate(ask, ["bot_tools", "one"])
        tab.wait_for_function("ASKED.size > 0")
        said = "ms => waitingWords(performance.now() + ms)"
        assert "Reading the training log of one." in tab.evaluate(said, 5000)
        long = tab.evaluate(said, 130_000)
        assert "No answer for 2 min." in long and "close NitroLearn and open it again" in long
        tab.wait_for_function("$('#waiting') && !$('#waiting').hidden", timeout=8000)
        tab.evaluate("() => { window.__hold = ''; window.__go(); }")
        tab.wait_for_function("window.__came && $('#waiting').hidden", timeout=8000)
        tab.evaluate(ask, ["choose_replay_folder"])
        assert tab.evaluate(said, 300_000) == "", "a window that asks the person waits for them"


def test_a_bots_folder_that_is_away_is_not_a_bot_that_is_gone(tmp_path: Path) -> None:
    make_bot(tmp_path / "runs", "one")
    api = Api(ROOT, tmp_path / "runs")
    assert api.home()["bots"]
    (tmp_path / "runs").rename(tmp_path / "away")
    said = api.bot("one")["error"]
    assert "not deleted" in said and "no bot called" not in said and not (tmp_path / "runs").exists()


def test_messages_never_stand_on_the_apply_bar_however_tall_it_is(tmp_path: Path) -> None:
    make_bot(tmp_path / "runs", "one")
    api = Api(ROOT, tmp_path / "runs")
    for path, value in (("ppo.epochs", 3), ("ppo.gae_lambda", 0.9), ("ppo.entropy", 0.02)):
        api.stage("one", path, value)
    with opened(api, []) as tab:
        tab.evaluate("openBot('one')")
        tab.click("[data-act=review]")
        tab.evaluate("() => { toast('It is done.'); toast('It did not work', true); }")
        tab.wait_for_timeout(200)
        bottom = "t => t.getBoundingClientRect().bottom"
        lowest = max(tab.evaluate(f"[...document.querySelectorAll('.toast')].map({bottom})"))
        assert lowest < tab.evaluate("$('#pending').getBoundingClientRect().top")


def test_the_keyboard_goes_on_after_the_search_box_and_a_tiny_window_shows_every_page(tmp_path: Path) -> None:
    make_bot(tmp_path / "runs", "one")
    with opened(Api(ROOT, tmp_path / "runs"), []) as tab:
        tab.focus("#finder-q")
        tab.keyboard.press("Tab")
        assert tab.evaluate("document.activeElement.id") == "theme-switch", (
            "no stop where nothing has the focus"
        )
        tab.set_viewport_size({"width": 600, "height": 430})
        assert tab.evaluate("document.documentElement.scrollWidth <= innerWidth")
        right = "b => b.getBoundingClientRect().right"
        assert max(tab.evaluate(f"[...document.querySelectorAll('#band button')].map({right})")) <= 600


def test_no_two_parts_of_the_page_use_one_name() -> None:
    """The parts are one script: a second function of a name silently takes the first one's place."""
    seen: dict[str, str] = {}
    twice = []
    for part in sorted(app.WEB.glob("[0-9][0-9]_*.js")):
        for name in re.findall(r"(?m)^(?:async )?function (\w+)", part.read_text(encoding="utf-8")):
            if name in seen:
                twice.append(f"{name}: {seen[name]} and {part.name}")
            seen[name] = part.name
        for act in re.findall(r'(?m)^ACTIONS(?:\.|\[")([\w-]+)', part.read_text(encoding="utf-8")):
            if f"act {act}" in seen:
                twice.append(f"the action {act}: {seen[f'act {act}']} and {part.name}")
            seen[f"act {act}"] = part.name
    assert twice == []


def test_no_two_parts_of_the_server_have_a_call_of_one_name() -> None:
    """`Api` is put together from parts: a call of the same name in two of them hides one."""
    seen: dict[str, str] = {}
    twice = []
    for part in Api.__mro__[:-1]:
        for name, value in vars(part).items():
            if callable(value) and not name.startswith("__"):
                if name in seen:
                    twice.append(f"{name}: {seen[name]} and {part.__name__}")
                seen[name] = part.__name__
    assert twice == []


@pytest.mark.parametrize("seed", [1, 2])
def test_a_storm_of_page_changes_with_late_answers_gives_no_script_error(tmp_path: Path, seed: int) -> None:
    """Random moves while every answer comes at a random moment: `opened` fails on any error of the script."""
    runs, pick = tmp_path / "runs", random.Random(seed)
    for i, saves in enumerate((0, 1, 3)):
        some_metrics(make_bot(runs, f"bot-{i}", saves=saves), [], 40)
    late = """() => { const real = window.__testApi;
      window.__testApi = new Proxy({}, {get: (t, m) => async (...a) => { const out = await real[m](...a);
        await new Promise(r => setTimeout(r, Math.random() * 300)); return out; }}); }"""
    pages = ("home", "ladder", "resources", "doctor", "prefs", "help")
    with opened(Api(ROOT, runs), []) as tab:
        tab.evaluate(late)
        for _ in range(60):
            tabs = "[...document.querySelectorAll('.tabs [data-tab]')]"
            move = pick.choice(
                [
                    f"openBot('bot-{pick.randrange(3)}')",
                    f"openBot('bot-{pick.randrange(3)}')",
                    f"{tabs}.length && {tabs}[{pick.randrange(7)}].click()",
                    f"document.querySelector('.nav [data-go={pick.choice(pages)}]').click()",
                    "void refreshPage()",
                ]
            )
            tab.evaluate(f"() => {{ {move}; }}")
            tab.wait_for_timeout(pick.choice([0, 20, 80, 200, 400]))
        tab.wait_for_timeout(500)


def test_every_page_fits_a_phones_width(tmp_path: Path) -> None:
    make_bot(tmp_path / "runs", "a-bot-with-quite-a-long-name-for-a-narrow-screen", saves=1)
    wide = "document.documentElement.scrollWidth"
    with opened(Api(ROOT, tmp_path / "runs"), []) as tab:
        tab.set_viewport_size({"width": 390, "height": 844})
        found = {"home": tab.evaluate(wide)}
        for view in ("ladder", "resources", "doctor", "prefs", "help"):
            tab.click(f".nav [data-go={view}]")
            tab.wait_for_timeout(300)
            found[view] = tab.evaluate(wide)
        tab.click(".nav [data-go=home]")
        tab.click(".botcard .bay")
        tab.wait_for_function("S.data")
        for name in tab.evaluate(
            "[...document.querySelectorAll('.tabs [data-tab]')].map(b => b.dataset.tab)"
        ):
            tab.click(f".tabs [data-tab={name}]")
            tab.wait_for_timeout(300)
            found[name] = tab.evaluate(wide)
        tab.evaluate("() => { ACTIONS.newbot(); }")
        tab.wait_for_timeout(500)
        found["new bot"] = tab.evaluate(wide)
    assert {page: width for page, width in found.items() if width > 390} == {}
