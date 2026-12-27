"""The dashboard's Ladder page."""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import pytest

from browser import open_bot, open_chromium, open_tool, playwright_or_skip
from nitro import ladder as ld
from nitro import paused, update
from nitro.cli import main
from nitro.dashboard import bots, ladder_page
from nitro.dashboard.api import Api
from nitro.dashboard.jobs import CONSOLE, Job
from nitro.runs import RunFolder
from test_dashboard import TINY, make_bot
from test_dashboard_bot import opened, train
from test_gauntlet import _bot, needs_meshes
from test_ladder import LATE, _another

TWOS = TINY.replace("[env]\n", "[env]\nteam_size = 2\n", 1)


def _save_at(folder: RunFolder, steps: int) -> None:
    save = folder.checkpoints / f"{steps:012d}"
    save.mkdir()
    (save / "state.pt").write_bytes(b"")


def _garage(tmp_path: Path) -> Api:
    """Three 1v1 bots and one of 2v2, all on the ladder with matches, and one that has not played."""
    runs = tmp_path / "runs"
    lad = ld.Ladder()
    lad.put(ld.scripted_entry("chaser"))
    for name, text in (("ace", TINY), ("mid", TINY), ("rookie", TINY), ("duo", TWOS)):
        make_bot(runs, name, text, saves=2)
        entry = ld.newest_entry(runs, name, None, 2 if text is TWOS else 1)
        assert entry is not None
        lad.put(entry)
    make_bot(runs, "fresh", saves=1)
    make_bot(runs, "unsaved", saves=0)
    when = "2026-12-22 10:00"
    lad.matches += [
        ld.Match("ace@2k", "chaser", 98, 0, 2, 1, when),
        ld.Match("mid@2k", "chaser", 97, 1, 2, 2, when),
        ld.Match("rookie@2k", "chaser", 52, 46, 2, 3, when),
        ld.Match("ace@2k", "mid@2k", 51, 47, 2, 4, when),
        ld.Match("ace@2k", "rookie@2k", 99, 1, 0, 5, when),
        ld.Match("rookie@2k", "mid@2k", 0, 98, 2, 6, when),
        ld.Match("duo@2k", "chaser", 40, 50, 10, 7, when),
    ]
    ld.write(runs / ld.FILE, lad)
    return Api(tmp_path / "project", runs)


def _playing(runs: Path, **more: Any) -> None:
    """The ladder's file as while matches are played, by this process."""
    pid = os.getpid()
    info = {
        "pid": pid,
        "born": bots.pid_born(pid),
        "size": 1,
        "done": 3,
        "of": 9,
        "now": ["ace@2k", "chaser"],
    }
    (runs / ld.PLAYING).write_text(json.dumps(info | {"since": time.time() - 60} | more), encoding="utf-8")


def _rows(page: dict[str, Any]) -> list[str]:
    return [r["name"] for r in page["table"]["rows"]]


def test_the_page_has_a_table_for_each_game_size(tmp_path: Path) -> None:
    api = _garage(tmp_path)
    page = api.ladder_page()
    assert page["sizes"] == [[1, 5], [2, 1]] and page["size"] == 1, "the size with most bots first"
    assert _rows(page) == ["ace@2k", "mid@2k", "rookie@2k", "chaser"]
    ace, _, rookie, chaser = page["table"]["rows"]
    assert (ace["run"], ace["steps"], ace["matches"], ace["won"]) == ("ace", 2000, 3, 3)
    assert (ace["scored"], ace["let_in"]) == (98 + 51 + 99, 0 + 47 + 1)
    assert ace["margin"] and rookie["margin"] is None and rookie["behind"] and rookie["of"] == "mid@2k"
    assert chaser["margin"] is None and chaser["rating"] == 0
    assert [c[:2] for c in page["table"]["close"]] == [["ace@2k", "mid@2k"], ["rookie@2k", "chaser"]]
    assert page["table"]["matches"] == 6 and page["table"]["last"] == "2026-12-22 10:00"
    # fresh has met nobody: its four matches first.
    assert page["to_play"] == 4 and not page["blocked"] and page["playing"] is None and page["last"] is None
    why = {b["name"]: b["why"] for b in page["bots"]}
    assert why == {"ace": "", "mid": "", "rookie": "", "fresh": "", "unsaved": "it has no save yet"}
    two = api.ladder_page(2)
    assert _rows(two) == ["chaser", "duo@2k"] and [b["name"] for b in two["bots"]] == ["duo"]
    assert two["table"]["matches"] == 1 and two["to_play"] == 1
    json.dumps(page)


def test_the_page_needs_no_pytorch(tmp_path: Path) -> None:
    api = _garage(tmp_path)
    code = (
        "import sys; from pathlib import Path; from nitro.dashboard.api import Api\n"
        f"page = Api(Path({str(api._project)!r}), Path({str(api._runs)!r})).ladder_page()\n"
        "assert len(page['table']['rows']) == 4, page; assert 'torch' not in sys.modules"
    )
    subprocess.run([sys.executable, "-c", code], check=True)


def test_the_ratings_are_fitted_once_for_each_change_of_the_file(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The page asks every two seconds; with many saves a fit takes longer than that is worth."""
    api = _garage(tmp_path)
    fitted: list[int] = []
    fit = ld.fit_with_covariance
    monkeypatch.setattr(ld, "fit_with_covariance", lambda part: fitted.append(1) or fit(part))
    for _ in range(3):
        api.ladder_page(1)
        api.ladder_page(1, True)
        api.ladder_page(2)
    assert len(fitted) == 2, "once a game size"
    file = api._runs / ld.FILE
    lad = ld.read(file)
    lad.matches.append(ld.Match("fresh@1k", "chaser", 1, 9, 0, 8))
    lad.put(ld.newest_entry(api._runs, "fresh", None, 1))  # type: ignore[arg-type]
    ld.write(file, lad)
    assert "fresh@1k" in _rows(api.ladder_page(1)) and len(fitted) == 3


def test_bots_that_changed_since_they_played(tmp_path: Path) -> None:
    api = _garage(tmp_path)
    runs = api._runs
    mid, ace = RunFolder(runs / "mid"), RunFolder(runs / "ace")
    # mid trained on: its save that played is still there.
    _save_at(mid, 5000)
    page = api.ladder_page(1)
    assert "mid@2k" in _rows(page) and page["moved_on"] == []
    assert page["to_play"] == 4 + 4 - 1 + 0, "mid's new save and fresh meet everyone, and each other"
    # Then its save that played was cleared away: not in the table until it plays again.
    shutil.rmtree(mid.checkpoints / "000000002000")
    page = api.ladder_page(1)
    assert "mid@2k" not in _rows(page) and page["moved_on"] == ["mid"]
    older = {r["name"]: r["gone"] for r in api.ladder_page(1, True)["table"]["rows"]}
    assert older["mid@2k"] is True and older["ace@2k"] is False and older["chaser"] is False
    # ace was deleted in Explorer and made again: another save of the same name and steps.
    shutil.rmtree(ace.root)
    make_bot(runs, "ace", saves=2)
    os.utime(runs / "ace" / "checkpoints" / "000000002000" / "state.pt", (1_000_000, 1_000_000))
    page = api.ladder_page(1)
    assert "ace@2k" not in _rows(page), "the deleted bot's matches are not the new one's"
    # rookie went back to its first save.
    shutil.rmtree(runs / "rookie" / "checkpoints" / "000000002000")
    page = api.ladder_page(1)
    assert _rows(page) == ["chaser"] and "rookie" not in page["moved_on"]


def test_bots_that_cannot_join_say_why(tmp_path: Path) -> None:
    api = _garage(tmp_path)
    runs = api._runs
    make_bot(runs, "typo", TINY + "\n[ppo]\nepoch = 3\n" if "[ppo]" not in TINY else TINY, saves=1)
    (runs / "typo" / "settings.toml").write_text("[env]\nthread = 3\n", encoding="utf-8")
    make_bot(runs, "alone", TINY.replace("[env]\n", "[env]\nopponents = false\n", 1), saves=1)
    make_bot(runs, "cut", saves=1)
    lad = ld.read(runs / ld.FILE)
    lad.apart = {
        frozenset(("cut@1k",)): "its save cannot be read (it was cut short)",
        frozenset(("ace@2k", "mid@2k")): "they see the game differently: the action delay",
        frozenset(("ace@2k", "rookie@2k")): "they see the game differently: the action delay",
    }
    ld.write(runs / ld.FILE, lad)
    page = api.ladder_page(1)
    why = {b["name"]: b["why"] for b in page["bots"]}
    assert why["typo"] == "its settings have a mistake" and "typo" in {
        b["name"] for b in api.ladder_page(2)["bots"]
    }, "its game size is not known: listed in every one"
    assert why["alone"] == "it trains alone, without opponents"
    assert why["cut"] == "its save cannot be read (it was cut short)" and why["ace"] == ""
    assert page["apart"] == [
        {
            "who": ["ace"],
            "whom": sorted(["mid", "rookie"], key=lambda n: [b["name"] for b in page["bots"]].index(n)),
            "why": "they see the game differently: the action delay",
        }
    ]
    assert {b["name"]: b["again"] for b in page["bots"]}["cut"], "the next round asks it again"
    settings = runs / "cut" / "settings.toml"  # put right: it counts as one that plays
    os.utime(settings, (time.time() + 10, time.time() + 10))
    assert {b["name"]: b["why"] for b in api.ladder_page(1)["bots"]}["cut"] == ""


def test_a_ladder_file_that_cannot_be_read_is_told_and_left_alone(tmp_path: Path) -> None:
    api = _garage(tmp_path)
    file = api._runs / ld.FILE
    file.write_text("{", encoding="utf-8")
    page = api.ladder_page()
    assert "damaged" in page["problem"] and page["table"]["rows"] == []
    assert "cannot be read" in page["problem_details"]
    assert [a["do"] for a in page["problem_actions"]] == ["new_ladder"]
    assert api.rename_bot("ace", "best") == {"renamed": "best"}
    assert file.read_text(encoding="utf-8") == "{"
    kept = api.new_ladder()["kept"]
    assert (api._runs / kept).read_text(encoding="utf-8") == "{" and api.ladder_page()["problem"] == ""
    assert "error" in api.new_ladder() or not file.exists()


def _job(api: Api, bot: str, kind: str, running: bool = True) -> subprocess.Popen[bytes]:
    code = "import time; time.sleep(60)" if running else ""
    process = subprocess.Popen([sys.executable, "-c", code])
    api._jobs._jobs[(bot, kind)] = Job(bot, kind, [], api._runs / CONSOLE, process)
    return process


def test_one_heavy_job_at_a_time(tmp_path: Path) -> None:
    api = _garage(tmp_path)
    runs = api._runs
    # Matches wait for a bot that trains, or is about to.
    train(RunFolder(runs / "mid"))
    page = api.ladder_page()
    assert page["blocked"] == "" and page["pauses"] == ["mid"]
    assert "mid is training: stop it first" in api.ladder_start(1)["error"], "never without being told"
    asked: list[list[str]] = []
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(api._jobs, "start", lambda _bot, _kind, args, _folder: asked.append(args))
        assert api.ladder_start(1, True) == {"started": True}
    assert asked[0][:4] == ["paused", "--runs", str(runs), "mid"] and asked[0][4:6] == ["ladder", "play"]
    # Stop while it loads is for the program around the matches, which starts the bot again.
    around = _job(api, *ladder_page.JOB)
    assert api.ladder_stop() == {"stopped": True} and around.poll() is None
    assert (runs / "mid" / paused.STOP).exists()
    (runs / "mid" / paused.STOP).unlink()
    around.kill()
    around.wait()
    api._ladder_waits = []
    (runs / "mid" / bots.RUNNING).unlink()
    starting = _job(api, "mid", "train")
    assert "mid is starting" in api.ladder_start(1)["error"]
    starting.kill()
    starting.wait()
    assert api.ladder_page()["blocked"] == ""

    # And everything that trains, plays or moves saves waits for the matches: also when they were started
    # just now and the file that says so is not there yet.
    def refused() -> None:
        busy = ladder_page.BUSY
        assert api.ladder_start(1)["error"] == busy
        assert api.start("ace")["error"] == busy
        assert api.new_bot("another", "1v1_starter").get("error")
        assert api.delete_bot("ace")["error"] == busy and (runs / "ace").is_dir()
        assert api.rename_bot("ace", "best")["error"] == busy
        assert api.try_rewards("ace")["error"] == busy
        assert api.tool_command("ace", "skills", {})["blocked"] == busy
        assert api.tool_start("ace", "eval", {})["error"] == busy
        assert api.bot_tools("ace")["heavy"]["bot"] == "The ladder"
        assert "ladder" in api._update_busy()

    loading = _job(api, *ladder_page.JOB)
    refused()
    assert api.ladder_page()["playing"]["of"] == 0
    assert api.ladder_stop() == {"stopped": True} and loading.poll() is not None, "Stop while it loads"
    assert api.ladder_page()["playing"] is None and api.ladder_stop()["error"]
    _playing(runs)
    refused()
    assert "ladder is playing" in update.busy(runs)
    playing = api.ladder_page()["playing"]
    assert playing["now"] == ["ace", "chaser"] and (playing["done"], playing["of"]) == (3, 9)
    (runs / ld.PLAYING).unlink()
    assert update.busy(runs) == "" and api.rename_bot("ace", "best") == {"renamed": "best"}


def test_a_replaced_bot_waits_for_the_matches(tmp_path: Path) -> None:
    from nitro import pack

    api = _garage(tmp_path)
    out = tmp_path / "ace.nitropack.zip"
    pack.pack(api._runs / "ace", out, meshes=False)
    _playing(api._runs)
    assert api.unpack_bot(str(out), replace=True)["error"] == ladder_page.BUSY


def test_renaming_and_deleting_a_bot_keep_the_ladder_right(tmp_path: Path) -> None:
    api = _garage(tmp_path)
    api.set_pref(ladder_page.LEFT_OUT, ["mid", "rookie"])
    before = {r["run"]: r["rating"] for r in api.ladder_page()["table"]["rows"]}
    assert api.rename_bot("mid", "middle") == {"renamed": "middle"}
    page = api.ladder_page()
    after = {r["run"]: r["rating"] for r in page["table"]["rows"]}
    assert after["middle"] == before["mid"] and "mid" not in after
    assert {b["name"] for b in page["bots"] if b["out"]} == {"middle", "rookie"}
    assert page["to_play"] == 2, "only ace, fresh and the chaser play: fresh's two"
    assert "deleted" in api.delete_bot("rookie")
    assert api._prefs()[ladder_page.LEFT_OUT] == ["middle"], "a new bot of that name is not left out"
    page = api.ladder_page()
    assert "rookie@2k" not in _rows(page) and "rookie@2k" in _rows(api.ladder_page(1, True))
    assert len(ld.read(api._runs / ld.FILE).matches) == 7, "its matches still count for the others"


def test_a_bot_is_renamed_whole_while_another_program_has_the_ladder_open(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Its unsaved changes stayed under its old name, and the page showed a bare error number."""
    api = _garage(tmp_path)
    api._pending["mid"] = {"ppo.epochs": 2}
    monkeypatch.setattr(time, "sleep", lambda _: None)
    replace = Path.replace

    def busy(self: Path, target: Any) -> Path:
        if Path(target).name == ld.FILE:
            raise PermissionError(13, "Access is denied")
        return replace(self, target)

    with monkeypatch.context() as held:
        held.setattr(Path, "replace", busy)
        out = api.rename_bot("mid", "middle")
    assert out["renamed"] == "middle" and "rename the bot back to mid, then to middle again" in out["note"]
    assert api._pending == {"middle": {"ppo.epochs": 2}}
    assert "middle@2k" not in _rows(api.ladder_page(1, True))
    # What the note says to do.
    assert api.rename_bot("middle", "mid") == {"renamed": "mid"}
    assert api.rename_bot("mid", "middle") == {"renamed": "middle"}
    page = api.ladder_page(1)
    assert {r["run"]: r["matches"] for r in page["table"]["rows"]}["middle"] == 3


def test_how_the_last_matches_ended_is_read_from_their_console(tmp_path: Path) -> None:
    api = _garage(tmp_path)
    console = api._ladder_folder() / CONSOLE
    console.parent.mkdir(parents=True)
    head = "\n$ nitro ladder play --everyone   (2026-12-22 10:00:00)\n  ace@2k 5 - 1 chaser (0 points)\n"
    for text, state in (
        (f"{ld.FINISHED}3.\n", "done"),
        (f"{ladder_page.STOPPED}\n", "stopped"),
        ("The graphics card is out of memory: close what else uses it.\n", "failed"),
    ):
        console.write_text(head + text, encoding="utf-8")
        last = api.ladder_page()["last"]
        assert last["state"] == state
    assert "out of memory" in last["why"]


@needs_meshes
def test_play_everyone_from_the_page_and_stop_after_the_window_was_reopened(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("OMP_NUM_THREADS", "1")  # beside other programs, more only wait for each other
    runs = tmp_path / "runs"
    first = _bot(tmp_path)
    for name in ("twin", "third"):
        _another(first, name)
    _another(first, "late", LATE)
    api = Api(tmp_path / "project", runs)
    (tmp_path / "project").mkdir()

    # Once from a terminal: what the page said it would play is what was played, less the pairs that cannot.
    said = api.ladder_page()["to_play"]
    assert said == 10
    assert main(["ladder", "play", "--everyone", "--runs", str(runs), "--games", "16"]) == 0
    assert len(ld.read(runs / ld.FILE).matches) == 7
    page = api.ladder_page()
    assert page["to_play"] == 7 and page["apart"][0]["who"] == ["late"] and len(page["apart"]) == 1

    assert api.ladder_start(1) == {"started": True}
    assert api.ladder_start(1)["error"] == ladder_page.BUSY, "a second press"
    reopened = Api(tmp_path / "project", runs)  # knows nothing of the command the first window started
    deadline = time.time() + 120
    process = api._jobs.get(*ladder_page.JOB)
    assert process is not None
    while len(ld.read(runs / ld.FILE).matches) < 8:
        if time.time() > deadline:
            api.ladder_stop()
            pytest.fail((api._ladder_folder() / CONSOLE).read_text(encoding="utf-8"))
        time.sleep(0.05)
    playing = reopened.ladder_page()["playing"]
    if playing is not None:  # else it was quicker than this test
        assert playing["of"] == 7
        assert reopened.ladder_stop() == {"stopped": True}
        assert reopened.ladder_page()["last"]["state"] in ("stopped", "done")
    process.process.wait(30)
    kept = ld.read(runs / ld.FILE)
    assert 8 <= len(kept.matches) <= 14 and reopened.ladder_page()["playing"] is None
    assert not (runs / ld.PLAYING).exists() and reopened.ladder_stop()["error"]


def test_the_page_in_the_window(tmp_path: Path) -> None:
    sync_api = playwright_or_skip()
    api = _garage(tmp_path)
    runs = api._runs
    make_bot(runs, "import", saves=1)
    _save_at(RunFolder(runs / "import"), 9000)
    lad = ld.read(runs / ld.FILE)
    lad.apart = {
        frozenset(("import@9k", n)): "they see the game differently: the action delay"
        for n in ("ace@2k", "mid@2k")
    }
    ld.write(runs / ld.FILE, lad)
    errors: list[str] = []
    with sync_api.sync_playwright() as p:
        browser = open_chromium(p)
        try:
            tab: Any = opened(browser, api, errors, viewport={"width": 1440, "height": 920})
            tab.click(".nav [data-go=ladder]")
            tab.wait_for_selector(".ld-card")
            assert tab.text_content(".ld-card h2") == "1v1 ladder"
            assert tab.locator(".ld-table tbody tr[data-name]").count() == 4
            assert tab.locator(".ld-table .emblem").count() == 3, "each bot with its emblem"
            assert tab.locator(".ld-rank").all_text_contents() == ["1 =", "1 =", "3", ""], (
                "the chaser has no rank"
            )
            shown = tab.inner_text(".ld-card")
            assert "Too close to call: ace and mid; rookie and the scripted chaser" in shown
            assert "6 MATCHES FROM KICKOFF · DEC 22, 2026" in shown.upper()
            assert "at least" in shown and "covers luck only" in shown and "±" in shown
            assert "@" not in shown, "bots go by their own names"
            assert "import cannot play" in tab.inner_text("#ld-notes")
            assert "7 more matches" in tab.inner_text("#ld-go"), "fresh's five, import's other two"
            for theme in ("dark", "light"):
                tab.evaluate(f"document.documentElement.dataset.theme = '{theme}'")
                for width in (900, 1000, 1280, 1440):
                    tab.set_viewport_size({"width": width, "height": 700})
                    assert tab.evaluate(
                        "document.documentElement.scrollWidth <= document.documentElement.clientWidth"
                    ), f"no sideways scroll at {width}"
            # The band stays one row with one more page in it, down to the smallest window.
            for width in (900, 1000, 1100, 1280, 1440):
                tab.set_viewport_size({"width": width, "height": 700})
                assert tab.evaluate("document.querySelector('#band').offsetHeight") < 80, width

            tab.click("[data-seg=ladder-size] button[data-v='2']")
            tab.wait_for_function("document.querySelector('.ld-card h2').textContent === '2v2 ladder'")
            tab.click("[data-seg=ladder-size] button[data-v='1']")
            tab.wait_for_function("document.querySelector('.ld-card h2').textContent === '1v1 ladder'")
            tab.uncheck("[data-ladder-bot=fresh]")
            tab.wait_for_function("/^2 more/.test(document.querySelector('#ld-go .muted').textContent)")
            assert api._prefs()[ladder_page.LEFT_OUT] == ["fresh"]

            _playing(runs)
            tab.wait_for_selector("[data-act=ladder-stop]")
            going = tab.inner_text("#ld-go")
            assert "Match 4 of 9" in going and "ace against the scripted chaser" in going and "left" in going
            (runs / ld.PLAYING).unlink()
            tab.wait_for_selector("[data-act=ladder-play]:enabled")

            shutil.rmtree(runs / "mid" / "checkpoints" / "000000002000")
            _save_at(RunFolder(runs / "mid"), 7000)
            tab.wait_for_function("document.querySelectorAll('.ld-table tbody tr[data-name]').length === 3")
            assert "Not in the table until they play again: mid" in tab.inner_text("#ld-notes")
            tab.check("#ld-older")
            tab.wait_for_function("document.querySelectorAll('.ld-table tbody tr[data-name]').length === 4")
            assert "this save is gone" in tab.inner_text(".ld-card")

            # Its other ways in: the Tools row of a bot's page, and the search box.
            open_bot(tab, "ace")
            open_tool(tab, "ladder")
            tab.wait_for_selector("#ld-page")
            tab.click(".nav [data-go=home]")
            tab.fill("#finder-q", "ladder")
            tab.keyboard.press("Enter")
            tab.wait_for_selector("#ld-page .ld-card")
        finally:
            browser.close()
    assert errors == []


def test_two_strong_and_two_new_bots_are_told_apart_by_a_line(tmp_path: Path) -> None:
    """Bots on both sides of a gap: each margin is for its own side, and a line says so. Also when the save at
    its edge is an older one, which the table leaves out; and for two sides that never met."""
    sync_api = playwright_or_skip()
    runs = tmp_path / "runs"
    lad = ld.Ladder()
    lad.put(ld.scripted_entry("chaser"))
    for name, saves in (("ace", 2), ("best", 1), ("new", 1), ("newer", 1)):
        make_bot(runs, name, saves=saves)
        for steps in range(1, saves + 1):
            lad.put(ld.newest_entry(runs, name, steps * 1000, 1))  # type: ignore[arg-type]
    strong = ("ace@1k", "ace@2k", "best@1k")
    lad.matches += [
        ld.Match("ace@1k", "best@1k", 36, 64, 0, 1),
        ld.Match("ace@2k", "best@1k", 57, 43, 0, 1),
        ld.Match("new@1k", "newer@1k", 60, 40, 0, 1),
        *(ld.Match(a, b, 100, 0, 0, 1) for a in strong for b in ("new@1k", "newer@1k", "chaser")),
        *(ld.Match(n, "chaser", 40, 60, 0, 1) for n in ("new@1k", "newer@1k")),
    ]
    ld.write(runs / ld.FILE, lad)
    errors: list[str] = []
    with sync_api.sync_playwright() as p:
        browser = open_chromium(p)
        try:
            tab: Any = opened(browser, Api(tmp_path / "project", runs), errors)

            def rows() -> list[str]:
                found: list[str] = tab.eval_on_selector_all(
                    ".ld-table tbody tr", "all => all.map(r => r.innerText.trim())"
                )
                return found

            tab.click(".nav [data-go=ladder]")
            tab.wait_for_selector(".ld-card")
            shown = rows()
            assert len(shown) == 6, shown
            assert shown[2].startswith("At least ") and "too few goals" in shown[2], shown
            assert sum("±" in r for r in shown) == 4 and "@" not in tab.inner_text(".ld-card")
            tab.check("#ld-older")
            tab.wait_for_function("document.querySelectorAll('.ld-table tbody tr').length === 7")
            assert rows()[3].startswith("At least ")
            tab.uncheck("#ld-older")

            # The two strong ones and the two others never met: only the chaser links them.
            lad.matches = [
                ld.Match("ace@2k", "best@1k", 55, 45, 0, 1),
                ld.Match("new@1k", "newer@1k", 60, 40, 0, 1),
                *(ld.Match(n, "chaser", 100, 0, 0, 1) for n in ("ace@2k", "best@1k")),
                *(ld.Match(n, "chaser", 97, 3, 0, 1) for n in ("new@1k", "newer@1k")),
            ]
            ld.write(runs / ld.FILE, lad)
            tab.wait_for_function("/or which is better/.test(document.querySelector('.ld-card').innerText)")
            shown = rows()
            assert "too few goals" in shown[2].lower() and "null" not in " ".join(shown), shown
        finally:
            browser.close()
    assert errors == []
