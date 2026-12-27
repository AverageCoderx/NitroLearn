"""The Saves list of a bot's page: what it shows of every save, going back and putting back
from it with each question asked first, what is refused, and the page itself in both themes."""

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

from browser import open_chromium, open_tool, playwright_or_skip
from goback_runs import TEXT, Crash, crash_at, make, parts, refuse, write_log, write_save
from nitro import goback, ladder, settings_history, strength
from nitro.config import default_config
from nitro.dashboard import app, bots, ladder_page
from nitro.dashboard.api import Api
from nitro.dashboard.jobs import Job
from nitro.runs import RunFolder, all_settings
from test_dashboard import ROOT

M = 1_000_000
SAVES = [500 * M * k for k in range(1, 13)]  # 0.5B to 6B: the newest at 6.00B
GOAL = 3000 * M


def long_bot(runs: Path, name: str = "Buzz") -> RunFolder:
    """A bot at 6B steps with twelve saves: its goal weight changed at 2B, more changed at 3B."""
    runs.mkdir(parents=True, exist_ok=True)
    file = runs.parent / f"{name}.toml"
    file.write_text(TEXT, encoding="utf-8")
    folder = RunFolder.create(runs, name, file)
    root, text, now = folder.root, TEXT, time.time()
    notes = []
    for steps in SAVES:
        path = write_save(folder, steps)
        made = now - 3600 * 5 * (13 - steps / (500 * M))
        os.utime(path / "state.pt", (made, made))
        before = folder.load_settings()
        if steps == 2000 * M:
            text = text.replace("weight = 10.0", "weight = 40.0")
        if steps == GOAL:
            text = text.replace("entropy = 0.01", "entropy = 0.02")
            text = text.replace("[selfplay]", "[env]\nthreads = 3\n\n[selfplay]")
        folder.settings.write_text(text, encoding="utf-8")
        if (after := folder.load_settings()) != before:
            notes.append((steps, before, after, made + 60))
    usual = all_settings(default_config(root))
    lines = [
        {"steps": s, "at": at, "was": "", "now": "",
         "changes": settings_history.changes(all_settings(a), all_settings(b), usual)}
        for s, a, b, at in notes
    ]  # fmt: skip
    (root / settings_history.FILE).write_text("".join(json.dumps(line) + "\n" for line in lines))
    rows = [[k, k * 25 * M, 0.02 + 0.0001 * k, 410_000] for k in range(1, 241)]
    write_log(folder.metrics, ["iteration", "agent_steps", "reward_per_step", "steps_per_second"], rows)
    write_log(root / "pool" / "games.csv", ["agent_steps", "snapshot_steps", "learner_scored"],
              [[s, 500 * M, 1] for s in SAVES])  # fmt: skip
    for steps in SAVES[1:]:
        (root / "pool" / f"{steps - 100 * M:012d}.pt").write_bytes(b"version %d" % steps)
    match = [{"anchor": 500 * M, "won": 9, "lost": 3, "draws": 0}]
    rated = [
        {"agent_steps": s, "rating": r, "low": r - 33, "high": r + 33, "matches": match}
        for s, r in zip(SAVES[1:], (60, 118, 190, 241, 322, 296, 281, 262, 240, 236, 228), strict=True)
    ]
    data = {"anchors": [{"agent_steps": 500 * M, "rating": 0.0}], "ratings": rated}
    (root / "strength.json").write_text(json.dumps(data), encoding="utf-8")
    anchor = folder.checkpoints / f"{500 * M:012d}"
    (anchor / strength.ANCHOR).write_text("{}")
    (anchor / "kept").write_text("a strength anchor\n")
    return folder


def test_the_list_says_when_how_big_how_good_and_what_changed_after(tmp_path: Path) -> None:
    root = long_bot(tmp_path / "runs").root
    api = Api(ROOT, tmp_path / "runs")
    out = api.bot_saves("Buzz")
    assert [s["steps"] for s in out["saves"]] == SAVES[::-1], "newest first"
    assert [s["newest"] for s in out["saves"]] == [True] + [False] * 11
    by = {s["steps"]: s for s in out["saves"]}
    assert by[500 * M]["why"] == "anchor" and by[1000 * M]["why"] == "milestone" and by[1500 * M]["why"] == ""
    assert by[GOAL]["strength"] == {"rating": 322, "low": 289, "high": 355}
    assert by[500 * M]["strength"] == {"rating": 0.0}
    assert by[2000 * M]["changed"] == ["Goal 10 -> 40"]
    assert len(by[GOAL]["changed"]) == 2 and by[1500 * M]["changed"] == []
    assert by[GOAL]["bytes"] == sum(
        p.stat().st_size for p in (root / "checkpoints" / f"{GOAL:012d}").iterdir()
    )
    assert abs(by[GOAL]["made"] - (time.time() - 3600 * 5 * 7)) < 60
    assert out["total_bytes"] == sum(s["bytes"] for s in out["saves"])
    assert (out["set_aside"], out["unfinished"], out["blocked"]) == ([], "", "")


def test_going_back_and_putting_back_from_the_page_with_every_fact_asked_first(tmp_path: Path) -> None:
    root = long_bot(tmp_path / "runs").root
    api = Api(ROOT, tmp_path / "runs")
    every, today = parts(root), (root / "settings.toml").read_text(encoding="utf-8")
    plan = api.go_back_plan("Buzz", GOAL)
    assert (plan["to"], plan["from"], plan["steps"], plan["saves"]) == (GOAL, 6000 * M, 3000 * M, 6)
    asked = plan["settings"]
    assert asked["differences"] == ["Exploration bonus (entropy) 0.01 -> 0.02", *asked["speed"]]
    assert asked["speed"] == ["Processor threads for the games 0 -> 3"], "named on its own"
    assert asked["today"] == asked["saved"] == "" and plan["others"] == [] and plan["made"]
    assert "Choose the settings" in api.go_back("Buzz", GOAL)["error"], "it never picks one itself"
    assert api.bot("Buzz")["newest_save"] == 6000 * M, "nothing moved by asking"

    done = api.go_back("Buzz", GOAL, "save")
    assert done["steps"] == GOAL
    b = api.bot("Buzz")
    assert (b["newest_save"], b["agent_steps"], b["status"], b["set_aside"]) == (GOAL, GOAL, "stopped", True)
    text = (root / "settings.toml").read_text(encoding="utf-8")
    assert "entropy = 0.01  # explores" in text and "weight = 40.0" in text and "threads = 0" in text
    out = api.bot_saves("Buzz")
    assert out["saves"][0]["steps"] == GOAL and out["saves"][0]["changed"] == [], "the change went along"
    assert out["saves"][0]["why"] == "kept"
    (aside,) = out["set_aside"]
    assert (aside["to"], aside["from"], aside["saves"], aside["can"]) == (GOAL, 6000 * M, 6, True)
    assert aside["bytes"] == out["aside_bytes"] > 0
    points = api.bot_charts("Buzz", "all", ["reward_per_step"])["series"]["reward_per_step"]
    assert points[-1][0] == GOAL, "the charts end there"

    back = api.go_back_plan("Buzz", 0, aside["id"])
    assert (back["to"], back["from"], back["since"], back["saves"]) == (GOAL, 6000 * M, 0, 6)
    assert back["settings_change"] and not back["settings_kept"], (
        "that save's own, untouched: nothing to keep"
    )
    with (root / "settings.toml").open("a", encoding="utf-8") as file:
        file.write("# mine\n")
    assert api.go_back_plan("Buzz", 0, aside["id"])["settings_kept"]
    done = api.put_training_back("Buzz", aside["id"])
    assert done == {"put_back": aside["id"], "since": "", "steps": 6000 * M, "left": ""}
    assert (root / "settings.toml").read_text(encoding="utf-8") == today and parts(root) == every
    assert api.bot_saves("Buzz")["set_aside"] == []
    (kept,) = (root / "set-aside").glob("replaced-*/settings.toml")
    assert kept.read_text(encoding="utf-8") == text + "# mine\n"


@pytest.mark.parametrize("elsewhere", [False, True])
def test_the_charts_show_the_training_that_was_put_back(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, elsewhere: bool
) -> None:
    """The page had read the rows of the training that goes: metrics.csv then holds other rows and more of
    them, and is still the same file. `elsewhere`: `nitro resume` finished it in a process of its own."""
    folder = long_bot(tmp_path / "runs")
    api = Api(ROOT, tmp_path / "runs")

    def shown() -> Any:
        reward = api.bot_charts("Buzz", "all", ["reward_per_step"])["series"]["reward_per_step"]
        return reward, bots.metrics(folder).last

    first = shown()
    ident = api.go_back("Buzz", GOAL, "today")["id"]
    with folder.metrics.open("a", newline="", encoding="utf-8") as file:
        file.writelines(f"{200 + k},{GOAL + k * 125 * M},-0.045,398765.4321\r\n" for k in range(1, 5))
    write_save(folder, GOAL + 500 * M)
    chart, row = shown()  # the chart's last point is the mean of its newest rounds
    assert chart[-1][0] == GOAL + 500 * M and row[2] == "-0.045"
    if elsewhere:

        def off(*args: Any) -> None:
            raise Crash

        with crash_at(0, folder.root), monkeypatch.context() as patch:
            patch.setattr(goback, "_join_log", off)
            goback.put_back(folder.root, ident)
        assert "Putting back" in goback.unfinished(folder.root)
        code = "import sys, pathlib; from nitro import goback; goback.finish(pathlib.Path(sys.argv[1]))"
        subprocess.run([sys.executable, "-c", code, str(folder.root)], check=True)
    else:
        assert "error" not in api.put_training_back("Buzz", ident)
    assert shown() == first


def test_it_is_refused_while_the_bot_is_in_use_and_says_why(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    folder = long_bot(tmp_path / "runs")
    api = Api(ROOT, tmp_path / "runs")

    def refused(words: str) -> None:
        assert words in api.bot_saves("Buzz")["blocked"]
        assert words in api.go_back("Buzz", GOAL, "today")["error"]
        assert words in api.go_back_plan("Buzz", GOAL)["error"]
        assert words in api.put_training_back("Buzz", "x")["error"]

    api.stage("Buzz", "ppo.entropy", "0.03")
    refused("has changes waiting: apply or discard them first")
    api.discard("Buzz")
    marker = folder.root / "running.json"
    marker.write_text(json.dumps({"pid": os.getpid(), "command": ["resume"]}))
    refused("is training: stop it first")
    marker.unlink()
    with monkeypatch.context() as patch:
        patch.setattr(api, "_busy", lambda name: "it is busy", raising=False)
        refused("is busy with something you started")
    sleeping = [sys.executable, "-c", "import time; time.sleep(60)"]
    job = Job(*ladder_page.JOB, sleeping, tmp_path / "console.log", subprocess.Popen(sleeping))
    try:
        monkeypatch.setattr(api._jobs, "get", lambda *key: job if key == ladder_page.JOB else None)
        refused("The ladder is playing matches")
    finally:
        job.process.kill()
        job.process.wait()
    monkeypatch.undo()
    assert api.bot_saves("Buzz")["blocked"] == ""


def test_other_bots_that_name_a_save_that_goes_are_named(tmp_path: Path) -> None:
    runs = tmp_path / "runs"
    long_bot(runs)
    for name, at in (("Late", 5000 * M), ("Early", 1000 * M)):
        file = tmp_path / f"{name}.toml"
        file.write_text(TEXT + f'\n[start_from]\nenabled = true\nrun = "Buzz"\nat = {at}\n', encoding="utf-8")
        RunFolder.create(runs, name, file)
    assert sorted(Api(ROOT, runs).go_back_plan("Buzz", GOAL)["others"]) == ["Late"]


def test_a_renamed_bots_set_aside_training_is_still_its_own(tmp_path: Path) -> None:
    runs = tmp_path / "runs"
    root = make(runs).root
    entries = [ladder.Entry("Buzz@3.2k", "save", run="Buzz", steps=3200)]
    ladder.write(runs / ladder.FILE, ladder.Ladder(entries, []))
    api = Api(ROOT, runs)
    ident = api.go_back("Buzz", 1280)["id"]
    settings = json.loads((root / "run.json").read_text())["settings_dir"]
    assert api.rename_bot("Buzz", "Fuzz") == {"renamed": "Fuzz"}
    table = ladder.read(runs / ladder.FILE)
    assert [e.run for e in table.entries] == [f"Fuzz/set-aside/{ident}"]
    home = RunFolder(runs / "Fuzz" / "set-aside" / ident)
    assert json.loads(home.info.read_text())["settings_dir"] == settings.replace("Buzz", "Fuzz")
    assert home.load_settings(home.load_latest()).ppo.entropy == 0.01
    assert api.put_training_back("Fuzz", ident)["steps"] == 3200
    assert [e.run for e in ladder.read(runs / ladder.FILE).entries] == ["Fuzz"]


def test_nothing_is_applied_while_it_goes_back_or_waits_to_be_finished(tmp_path: Path) -> None:
    runs = tmp_path / "runs"
    root = make(runs).root
    api = Api(ROOT, runs)
    api.stage("Buzz", "ppo.entropy", "0.03")
    before = (root / "settings.toml").read_bytes()
    marker = root / "running.json"
    marker.write_text(json.dumps({"pid": os.getpid(), "command": [goback.COMMAND]}))
    assert "wait a moment" in api.apply("Buzz")["error"]
    assert "wait a moment" in api.start("Buzz")["error"]
    b = api.bot("Buzz")
    assert "error" not in b, b["error"]
    assert b["going_back"] and b["status"] == "stopped"
    marker.unlink()
    with crash_at(75, root):
        goback.go_back(root, 1280)
    assert "was cut short: finish that first" in api.apply("Buzz")["error"]
    assert (root / "settings.toml").read_bytes() == before
    assert api.bot_saves("Buzz")["unfinished"].startswith("Going back to its save at 1.3K steps")
    assert api.finish_going_back("Buzz")["finished"].endswith("finished now")
    assert api.apply("Buzz")["applied"] == 1


def test_the_list_and_going_back_load_no_pytorch(tmp_path: Path) -> None:
    make(tmp_path / "runs")
    code = (
        "import sys; from pathlib import Path; from nitro.dashboard.api import Api; "
        "api = Api(Path(sys.argv[1]), Path(sys.argv[2])); api.go_back_plan('Buzz', 1280); "
        "ident = api.go_back('Buzz', 1280, 'today')['id']; "
        "assert len(api.bot_saves('Buzz')['set_aside']) == 1; api.go_back_plan('Buzz', 0, ident); "
        "assert api.put_training_back('Buzz', ident)['steps'] == 3200; "
        "print(sorted(m for m in sys.modules if m.split('.')[0] == 'torch'))"
    )
    done = subprocess.run([sys.executable, "-c", code, str(ROOT), str(tmp_path / "runs")],
                          capture_output=True, text=True, encoding="utf-8")  # fmt: skip
    assert done.returncode == 0 and done.stdout.strip() == "[]", done.stdout + done.stderr


# ---------- the page ----------
def opened(browser: Any, api: Api, errors: list[str], theme: str, **options: Any) -> Any:
    tab = browser.new_page(**{"viewport": {"width": 1280, "height": 900}, **options})
    tab.on("pageerror", lambda e: errors.append(str(e)))
    tab.expose_function("__py", lambda method, args: getattr(api, method)(*args))
    tab.add_init_script("window.__testApi = new Proxy({}, {get: (t, m) => (...a) => window.__py(m, a)});")
    tab.goto("about:blank")
    tab.set_content(app.page(api))
    tab.evaluate(f"document.documentElement.dataset.theme = '{theme}'")
    return tab


@pytest.mark.parametrize("theme", ["dark", "light"])
def test_the_page_goes_back_and_puts_back(tmp_path: Path, theme: str) -> None:
    sync_api = playwright_or_skip()
    root = long_bot(tmp_path / "runs").root
    api, errors = Api(ROOT, tmp_path / "runs"), []
    shots = os.environ.get("NITRO_SCREENSHOTS")

    def shot(tab: Any, name: str) -> None:
        if shots:
            tab.screenshot(path=str(Path(shots) / f"saves_{name}_{theme}.png"))

    with sync_api.sync_playwright() as p:
        browser = open_chromium(p)
        try:
            tab = opened(browser, api, errors, theme)
            tab.click("#main [data-bot=Buzz]")
            tab.wait_for_selector("#ov-saves [data-save]")
            assert tab.locator("#ov-saves [data-save]").count() == 6
            assert "it is here" in tab.inner_text(f"[data-save='{6000 * M}']").lower()
            tab.click("text=Show all 12")
            assert tab.locator("#ov-saves [data-save]").count() == 12
            row = tab.inner_text(f"[data-save='{2000 * M}']")
            assert "Changed after this save: Goal 10 → 40" in row and "Strength 190 (157 to 223)" in row
            open_tool(tab, "saves")
            tab.wait_for_timeout(200)
            assert tab.locator("#ov-saves h2").bounding_box()["y"] < 200, "the tool scrolls to the list"
            shot(tab, "list")

            tab.click(f"[data-save='{GOAL}'] [data-act=save-back]")
            tab.wait_for_selector("text=Which settings should it train with?")
            words = tab.inner_text(".modal")
            assert "is set aside, not deleted" in words and "3.00B steps, 6 saves" in words
            assert "undoes your speed settings" in words and tab.is_disabled("#sv-go")
            shot(tab, "ask")
            tab.check("input[name=sv-settings][value=save]")
            assert tab.is_enabled("#sv-go")
            tab.click("#sv-go")
            tab.wait_for_selector("text=Buzz is back at 3.00B steps")
            tab.wait_for_selector("[data-aside]")
            assert [int(p.name) for p in RunFolder(root).complete_checkpoints()][-1] == GOAL
            assert "3.00B" in tab.inner_text(".bothead") and tab.is_enabled("[data-act=start]")
            shot(tab, "after")
            tab.locator("#ov-saves").scroll_into_view_if_needed()
            assert "3.00B to 6.00B" in tab.inner_text("[data-aside]")
            tab.evaluate("deleteModal()")
            assert "the training you went back from (its set-aside folder)" in tab.inner_text(".modal")
            tab.click("text=Keep it")

            tab.click(
                f"[data-save='{2000 * M}'] [data-act=save-back]"
            )  # that save has the settings of today but the weight
            tab.wait_for_selector("#sv-go")
            tab.click("text=Stay here")
            tab.click("[data-aside] [data-act=save-return]")
            tab.wait_for_selector("text=It has trained nothing since you went back")
            shot(tab, "return")
            tab.click("[data-act=save-return-go]")
            tab.wait_for_selector("text=Buzz is at 6.00B steps again.")
            tab.wait_for_selector(f"[data-save='{6000 * M}']")
            assert tab.locator("[data-aside]").count() == 0
        finally:
            browser.close()
    assert errors == []


def test_the_page_says_why_not_and_finishes_what_was_cut_short(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    sync_api = playwright_or_skip()
    monkeypatch.setattr(goback, "_PAUSE", 0.0)
    root = long_bot(tmp_path / "runs").root
    api, errors = Api(ROOT, tmp_path / "runs"), []
    marker = root / "running.json"
    marker.write_text(json.dumps({"pid": os.getpid(), "command": ["resume"], "started": time.time()}))
    with sync_api.sync_playwright() as p:
        browser = open_chromium(p)
        try:
            tab = opened(browser, api, errors, "dark")
            tab.click("#main [data-bot=Buzz]")
            tab.click("[data-act=saves-all]")
            tab.click(f"[data-save='{GOAL}'] [data-act=save-back]")
            assert "It saves and stops first; then you choose" in tab.inner_text(".modal")
            tab.click("[data-act=save-back-stop]")  # nothing here ends for it: `marker` goes by hand
            tab.wait_for_selector(".modal >> text=Waiting for Buzz to save and stop")
            assert RunFolder(root).kept_words(root / "checkpoints" / f"{GOAL:012d}") == "", "not pushed out"
            assert (root / "stop.request").is_file()
            marker.unlink()
            tab.wait_for_selector("#sv-go")
            tab.click("text=Stay here")
            tab.evaluate("refreshBot()")
            tab.wait_for_selector(f"[data-save='{GOAL}'] [data-act=save-back]:not([disabled])")

            (folder := RunFolder(root)).checkpoints.joinpath(f"{GOAL:012d}", "state.pt").write_bytes(b"cut")
            tab.click(f"[data-save='{GOAL}'] [data-act=save-back]")
            tab.wait_for_selector("[data-refused]")
            assert "Pick another one" in tab.inner_text("[data-refused]")
            tab.click(".modal .foot button")
            assert len(folder.complete_checkpoints()) == 12

            tab.click(f"[data-save='{4000 * M}'] [data-act=save-back]")
            tab.wait_for_selector("#sv-go")
            with monkeypatch.context() as patch:
                refuse(patch, f"checkpoints/{5000 * M:012d}")
                assert tab.locator(".modal input").count() == 0, (
                    "today's settings are that save's: no question"
                )
                tab.click("#sv-go")
                tab.wait_for_selector("#sv-error .err")
            said = tab.inner_text("#sv-error")
            assert "could not be moved" in said and "Nothing was changed." in said
            assert tab.inner_text("#sv-go").lower() == "go back" and len(folder.complete_checkpoints()) == 12
            tab.click("text=Stay here")

            with crash_at(60, root):
                goback.go_back(root, 2000 * M, "today")
            assert (root / goback.JOURNAL).exists()
            tab.evaluate("S.saves = null; refreshBot()")
            tab.wait_for_selector("[data-unfinished]")
            assert "was cut short" in tab.inner_text("[data-unfinished]")
            tab.click("[data-act=saves-finish]")
            tab.wait_for_selector("text=finished now")
            tab.wait_for_selector("[data-aside]")
            assert not (root / goback.JOURNAL).exists()
        finally:
            browser.close()
    assert errors == []


def test_the_page_says_what_does_not_come_back_what_stays_and_where_wandb_goes_on(tmp_path: Path) -> None:
    sync_api = playwright_or_skip()
    root = long_bot(tmp_path / "runs").root
    api, errors = Api(ROOT, tmp_path / "runs"), []
    with (root / "settings.toml").open("a", encoding="utf-8") as file:
        file.write("\n[wandb]\nenabled = true\n")
    (root / "wandb_run.json").write_text('{"id": "abc", "sent_until": 5}')
    with sync_api.sync_playwright() as p:
        browser = open_chromium(p)
        try:
            tab = opened(browser, api, errors, "dark")
            tab.click("#main [data-bot=Buzz]")
            tab.click("[data-act=saves-all]")
            tab.click(f"[data-save='{GOAL}'] [data-act=save-back]")
            tab.wait_for_selector("#sv-go")
            assert "On W&B it goes on in a new run" in tab.inner_text(".modal")
            tab.check("input[name=sv-settings][value=today]")
            tab.click("#sv-go")
            tab.wait_for_selector("[data-aside]")
            (home,) = (root / "set-aside").iterdir()
            (home / "my notes.txt").write_text("mine")
            shutil.rmtree(home / "checkpoints" / f"{6000 * M:012d}")  # for its space
            tab.click("[data-aside] [data-act=save-return]")
            tab.wait_for_selector("[data-act=save-return-go]")
            words = tab.inner_text(".modal")
            assert "Not in its set-aside folder any more, so not coming back: 1 save." in words
            assert (
                "goes on from 5.50B steps" in words and "On W&B it goes on in the run it had then." in words
            )
            tab.click("[data-act=save-return-go]")
            tab.wait_for_selector("text=Buzz is at 5.50B steps again.")
            assert f"you put in its set-aside folder are still there: {home}" in tab.inner_text("#toasts")
            assert [p.name for p in home.iterdir()] == ["my notes.txt"]
        finally:
            browser.close()
    assert errors == []


@pytest.mark.parametrize("width", [840, 1000])
def test_the_list_fits_a_narrow_window(tmp_path: Path, width: int) -> None:
    sync_api = playwright_or_skip()
    long_bot(tmp_path / "runs")
    api, errors = Api(ROOT, tmp_path / "runs"), []
    with sync_api.sync_playwright() as p:
        browser = open_chromium(p)
        try:
            tab = opened(browser, api, errors, "light", viewport={"width": width, "height": 640})
            tab.click("#main [data-bot=Buzz]")
            tab.wait_for_selector("#ov-saves [data-save]")
            assert tab.evaluate("document.documentElement.scrollWidth <= window.innerWidth")
            tab.click(f"[data-save='{4000 * M}'] [data-act=save-back]")
            tab.wait_for_selector("#sv-go")
            box = tab.locator(".modal").bounding_box()
            assert box["x"] >= 0 and box["x"] + box["width"] <= width and box["height"] <= 640
        finally:
            browser.close()
    assert errors == []
