"""Play a match on a bot's page: what the form offers and refuses, the command, the way to the kick-off, the
score, the reason when it did not start. The match itself: tests/test_rlbot_match.py."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path
from typing import Any

import pytest

from browser import open_bot, open_chromium, open_tool, playwright_or_skip
from nitro import rlbot_match
from nitro.dashboard import matches
from nitro.dashboard.api import Api
from nitro.dashboard.jobs import Job
from test_dashboard_bot import TINY, make_bot, opened, rlbot_bot, train


def test_the_command_and_what_it_refuses(tmp_path: Path) -> None:
    project, runs = tmp_path / "project", tmp_path / "runs"
    make_bot(runs, "racer", saves=1)
    make_bot(runs, "fresh")
    make_bot(
        runs,
        "both",
        TINY.replace("[env]\n", "[env]\nteam_size = 2\nteam_sizes = [1, 2]\nobs_team_size = 2\n").replace(
            "num_arenas = 2", "num_arenas = 4"
        ),
        saves=1,
    )
    make_bot(runs, "alone", TINY.replace("[env]\n", "[env]\nopponents = false\n"), saves=1)
    api = Api(project, runs)

    def asked(bot: str, **options: Any) -> str:
        out = api.tool_command(bot, "match", options)
        return out.get("error") or out["blocked"] or out["command"].split(" --versus ")[1]

    usual = "you --size 1 --team blue --minutes 5 --map Stadium_P --launcher auto"
    assert asked("racer") == usual
    assert asked("racer", minutes=0, versus="bot", rival="both").startswith("bot:both --size 1")
    assert asked("both", size=2, versus="psyonix:Pro").startswith("psyonix:Pro --size 2")
    assert "plays 1v1 only" in asked("racer", size=2)
    assert "no save yet" in asked("fresh") and "no save yet" in asked("racer", versus="bot", rival="fresh")
    assert "trains without an opponent" in asked("alone")
    assert "pick the other bot's folder" in asked("racer", versus="folder")
    assert "cannot play" in asked("racer", versus="folder", folder=str(tmp_path))
    assert "pick" in asked("racer", versus="psyonix:Cheater") and "pick" in asked("racer", map="../x")
    assert api.bot_tools("both")["match"]["sizes"] == [1, 2]
    assert "without an opponent" in api.bot_tools("alone")["match"]["refused"]


def test_a_bot_that_trains_pauses_for_the_match(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    project, runs = tmp_path / "project", tmp_path / "runs"
    train(make_bot(runs, "racer", saves=1))
    api = Api(project, runs)
    assert api.tool_command("racer", "match", {})["pauses"]
    assert "racer is training: stop it first" in api.tool_start("racer", "match", {})["error"]
    started: list[list[str]] = []

    def start(bot: str, kind: str, args: list[str], folder: Path) -> Job:
        started.append(args)
        return Job(bot, kind, [], folder / "console.log", subprocess.Popen([sys.executable, "-c", ""]))

    monkeypatch.setattr(api._jobs, "start", start)
    assert api.tool_start("racer", "match", {"pause": True})["started"]
    ((*around, first, bot),) = [args[: args.index("play-match") + 2] for args in started]
    assert around[0] == "paused" and (first, bot) == ("play-match", "racer")


def test_a_damaged_bot_folder_is_said_on_the_page(tmp_path: Path) -> None:
    project, runs = tmp_path / "project", tmp_path / "runs"
    make_bot(runs, "racer", saves=1)
    rlbot_bot(project, "racer")
    api = Api(project, runs)
    toml = project / "bots" / "racer" / "bot.toml"
    toml.write_bytes(toml.read_bytes().replace(b"\r\n", b"\n").replace(b"\n", b"\r\r\n"))
    assert "damaged, so RLBot cannot read it" in api.bot_tools("racer")["rlbot"]["problem"]


def going(api: Api, bot: Path, code: str) -> subprocess.Popen[bytes]:
    """A match's command that lives as long as `code` does."""
    from nitro.dashboard import tools

    process = subprocess.Popen([sys.executable, "-c", code])
    job = Job(bot.name, "match", [], bot / "console.log", process)
    api._tool_runs()[(bot.name, "match")] = tools._Run(job, "nitro play-match", 0, {"options": {"size": 1}})
    return process


def test_the_way_to_the_kick_off_the_score_and_the_reason(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    sync_api = playwright_or_skip()
    project, runs = tmp_path / "project", tmp_path / "runs"
    bot = make_bot(runs, "racer", saves=1).root
    monkeypatch.setattr(matches, "shops", lambda: ["Epic"])
    api = Api(project, runs)
    about = {"bot": "racer", "versus": "you", "you": 0, "team": 1, "size": 1, "minutes": 5}
    status = rlbot_match.Status(bot / rlbot_match.STATUS, about)
    status.step("game", "opening")
    errors: list[str] = []
    process = None
    with sync_api.sync_playwright() as p:
        browser = open_chromium(p)
        try:
            tab = opened(browser, api, errors, viewport={"width": 1366, "height": 900})
            open_bot(tab, "racer")
            open_tool(tab, "match")
            tab.wait_for_selector("[data-act=tool-go]:not([disabled])")
            assert tab.locator("[data-seg=opt-launcher]").count() == 0, "found: nothing to choose"
            tab.click("[data-seg=opt-versus] >> text=Rocket League's bot")
            assert "Its side" in tab.text_content("#tool-body") and tab.locator("text=Rookie").count() == 1
            tab.click("#tool-foot [data-close]")

            process = going(api, bot, "import time; time.sleep(120)")
            open_tool(tab, "match")
            tab.wait_for_selector(".ms-steps .now >> text=opening")
            assert tab.locator(".ms-steps .done").count() == 2
            status.phase, status.score, status.clock = "playing", [2, 1], 61
            status.warning = "racer is not moving."
            status.step("play")
            tab.wait_for_selector(".ms-clock >> text=1:01")
            assert "You are Blue, racer is Orange." in tab.text_content("#tool-body")
            assert tab.locator("#tool-body .banner.warn >> text=not moving").count() == 1
            tab.click("#tool-foot >> text=End the match")
            tab.wait_for_timeout(300)
            assert (bot / rlbot_match.STOP).exists() and process.poll() is None, "it closes RLBot itself"

            status.phase, status.warning = "ended", ""
            status.write()
            line = {"at": 1, "versus": "you", "you": True, "size": 1, "score": [1, 2], "steps": 1000}
            (bot / rlbot_match.RESULTS).write_text(json.dumps(line) + "\n", encoding="utf-8")
            process.kill()
            process.wait()
            going(api, bot, "").wait()
            tab.wait_for_selector(".verdict >> text=You won 2 to 1.")
            tab.wait_for_selector(".ms-played >> text=1 won, 0 lost")
            tab.click("#tool-foot [data-close]")

            status.phase, status.why = "failed", "Rocket League is open, but not through RLBot."
            status.actions = [rlbot_match.AGAIN]
            status.write()
            going(api, bot, "raise SystemExit(1)").wait()
            open_tool(tab, "match")
            tab.wait_for_selector(".trouble >> text=not through RLBot")
            assert tab.locator(".trouble >> text=Try again").count() == 1
            assert tab.locator(".ms-steps .failed").count() == 1
        finally:
            browser.close()
            if process is not None:
                process.kill()
                process.wait()
    assert errors == []
