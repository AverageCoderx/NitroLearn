"""The Bots page with many bots: folders in the list, and several bots at once."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

from nitro.dashboard import bot_folders
from nitro.dashboard.api import Api
from test_dashboard import ROOT, make_bot
from test_dashboard_moving import opened


def many(runs: Path, count: int = 12) -> Api:
    for i in range(count):
        make_bot(runs, f"bot-{i:02d}")
    return Api(ROOT, runs)


def test_folders_follow_a_renamed_bot_and_leave_with_a_deleted_one(tmp_path: Path) -> None:
    runs = tmp_path / "runs"
    api = many(runs, 3)
    said = api.put_in_folder(["bot-00", "bot-01", "no-such-bot"], "  Old   ones ")
    assert (
        said == {"folders": {"bot-00": "Old ones", "bot-01": "Old ones"}}
        and api.home()["folders"] == said["folders"]
    )
    assert api.rename_bot("bot-00", "best")["renamed"] and api.delete_bot("bot-01")["deleted"]
    assert api.home()["folders"] == {"best": "Old ones"}
    make_bot(runs, "bot-01")
    assert "bot-01" not in api.home()["folders"], "a new bot of a deleted one's name starts in none"
    assert "at most 40" in api.put_in_folder(["best"], "x" * 41)["error"]
    assert api.put_in_folder(["best"], "") == {"folders": {}}
    file = runs / ".dashboard" / bot_folders.FILE
    file.write_bytes(b"\0\1 not json")
    assert api.home()["folders"] == {} and api.put_in_folder(["best"], "New")["folders"] == {"best": "New"}
    assert list(file.parent.glob("bot-folders-damaged*")), "a damaged one is kept, not written over"


def test_a_folder_shuts_and_a_search_looks_into_it(tmp_path: Path) -> None:
    api = many(tmp_path / "runs")
    api.put_in_folder(["bot-03", "bot-04"], "Old")
    with opened(api, []) as tab:
        assert tab.locator(".botcard").count() == 12
        tab.click(".g-turn >> text=Old")
        assert tab.locator(".botcard").count() == 10 and "2 bots" in tab.text_content(".g-folder")
        tab.wait_for_function("!S.garageLoading")
        tab.evaluate("refreshPage()")
        assert tab.locator(".botcard").count() == 10, "it stays shut"
        tab.fill("#g-find", "bot-04")
        assert tab.locator(".botcard").get_attribute("data-bot") == "bot-04"
    kept = json.loads((tmp_path / "runs" / ".dashboard" / "prefs.json").read_text(encoding="utf-8"))
    assert kept["garage_shut"] == ["Old"]


def test_several_bots_are_moved_and_deleted_at_once(tmp_path: Path) -> None:
    runs = tmp_path / "runs"
    with opened(many(runs), []) as tab:
        tab.click("#g-several")
        assert tab.is_disabled("#gp-delete") and tab.is_disabled("#gp-stop")
        for name in ("bot-01", "bot-02", "bot-05"):
            tab.check(f"#pick-{name}")
        tab.evaluate("refreshPage()")
        assert "3 chosen" in tab.text_content("#g-pickbar") and tab.is_checked("#pick-bot-05")
        tab.click("#gp-folder")
        tab.fill("#gp-name", "Tries")
        tab.click("[data-act=folder-go]")
        tab.wait_for_selector(".g-folder >> text=Tries")
        assert tab.locator(".g-pick").count() == 0 and bot_folders.read(runs)["bot-05"] == "Tries"
        tab.click("#g-several")
        tab.fill("#g-find", "bot-0")
        tab.click("#gp-all")
        assert "10 chosen" in tab.text_content("#g-pickbar"), "all that the search shows"
        tab.uncheck("#pick-bot-09")
        tab.click("#gp-delete")
        tab.click("#gp-go")
        tab.wait_for_selector(".toast >> text=9 bots deleted.")
    assert sorted(p.name for p in runs.iterdir() if p.name[0] != ".") == ["bot-09", "bot-10", "bot-11"]


def test_with_a_few_bots_the_list_stays_plain(tmp_path: Path) -> None:
    with opened(many(tmp_path / "runs", 3), []) as tab:
        assert (
            tab.locator("#g-several, .g-folder, .g-pick").count() == 0
            and tab.locator(".botcard").count() == 3
        )


def test_a_narrow_list_still_shows_whole_names(tmp_path: Path) -> None:
    runs = tmp_path / "runs"
    make_bot(runs, "kickoff-king", saves=1)
    make_bot(runs, "air-dribble-lab")
    with opened(Api(ROOT, runs), []) as tab:
        for width in (900, 640, 390):
            tab.set_viewport_size({"width": width, "height": 540})
            whole = "e => e.scrollWidth <= e.clientWidth + 1"
            assert tab.evaluate(f"[...document.querySelectorAll('.bay .name')].every({whole})"), width
            assert tab.evaluate("document.documentElement.scrollWidth") <= width


def names(tab: Any) -> list[str]:
    found: list[str] = tab.evaluate("shownNames()")
    return found


def test_folders_stand_on_top_and_can_be_renamed_and_taken_away(tmp_path: Path) -> None:
    api = many(tmp_path / "runs")
    api.put_in_folder(["bot-03", "bot-04"], "Old")
    with opened(api, []) as tab:
        assert sorted(names(tab)[:2]) == ["bot-03", "bot-04"], "a folder is not under every other bot"
        tab.click("[data-act=folder-edit]")
        tab.fill("#gfn", "Best")
        tab.click("[data-act=folder-name]")
        tab.wait_for_selector(".g-turn >> text=Best")
        tab.click("[data-act=folder-edit]")
        tab.click("[data-act=folder-away]")
        tab.wait_for_selector(".g-folder", state="detached")
        assert tab.locator(".botcard").count() == 12
    assert api.home()["folders"] == {}


def test_choosing_takes_what_is_seen_and_says_what_is_not(tmp_path: Path) -> None:
    with opened(many(tmp_path / "runs"), []) as tab:
        tab.select_option("#g-sort", "name")
        tab.click("#g-several")
        tab.click(".botcard[data-bot=bot-11] .bay")  # the row chooses, it does not open the bot
        assert tab.evaluate("S.view") == "home" and tab.is_checked("#pick-bot-11")
        tab.fill("#g-find", "bot-0")
        assert "1 of them not in sight" in tab.text_content("#g-pickbar")
        tab.click("#gp-all")
        assert "10 chosen" in tab.text_content("#g-pickbar") and "in sight" not in tab.text_content(
            "#g-pickbar"
        )
        tab.click(".botcard[data-bot=bot-02] .bay")
        tab.click(".botcard[data-bot=bot-05] .bay", modifiers=["Shift"])
        assert tab.evaluate("[...S.picked].sort().join()") == ",".join(
            f"bot-{i:02d}" for i in (0, 1, 6, 7, 8, 9)
        ), "with Shift every row between the two"


def test_the_list_sorts_by_room_on_the_disk_and_by_strength(tmp_path: Path) -> None:
    runs = tmp_path / "runs"
    api = many(runs)
    (runs / "bot-05" / "big.bin").write_bytes(b"x" * 3_000_000)
    found = api.bot_measures()
    assert found["bytes"]["bot-05"] > 3_000_000 and set(found["bytes"]) == {f"bot-{i:02d}" for i in range(12)}
    assert found["strength"] == {}
    api.bot_measures = lambda: found | {"strength": {"bot-07": 1100, "bot-02": 900}}  # type: ignore[method-assign]
    with opened(api, []) as tab:
        tab.select_option("#g-sort", "room")
        tab.wait_for_selector(".botcard[data-bot=bot-05] >> text=3 MB on the disk")
        assert names(tab)[0] == "bot-05"
        tab.select_option("#g-sort", "strength")
        tab.wait_for_selector(".botcard[data-bot=bot-07] >> text=Ladder rating 1100")
        assert names(tab)[:2] == ["bot-07", "bot-02"]
        assert "No Ladder matches yet" in tab.text_content(".botcard[data-bot=bot-01]")


def test_only_the_capitals_of_a_name_change(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    runs = tmp_path / "runs"
    make_bot(runs, "nova", saves=1)
    api = Api(ROOT, runs)
    there, same = Path.exists, Path.samefile

    def exists(self: Path, **more: Any) -> bool:  # as Windows answers: capitals make no other name
        return there(self, **more) or (self.parent == runs and there(runs / self.name.lower()))

    monkeypatch.setattr(Path, "exists", exists)
    monkeypatch.setattr(Path, "samefile", lambda a, b: str(a).lower() == str(b).lower() or same(a, b))
    assert api.rename_bot("nova", "Nova") == {"renamed": "Nova"}
    assert [p.name for p in runs.iterdir() if p.name[0] != "."] == ["Nova"]
