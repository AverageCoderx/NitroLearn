"""Check this PC also looks at the bots, their folder and NitroLearn's own files: what is damaged is named
with its button, and looking changes nothing."""

from __future__ import annotations

import json
import shutil
from pathlib import Path
from typing import Any

import pytest

from nitro.dashboard import bots, checks, self_check
from nitro.dashboard.api import Api
from test_dashboard import ROOT, TINY, make_bot
from test_dashboard_moving import opened

SAVE = next((ROOT / "tests" / "fixtures" / "saves").rglob("state.pt"))


def bot(runs: Path, name: str, saves: int = 2, text: str = TINY) -> Path:
    folder = make_bot(runs, name, text, saves=saves)
    for save in folder.complete_checkpoints():
        shutil.copyfile(SAVE, save / "state.pt")
    return folder.root


def rows(runs: Path, project: Path = ROOT) -> dict[str, dict[str, Any]]:
    return {row["name"]: row for row in self_check.look(project, runs)}


def everything(runs: Path) -> dict[str, bytes]:
    return {str(p): p.read_bytes() for p in runs.rglob("*") if p.is_file()}


def test_each_damaged_bot_is_named_with_its_button_and_nothing_is_changed(tmp_path: Path) -> None:
    runs = tmp_path / "runs"
    bot(runs, "fine")
    bot(runs, "typo", text=TINY + "\nthis is no line\n")
    newest = sorted((bot(runs, "cut") / "checkpoints").iterdir())[-1] / "state.pt"
    newest.write_bytes(newest.read_bytes()[:2000])
    for save in (bot(runs, "lost") / "checkpoints").iterdir():
        (save / "state.pt").write_bytes(b"\0" * 100)
    (bot(runs, "torn") / "run.json").unlink()
    before = everything(runs)
    found = rows(runs)
    assert everything(runs) == before
    assert found["Your bots folder"]["state"] == found["NitroLearn's own files"]["state"] == "ok"
    assert found["Your bots"]["message"].startswith("1 bot has")
    assert "goes on from the one before, at 1,000 steps" in found["Bot cut"]["message"]
    assert "All of its 2 saves are damaged" in found["Bot lost"]["message"]
    assert [a["do"] for a in found["Bot lost"]["actions"]] == ["set_aside_saves"]
    assert found["Bot torn"]["actions"][0]["do"] == "repair_bot"
    assert found["Bot typo"]["actions"] and "Bot fine" not in found
    assert {row["state"] for name, row in found.items() if name.startswith("Bot ")} == {"warning"}


def test_many_damaged_bots_do_not_fill_the_page(tmp_path: Path) -> None:
    for i in range(self_check.BOTS_SHOWN + 3):
        bot(tmp_path / "runs", f"b{i}", saves=0, text="oops")
    found = rows(tmp_path / "runs")
    assert sum(name.startswith("Bot ") for name in found) == self_check.BOTS_SHOWN
    assert "with 3 more: " in found["More bots"]["message"]


def test_a_folder_that_cannot_be_written_or_is_copied_to_the_internet_is_said(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    assert rows(tmp_path / "none")["Your bots folder"]["state"] == "ok"
    runs = tmp_path / "OneDrive - Home" / "runs"
    runs.parent.mkdir()
    bot(runs, "one")
    said = rows(runs)["Your bots folder"]
    assert said["state"] == "warning" and "OneDrive - Home" in said["message"]

    def refused(*_: Any) -> int:
        raise PermissionError(13, "Permission denied", str(runs / ".check"))

    monkeypatch.setattr(Path, "write_bytes", refused)
    said = rows(runs)["Your bots folder"]
    assert said["state"] == "problem" and "cannot write" in said["message"] and "read-only" in said["message"]


def test_nitrolearns_own_damaged_files_offer_the_repair(tmp_path: Path) -> None:
    (tmp_path / "configs").mkdir()
    (tmp_path / "configs" / "a.toml").write_text("a = 1\n", encoding="utf-8")
    assert rows(tmp_path / "runs", tmp_path)["NitroLearn's own files"]["state"] == "ok"
    (tmp_path / "configs" / "a.toml").write_bytes(b"\0" * 6)
    said = rows(tmp_path / "runs", tmp_path)["NitroLearn's own files"]
    assert said["state"] == "problem" and said["details"] == "configs/a.toml"
    assert [a["do"] for a in said["actions"]] == ["repair"]


def test_the_page_gets_them_after_the_pcs_own_checks(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    bot(tmp_path / "runs", "typo", text="oops")
    own = {"name": "Python", "status": "OK", "detail": "3.11"}
    report = checks.read(json.dumps({"checks": [own], "verdict": "All required checks passed."}))
    monkeypatch.setattr(checks, "run", lambda _: report)
    out = Api(ROOT, tmp_path / "runs").check_pc()
    assert out["checks"][0]["name"] == "Python" and out["checks"][-1]["name"].startswith("Nitro")
    assert (out["problems"], out["warnings"]) == (0, 1) and out["verdict"] == "All required checks passed."
    broken = self_check._row("x", "problem", "it is broken")
    assert "keeps NitroLearn from working" in checks.joined(report, [broken])["verdict"]
    monkeypatch.setattr(checks, "run", lambda _: {"error": "stopped"})
    assert Api(ROOT, tmp_path / "runs").check_pc() == {"error": "stopped"}
    assert not bots.listed_settings(bots.RunFolder(tmp_path / "runs" / "typo"))[0]


def test_one_press_repairs_what_nobody_has_to_decide(tmp_path: Path) -> None:
    runs = tmp_path / "runs"
    for name in ("empty", "lost", "torn"):
        bot(runs, name)
    (runs / "empty" / "settings.toml").write_bytes(b"")
    (runs / "lost" / "run.json").unlink()
    (runs / "torn" / "run.json").write_bytes(b"[1]")
    bot(runs, "typo", text=TINY + "\nthis is no line\n")
    before = {k: v for k, v in everything(runs).items() if "checkpoints" in k or "typo" in k}
    api = Api(ROOT, runs)
    assert sum(row.get("by_itself", False) for row in self_check.look(ROOT, runs)) == 3
    out = api.mend_bots()
    assert sorted(out["mended"]) == ["empty", "lost", "torn"] and out["left"] == {}
    problems = {b["name"]: b["problem"] for b in api.home()["bots"]}
    assert [name for name, why in problems.items() if why] == ["typo"], "a mistake is its owner's to decide"
    assert everything(runs).items() >= before.items(), "no save and no other bot is touched"
    assert [p.read_bytes() for p in (runs / "torn").glob("run-damaged-*.json")] == [b"[1]"]
    assert api.mend_bots() == {"mended": [], "left": {}}


def test_the_page_offers_one_button_for_several_bots(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    runs = tmp_path / "runs"
    for name in ("a", "b"):
        bot(runs, name)
    own = {"name": "Python", "status": "OK", "detail": "3.11"}
    report = checks.read(json.dumps({"checks": [own], "verdict": "All required checks passed."}))
    monkeypatch.setattr(checks, "run", lambda _: report)
    with opened(Api(ROOT, runs), []) as tab:
        for name in ("a", "b"):
            (runs / name / "run.json").unlink()
        tab.click(".nav [data-go=doctor]")
        tab.click("[data-act=doctor-mend] >> text=Repair all 2 bots")
        tab.wait_for_selector(".toast >> text=2 bots are repaired")
        tab.wait_for_selector(".check-row >> text=2 bots have settings")
        assert tab.locator("[data-act=doctor-mend]").count() == 0


def test_on_a_full_disk_the_biggest_bots_are_named_with_a_button(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    runs = tmp_path / "runs"
    for name, size in (("big", 3 * 1024**3), ("small", 5_000)):
        save = make_bot(runs, name, saves=1).checkpoints / "000000001000" / "state.pt"
        with save.open("wb") as file:
            file.truncate(size)  # takes no room here
    free = {"gb": 500.0}
    usage = shutil.disk_usage(runs)
    monkeypatch.setattr(
        self_check.shutil, "disk_usage", lambda path: usage._replace(free=int(free["gb"] * 1024**3))
    )
    row = next(self_check._room(runs))
    assert row["state"] == "ok" and row["message"] == "Together 3.0 GB. The biggest: big 3.0 GB, small 0 MB."
    free["gb"] = 6.0
    row = next(self_check._room(runs))
    assert row["state"] == "note" and [a["bot"] for a in row["actions"]] == ["big"]
    assert row["actions"][0]["do"] == "open_wish" and "newest always stays" in row["fix"]
    monkeypatch.setattr(self_check, "COUNT_SECONDS", 0.0)
    assert "at least" in next(self_check._room(runs))["message"], "it says so when it stopped counting"
    assert list(self_check._room(tmp_path / "none")) == []
