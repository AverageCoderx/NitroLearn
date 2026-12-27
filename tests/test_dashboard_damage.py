"""A bot whose files are damaged, empty or gone: it stays on the list, says what is wrong with a button that
puts it right, never trains with settings nobody chose, and takes no other page down with it."""

from __future__ import annotations

import json
import shutil
from pathlib import Path
from typing import Any

import pytest

from nitro.dashboard import bots, jobs
from nitro.dashboard.api import Api
from test_dashboard import ROOT, TINY, make_bot

SCRAP = {
    "empty": b"",
    "nulls": b"\0" * 300,
    "not text": bytes(range(128, 256)),
    "a list": b"[1, 2]",
    "cut": b'{"a": 1, "b',
    "other words": b'{"record": {}, "what": 5, "at": "x"}',
}


def actions(said: dict[str, Any]) -> list[str]:
    return [a["do"] for a in said.get("problem_actions") or said.get("actions") or []]


@pytest.mark.parametrize("left", [b"", b"\0" * 4000, b"\xef\xbb\xbf\r\n"])
def test_an_empty_settings_file_is_no_bot_with_every_default(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, left: bytes
) -> None:
    folder = make_bot(tmp_path / "runs", "one", saves=1)
    monkeypatch.setattr(jobs, "spawn", lambda *_, **__: pytest.fail("it must not start"))
    folder.settings.write_bytes(left)
    api = Api(ROOT, tmp_path / "runs")
    shown = api.home()["bots"][0]
    assert shown["status"] == "problem" and shown["damaged"] and "is empty" in shown["problem"]
    assert "starter_settings" in actions(shown) and "repair_bot" not in actions(shown)
    said = api.start("one")
    assert "is empty" in said["error"] and "starter_settings" in actions(said)
    assert api.starter_settings("one") == {"restored": True}
    assert not api.home()["bots"][0]["problem"] and "3e-4" in folder.settings.read_text(encoding="utf-8")


def test_a_bot_that_lost_its_run_json_stays_on_the_list_and_is_repaired(tmp_path: Path) -> None:
    runs = tmp_path / "runs"
    folder = make_bot(runs, "one", saves=2)
    folder.info.unlink()
    (runs / "a folder of mine").mkdir()
    (runs / "half").mkdir()
    (runs / "half" / "settings.toml").write_text(TINY, encoding="utf-8")  # one still being made
    api = Api(ROOT, runs)
    shown = api.home()["bots"]
    assert [b["name"] for b in shown] == ["one"]
    assert shown[0]["saves"] == 2 and "is missing" in shown[0]["problem"]
    assert actions(shown[0])[0] == "repair_bot"
    assert "error" not in api.bot("one") and "is missing" in api.start("one")["error"]
    assert api.repair_bot("one") == {"repaired": True}
    assert not api.home()["bots"][0]["problem"]


@pytest.mark.parametrize("kind", SCRAP)
def test_one_bots_damaged_file_takes_no_page_down(tmp_path: Path, kind: str) -> None:
    folder = make_bot(tmp_path / "runs", "one", saves=1)
    api = Api(ROOT, tmp_path / "runs")
    for name in ("skills.csv", "last_end.json", "ramps.json", "notes.json", "running.json"):
        file = folder.root / name
        file.write_bytes(SCRAP[kind])
        for answer in (api.home(), api.garage(), api.bot("one"), api.coach("one"), api.ladder_page()):
            assert "error" not in answer, (name, answer["error"])
        file.unlink()


def test_a_damaged_run_json_is_still_kept_beside_the_new_one(tmp_path: Path) -> None:
    folder = make_bot(tmp_path / "runs", "one", saves=1)
    shutil.copy2(folder.info, tmp_path / "before")
    folder.info.write_bytes(b"\0" * 50)
    assert bots.damaged(folder)
    assert Api(ROOT, tmp_path / "runs").repair_bot("one") == {"repaired": True}
    assert [p.read_bytes() for p in folder.root.glob("run-damaged-*.json")] == [b"\0" * 50]
    assert "settings_dir" in json.loads(folder.info.read_text(encoding="utf-8"))


def test_a_call_about_a_damaged_bot_says_what_its_page_says(tmp_path: Path) -> None:
    folder = make_bot(tmp_path / "runs", "one", saves=1)
    make_bot(tmp_path / "runs", "two", saves=1)
    api = Api(ROOT, tmp_path / "runs")
    for scrap in (b"[1, 2]", b"null", b'{"settings_dir": 7}', b"", b"\0" * 9):
        folder.info.write_bytes(scrap)
        for said in (api.lessons("one"), api.stage("one", "ppo.epochs", 3)):
            assert "run.json" in said["error"] or "has a mistake" in said["error"], said["error"]
            assert "fault in NitroLearn" not in said["error"]
        assert actions(api.lessons("one"))[0] == "repair_bot"
        form = {bot["name"]: bot["problems"] for bot in api.multi_model_bots("two")["bots"]}
        assert form["two"] == [] and "one of its files is damaged" in form["one"][0]
