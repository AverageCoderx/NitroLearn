"""What a person made is never lost on the way: a delete is whole or not at all, and a damaged file of
notes or choices is set aside, not written over."""

from __future__ import annotations

import json
import shutil
from pathlib import Path
from typing import Any

import pytest

from nitro.dashboard.api import Api
from nitro.runs import RunFolder

ROOT = Path(__file__).parents[1]
STARTER = ROOT / "configs" / "presets" / "1v1_starter.toml"


def made(tmp_path: Path) -> tuple[Api, RunFolder]:
    folder = RunFolder.create(tmp_path / "runs", "pinch", STARTER)
    (folder.checkpoints / "100").mkdir()
    (folder.checkpoints / "100" / "state.pt").write_bytes(b"a save")
    return Api(tmp_path / "project", tmp_path / "runs"), folder


def test_a_refused_delete_touches_nothing(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    api, folder = made(tmp_path)
    before = {file: file.read_bytes() for file in folder.root.rglob("*") if file.is_file()}

    def held(self: Path, target: Any) -> Path:
        raise PermissionError(13, "The process cannot access the file", str(self))

    with monkeypatch.context() as patch:
        patch.setattr(Path, "rename", held)  # as Windows answers while a file in the folder is open
        said = api.delete_bot("pinch")
    assert "nothing of it is lost" in said["error"] and "press Delete again" in said["error"]
    assert {file: file.read_bytes() for file in folder.root.rglob("*") if file.is_file()} == before
    assert api.delete_bot("pinch")["deleted"] == "pinch" and not folder.root.exists()


def test_a_file_that_cannot_go_yet_frees_the_name_and_goes_at_the_next_start(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    api, folder = made(tmp_path)
    with monkeypatch.context() as patch:
        patch.setattr(shutil, "rmtree", lambda *a, **k: None)
        assert api.delete_for_good([api.delete_bot("pinch")["entry"]]) == {"gone": 1}
    left = list((tmp_path / "runs" / ".dashboard").glob("deleted-*"))
    assert len(left) == 1 and not folder.root.exists()
    assert [bot["name"] for bot in api.home()["bots"]] == []
    RunFolder.create(tmp_path / "runs", "pinch", STARTER)  # its name is free
    api._clear_deleted()
    assert not left[0].exists() and [bot["name"] for bot in api.home()["bots"]] == ["pinch"]


def test_notes_and_choices_in_a_damaged_file_are_kept(tmp_path: Path) -> None:
    api, folder = made(tmp_path)
    notes = folder.root / "notes.json"
    api.set_note("pinch", "bot", "first")
    notes.write_bytes(b"\xef\xbb\xbf" + notes.read_bytes())  # saved again by an editor that marks its files
    assert api.set_note("pinch", "setting:ppo.policy_lr", "second") == {
        "notes": {"bot": "first", "setting:ppo.policy_lr": "second"}
    }
    for number in ("", "-1"):
        notes.write_text('{"bot": "fir', encoding="utf-8")
        said = api.set_note("pinch", "bot", "third")
        assert said["notes"] == {"bot": "third"} and f"notes-damaged{number}.json" in said["note"]
        assert (folder.root / f"notes-damaged{number}.json").read_text(encoding="utf-8") == '{"bot": "fir'
    prefs = tmp_path / "runs" / ".dashboard" / "prefs.json"
    api.set_pref("garage_sort", "name")
    prefs.write_text(prefs.read_text(encoding="utf-8") + "}", encoding="utf-8")
    api.set_pref("theme", "light")
    assert json.loads(prefs.read_text(encoding="utf-8"))["theme"] == "light"
    assert "garage_sort" in prefs.with_name("prefs-damaged.json").read_text(encoding="utf-8")


def test_a_file_that_cannot_be_read_now_is_not_written_over(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    api, folder = made(tmp_path)
    api.set_note("pinch", "bot", "first")

    def locked(self: Path) -> bytes:
        raise PermissionError(13, "Permission denied", str(self))

    with monkeypatch.context() as patch:
        patch.setattr(Path, "read_bytes", locked)
        assert "nothing was saved over them" in api.set_note("pinch", "bot", "second")["error"]
        assert "was not kept" in api.set_pref("theme", "light")["error"]
    assert json.loads((folder.root / "notes.json").read_text(encoding="utf-8")) == {"bot": "first"}
