"""Deleting a bot only moves it to Deleted bots, whole and at once, and back again. Only Delete for good
deletes."""

from __future__ import annotations

import errno
import json
from pathlib import Path
from typing import Any

import pytest

from nitro import careful, goback
from nitro.dashboard import deleted_bots
from nitro.dashboard.api import Api
from test_dashboard import ROOT, make_bot
from test_dashboard_moving import opened


def files(root: Path) -> dict[str, bytes]:
    return {p.relative_to(root).as_posix(): p.read_bytes() for p in root.rglob("*") if p.is_file()}


def test_a_deleted_bot_comes_back_whole_and_into_its_folder(tmp_path: Path) -> None:
    runs = tmp_path / "runs"
    folder = make_bot(runs, "one", saves=2)
    make_bot(runs, "two")
    api = Api(ROOT, runs)
    api.put_in_folder(["one"], "Old")
    before = files(folder.root)
    gone = api.delete_bot("one")
    assert [b["name"] for b in api.home()["bots"]] == ["two"] and api.home()["deleted"] == 1
    listed = Api(ROOT, runs).deleted_bots()  # a new start of the app still has it
    assert [(b["name"], b["saves"], b["agent_steps"]) for b in listed["bots"]] == [("one", 2, 2000)]
    assert listed["bytes"] == sum(map(len, before.values()))
    Api(ROOT, runs)._clear_deleted()  # what every start empties
    assert api.put_bot_back(gone["entry"]) == {"name": "one", "was": "one"}
    assert files(folder.root) == before and api.home()["folders"] == {"one": "Old"}
    assert api.home()["deleted"] == 0 and not list((runs / deleted_bots.PLACE).iterdir())
    assert "not among the deleted ones" in api.put_bot_back(gone["entry"])["error"]


def test_a_name_taken_meanwhile_is_not_overwritten(tmp_path: Path) -> None:
    runs = tmp_path / "runs"
    folder = make_bot(runs, "one", saves=1)
    aside = folder.root / goback.FOLDER / "x"
    aside.mkdir(parents=True)
    for file in (folder.info, aside / "run.json"):
        file.write_text(json.dumps({"settings_dir": str(folder.root / "base")}), encoding="utf-8")
    api = Api(ROOT, runs)
    first = api.delete_bot("one")["entry"]
    make_bot(runs, "one", saves=3)
    second = api.delete_bot("one")["entry"]
    make_bot(runs, "one")
    assert api.put_bot_back(first) == {"name": "one-2", "was": "one"}
    assert api.put_bot_back(second) == {"name": "one-3", "was": "one"}
    for file in ("run.json", f"{goback.FOLDER}/x/run.json"):
        said = json.loads((runs / "one-2" / file).read_text(encoding="utf-8"))
        assert said["settings_dir"] == str(runs / "one-2" / "base"), "the paths inside its folder follow it"
    assert {b["name"]: b["saves"] for b in api.home()["bots"]} == {"one": 0, "one-2": 1, "one-3": 3}


def test_only_delete_for_good_deletes_and_only_what_was_deleted(tmp_path: Path) -> None:
    runs = tmp_path / "runs"
    for name in ("one", "two"):
        make_bot(runs, name, saves=1)
    api = Api(ROOT, runs)
    entry = api.delete_bot("one")["entry"]
    for wrong in ("two", "../two", "", f"two{'@'}5"):
        assert "not among the deleted ones" in api.delete_for_good([wrong])["error"]
    assert (runs / "two").is_dir() and api.home()["deleted"] == 1
    assert api.delete_for_good([entry]) == {"gone": 1}
    assert api.deleted_bots() == {"bots": [], "bytes": 0} and (runs / "two").is_dir()


def test_a_full_disk_offers_the_deleted_bots(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    runs = tmp_path / "runs"
    make_bot(runs, "one", saves=1)
    make_bot(runs, "two")
    api = Api(ROOT, runs)

    def full(*_: Any) -> dict[str, Any]:
        raise OSError(errno.ENOSPC, "No space left on device", "notes.json")

    monkeypatch.setattr(careful, "kept_object", full)
    monkeypatch.setattr("nitro.dashboard.edits.save", full)

    def offered() -> bool:
        said = api.create_bot("three", "1v1_starter", {})
        assert "disk is full" in said["error"]
        return bool(deleted_bots.OPEN in said.get("actions", []))

    assert not offered(), "nothing there to delete"
    api.delete_bot("one")
    assert offered()


def test_undo_put_back_and_delete_for_good_on_the_page(tmp_path: Path) -> None:
    runs = tmp_path / "runs"
    for name in ("one", "two", "three"):
        make_bot(runs, name, saves=1)
    with opened(Api(ROOT, runs), []) as tab:

        def delete(name: str) -> None:
            tab.evaluate(f"openBot('{name}')")
            tab.wait_for_function(f"S.data && S.data.name === '{name}'")
            tab.evaluate("deleteModal()")
            tab.click("#del-go")
            tab.wait_for_selector(f".toast >> text={name} deleted.")

        delete("one")
        tab.click(".toast >> text=Undo")
        tab.wait_for_selector(".botcard[data-bot=one]")
        assert tab.locator("#g-deleted-open").count() == 0
        delete("one")
        delete("two")
        assert "Deleted bots: 2" in tab.text_content("#g-deleted")
        tab.click("#g-deleted-open")
        tab.click("#del-list > div:has-text('one') [data-act=deleted-back]")
        tab.wait_for_selector(".botcard[data-bot=one]", state="attached")
        tab.wait_for_function("document.querySelectorAll('#del-list > div').length === 1")
        tab.click("#del-list [data-act=deleted-gone]")
        assert "cannot be undone" in tab.text_content(".modal") and (runs / ".deleted").is_dir()
        tab.click("#del-sure")
        tab.wait_for_selector(".toast >> text=1 bot deleted for good")
        tab.wait_for_function("$('#modal').hidden && !$('#g-deleted-open')")
    assert sorted(p.name for p in runs.iterdir() if p.name[0] != ".") == ["one", "three"]


def test_an_undo_goes_with_its_page_and_ctrl_s_applies(tmp_path: Path) -> None:
    runs = tmp_path / "runs"
    for name in ("one", "two"):
        make_bot(runs, name)
    with opened(Api(ROOT, runs), []) as tab:
        tab.evaluate("openBot('one')")
        tab.wait_for_function("S.data")
        tab.evaluate("openSetting('ppo.epochs')")
        field = "[data-set='ppo.epochs']"
        tab.wait_for_selector(field)
        tab.fill(field, "3")
        tab.keyboard.press("Control+s")  # the value still being typed counts
        tab.wait_for_selector(".modal >> text=Apply 1 change?")
        tab.keyboard.press("Escape")
        tab.keyboard.press("Control+s")
        tab.click("[data-act=apply-go]")
        tab.wait_for_selector(".toast >> text=Undo")
        tab.wait_for_function("document.activeElement.dataset.set === 'ppo.epochs'")
        tab.evaluate("openBot('two')")
        assert tab.locator(".toast >> text=Undo").count() == 0, "it would change the bot left behind"
        tab.keyboard.press("Control+s")
        assert tab.evaluate("$('#modal').hidden"), "nothing waits: nothing to ask"


def test_no_undo_outlives_what_it_would_take_back(tmp_path: Path) -> None:
    runs = tmp_path / "runs"
    make_bot(runs, "one")
    api = Api(ROOT, runs)
    undos = "[...document.querySelectorAll('.toast button')].filter(b => b.textContent === 'Undo').length"
    say = "() => toast('Air removed', false, { label: 'Undo', run() {} })"
    with opened(api, []) as tab:
        tab.evaluate("openBot('one')")
        tab.wait_for_function("S.data")
        for ends in ("ACTIONS['apply-go']()", "ACTIONS['discard-go']()"):
            api.stage("one", "ppo.epochs", 3)
            tab.evaluate("refreshBot()")
            said = "[...document.querySelectorAll('.toast')].some(t => t._said === 'Air removed')"
            tab.evaluate(say)
            assert tab.evaluate(said) is True
            tab.evaluate(ends)
            assert tab.evaluate(said) is False, ends
        tab.evaluate("() => toast('one deleted', false, { label: 'Undo', anywhere: true, run() {} })")
        tab.click(".nav [data-go=help]")
        assert tab.evaluate(undos) == 1, "a delete's stays: its bot has no page any more"
