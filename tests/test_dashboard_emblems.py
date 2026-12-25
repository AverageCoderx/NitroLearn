"""Every bot's emblem: the automatic one is handed out once, oldest bot first, and written in
the bot's folder, so it never changes by itself; the owner's choice goes before it. A bot's settings and saves
are never touched, and a folder that cannot be written shows an emblem all the same."""

from __future__ import annotations

import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import threading
from collections import Counter
from pathlib import Path
from typing import Any

import pytest

from nitro import pack
from nitro.dashboard import app, livery
from nitro.dashboard.api import Api
from test_dashboard import ROOT, make_bot

SHIPPED = livery.MARKS
KEYS = [f"mark-{k:02d}" for k in range(32)]


@pytest.fixture(autouse=True)
def stand_in_marks(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """32 marks of its own, so the tests do not hang on which ones are drawn."""
    return use_marks(tmp_path / "marks.json", KEYS, monkeypatch)


def use_marks(file: Path, keys: list[str], monkeypatch: pytest.MonkeyPatch) -> Path:
    file.write_text(json.dumps([{"key": k, "name": k, "a": "M0 0Z", "b": "M0 0Z"} for k in keys]))
    monkeypatch.setattr(livery, "MARKS", file)
    new_window(monkeypatch)
    return file


def new_window(monkeypatch: pytest.MonkeyPatch) -> None:
    """Forgets what this process remembers, as a window opened anew."""
    monkeypatch.setattr(livery, "_READ", {})
    monkeypatch.setattr(livery, "_HELD", {})
    livery._keys.cache_clear()


def bot(runs: Path, name: str, age: int = 0) -> Path:
    """A bare bot, made `age` minutes ago."""
    root = runs / name
    root.mkdir(parents=True)
    for file in ("run.json", "settings.toml"):
        (root / file).write_text("{}")
        os.utime(root / file, (1_700_000_000 - age * 60,) * 2)
    return root


def settle(runs: Path) -> dict[str, dict[str, Any]]:
    """What the list of bots shows after it was made."""
    folders = sorted(p for p in runs.iterdir() if (p / "run.json").is_file())
    livery.settle(folders)
    return {p.name: livery.read(p) for p in folders}


def saved(root: Path) -> dict[str, Any]:
    return json.loads((root / livery.AUTO).read_text(encoding="utf-8"))


def digests(root: Path) -> dict[str, str]:
    return {
        str(p.relative_to(root)): hashlib.sha256(p.read_bytes()).hexdigest() + str(p.stat().st_mtime_ns)
        for p in sorted(root.rglob("*"))
        if p.is_file()
    }


def test_the_shipped_marks_are_well_formed() -> None:
    marks = json.loads(SHIPPED.read_text(encoding="utf-8"))
    keys = [mark["key"] for mark in marks]
    assert len(keys) == len(set(keys)) == 26 and all(re.fullmatch(r"[a-z][a-z-]*", key) for key in keys)
    assert all(mark["name"] and mark["a"].startswith("M") and mark["b"].startswith("M") for mark in marks)


def test_the_shipped_marks_are_what_the_tool_draws() -> None:
    tools = Path(__file__).parents[1] / "tools"
    source = json.loads((tools / "draw_emblems.json").read_text(encoding="utf-8"))
    shipped = json.loads(SHIPPED.read_text(encoding="utf-8"))
    assert [(m["key"], m["name"]) for m in source] == [(m["key"], m["name"]) for m in shipped]
    pytest.importorskip("shapely", reason="tools/draw_emblems.py needs shapely")
    subprocess.run([sys.executable, str(tools / "draw_emblems.py"), "--check"], check=True)


def test_the_page_carries_of_each_bot_what_the_list_shows(tmp_path: Path) -> None:
    make_bot(tmp_path / "runs", "b", saves=1)
    api = Api(tmp_path, tmp_path / "runs")
    boot = app.page(api).split("const BOOT = ", 1)[1]
    shown, full = json.JSONDecoder().raw_decode(boot)[0]["bots"][0], api.home()["bots"][0]
    assert shown["start"] == {"kind": "scratch", "done": True} and "number" not in shown["livery"]
    assert {k: v for k, v in shown.items() if k not in ("start", "livery")} == {
        k: v for k, v in full.items() if k not in ("start", "livery")
    }
    start = {"kind": "from", "done": False, "chip": "From a", "line": "Starts from a.", "problem": ""}
    kept = app._listed({"name": "c", "start": {**start, "run": "a"}})["start"]
    assert kept == {"kind": "from", "chip": "From a", "line": "Starts from a."}
    assert app._listed({"name": "damaged"}) == {"name": "damaged"}


def test_the_page_stays_small_enough_for_the_window_with_many_bots(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(livery, "MARKS", SHIPPED)
    new_window(monkeypatch)
    for n in range(60):
        make_bot(tmp_path / "runs", f"a-bot-with-a-rather-long-name-number-{n:02d}")
    page = app.page(Api(ROOT, tmp_path / "runs"))
    assert "number-59" in page and len(page) < 1_000_000


def test_the_marks_are_handed_out_oldest_first_and_repeat_swapped_then_in_other_colours(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    runs = tmp_path / "runs"
    names = [f"bot-{(k * 37) % 100:02d}" for k in range(70)]  # their names say nothing about their age
    for k, name in enumerate(names):
        bot(runs, name, age=1000 - k)
    found = settle(runs)
    inorder = [found[name] for name in names]
    assert [look["mark"] for look in inorder] == [KEYS[k % 32] for k in range(70)]
    assert [look["flip"] for look in inorder] == [32 <= k < 64 for k in range(70)], "the 33rd is swapped"
    assert all(look["contrast"] == "#FFFFFF" and not look["chosen"] for look in inorder)
    assert len({(look["mark"], look["flip"], look["main"]) for look in inorder}) == 70, (
        "from the 65th on, colour"
    )
    for upto in (7, 32, 70):
        shared = Counter(look["main"] for look in inorder[:upto])
        assert max(shared.values()) - min(shared[c] for c in livery.COLOURS) <= 1, "the colours even"
    assert set(inorder[0]) == {"mark", "main", "contrast", "flip", "chosen", "number"}
    new_window(monkeypatch)
    assert settle(runs) == found, "the same when the window opens again"


def test_nothing_changes_for_the_others_when_bots_come_and_go(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    runs = tmp_path / "runs"
    for k in range(6):
        bot(runs, f"b{k}", age=100 - k)
    before = settle(runs)
    files = {name: (runs / name / livery.AUTO).read_bytes() for name in before}
    shutil.rmtree(runs / "b0")
    shutil.rmtree(runs / "b3")
    bot(runs, "older", age=5000)  # brought in later: older than all, and still the next in line
    new_window(monkeypatch)
    after = settle(runs)
    assert {n: after[n] for n in after if n in before} == {n: before[n] for n in before if n in after}
    assert all((runs / n / livery.AUTO).read_bytes() == files[n] for n in after if n in files)
    assert after["older"]["mark"] == KEYS[0], "a deleted bot's mark is free again"
    wizard = livery.pick("new", runs)
    bot(runs, "new")
    assert settle(runs)["new"] == wizard and wizard["mark"] == KEYS[3], "the wizard shows what it will get"
    (runs / "new").rename(runs / "renamed")
    renamed = settle(runs)["renamed"]
    assert {**renamed, "number": ""} == {**wizard, "number": ""}, "a renamed bot keeps its emblem"
    assert saved(runs / "renamed")["bot"] == "renamed"


def test_an_owners_choice_goes_first_and_can_be_taken_back(tmp_path: Path) -> None:
    runs = tmp_path / "runs"
    for k in range(3):
        bot(runs, f"b{k}", age=100 - k)
    old = {"number": "42", "main": "#112233", "contrast": "#DDEEFF"}  # chosen before there were emblems
    (runs / "b1" / livery.FILE).write_text(json.dumps(old, indent=1), encoding="utf-8")
    text = (runs / "b1" / livery.FILE).read_bytes()
    found = settle(runs)
    assert found["b1"] == {**old, "mark": KEYS[1], "flip": False, "chosen": True}, "its colours exactly"
    assert (runs / "b1" / livery.FILE).read_bytes() == text, "its file is left as it was"
    chosen = livery.write(runs / "b1", KEYS[3], "#ff0000", "#FFFFFF")
    assert (chosen["mark"], chosen["main"], chosen["number"], chosen["chosen"]) == (
        KEYS[3], "#FF0000", "42", True,
    )  # fmt: skip
    assert saved(runs / "b1")["mark"] == KEYS[1], "its automatic one is put by"
    bot(runs, "next")
    assert settle(runs)["next"]["mark"] == KEYS[4], "neither the chosen one nor the one put by"
    back = livery.write(runs / "b1", None)
    assert (back["mark"], back["chosen"], back["number"]) == (KEYS[1], False, "42")
    assert json.loads((runs / "b1" / livery.FILE).read_text()) == {"number": "42"}, "the number stays"
    assert back["main"] == saved(runs / "b1")["main"]
    assert livery.write(runs / "b0", None) == found["b0"] and not (runs / "b0" / livery.FILE).exists()


def test_chosen_colours_are_not_swapped_and_a_mark_nobody_shows_goes_before_a_repeat(tmp_path: Path) -> None:
    runs = tmp_path / "runs"
    for k in range(33):
        bot(runs, f"b{k:02d}", age=100 - k)
    last = runs / "b32"
    assert settle(runs)["b32"]["flip"] is True
    (last / livery.FILE).write_text('{"number": "1", "main": "#112233", "contrast": "#DDEEFF"}')
    assert livery.read(last)["flip"] is False, "colours the owner chose stay where he put them"
    (last / livery.FILE).unlink()
    livery.write(runs / "b05", KEYS[9], "#FFD21F", "#FFFFFF")  # shows another's mark: its own is seen nowhere
    bot(runs, "next")
    found = settle(runs)["next"]
    assert (found["mark"], found["flip"]) == (KEYS[5], True), "swapped: b05 can still go back to its own"


@pytest.mark.parametrize(
    "text",
    ["", "{", "[]", "null", '{"mark": 5}', '{"mark": ["mark-01"]}', '{"mark": "mark-01", "main": 1}', "\xff"],
)
def test_damaged_files_give_an_emblem_and_are_put_right(tmp_path: Path, text: str) -> None:
    runs = tmp_path / "runs"
    root, other = bot(runs, "a", age=5), bot(runs, "b")
    before = settle(runs)
    (root / livery.AUTO).write_bytes(text.encode("latin-1"))
    (root / livery.FILE).write_bytes(text.encode("latin-1"))
    assert livery.read(root)["mark"] in KEYS, "also before the list is made again"
    after = settle(runs)
    assert after == before and saved(root)["mark"] == KEYS[0] and saved(other)["mark"] == KEYS[1]


def test_a_mark_that_is_no_longer_there(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    runs = tmp_path / "runs"
    for k in range(3):
        bot(runs, f"b{k}", age=100 - k)
    before = settle(runs)
    livery.write(runs / "b2", KEYS[1], "#112233", "#DDEEFF")
    text = (runs / "b2" / livery.FILE).read_bytes()
    use_marks(tmp_path / "fewer.json", [k for k in KEYS if k != KEYS[1]], monkeypatch)
    after = settle(runs)
    assert after["b0"] == before["b0"]
    assert after["b1"] == {**before["b1"], "mark": KEYS[3]}, "the next free one, in the colours it had"
    assert after["b2"]["mark"] == KEYS[2] and after["b2"]["main"] == "#112233" and after["b2"]["chosen"]
    assert (runs / "b2" / livery.FILE).read_bytes() == text, "the owner's file is left alone"
    kept = {p: p.read_bytes() for p in runs.glob(f"*/{livery.AUTO}")}
    monkeypatch.setattr(livery, "MARKS", tmp_path / "none.json")  # a damaged install
    new_window(monkeypatch)
    assert {look["mark"] for look in settle(runs).values()} == {""}
    assert livery.pick("x", runs)["mark"] == ""
    assert {p: p.read_bytes() for p in kept} == kept, "nothing is written over then"


def test_a_folder_copied_by_hand_gets_an_emblem_of_its_own(tmp_path: Path) -> None:
    runs = tmp_path / "runs"
    bot(runs, "striker", age=5)
    bot(runs, "zed")
    before = settle(runs)
    livery.write(runs / "striker", KEYS[7], "#112233", "#DDEEFF")
    shutil.copytree(runs / "striker", runs / "a copy")  # before it by name, and its files as old
    after = settle(runs)
    assert after["a copy"]["mark"] == KEYS[7] and after["a copy"]["chosen"], "the owner's choice goes along"
    assert saved(runs / "striker")["mark"] == KEYS[0] and saved(runs / "a copy")["mark"] == KEYS[2]
    assert saved(runs / "striker")["id"] != saved(runs / "a copy")["id"]
    assert after["zed"] == before["zed"] and settle(runs) == after


def test_a_folder_that_cannot_be_written_shows_a_stable_emblem(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    runs = tmp_path / "runs"
    for k in range(3):
        bot(runs, f"b{k}", age=100 - k)
    write = Path.write_text

    def refused(self: Path, *args: Any, **kwargs: Any) -> int:
        if self.parent.name == "b1":
            raise PermissionError(13, "Access is denied", str(self))
        return write(self, *args, **kwargs)

    monkeypatch.setattr(Path, "write_text", refused)
    found = settle(runs)
    assert [found[f"b{k}"]["mark"] for k in range(3)] == KEYS[:3]
    assert not (runs / "b1" / livery.AUTO).exists()
    monkeypatch.setattr(Path, "write_text", write)
    bot(runs, "new")
    monkeypatch.setattr(Path, "write_text", refused)
    again = settle(runs)
    assert {n: again[n] for n in found} == found and again["new"]["mark"] == KEYS[3]
    new_window(monkeypatch)
    assert settle(runs) == again, "and in the next window"
    monkeypatch.setattr(Path, "write_text", write)
    assert settle(runs) == again and saved(runs / "b1")["mark"] == KEYS[1], "written once it can be"
    assert not list(runs.glob("*/*.partial"))


def test_a_file_another_program_holds_is_neither_lost_nor_written_over(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    runs = tmp_path / "runs"
    root = bot(runs, "a")
    before = settle(runs)
    livery.write(root, KEYS[4], "#112233", "#DDEEFF")
    before["a"] = livery.read(root)
    kept = digests(root)
    read = Path.read_bytes

    def refused(self: Path) -> bytes:
        if self.name in (livery.AUTO, livery.FILE):
            raise PermissionError(13, "in use", str(self))
        return read(self)

    monkeypatch.setattr(Path, "read_bytes", refused)
    os.utime(root / livery.AUTO)
    kept_now = {k: v[:64] for k, v in kept.items()}
    assert settle(runs) == before, "what it said before"
    new_window(monkeypatch)
    settle(runs)
    with pytest.raises(PermissionError):
        livery.write(root, None)
    monkeypatch.setattr(Path, "read_bytes", read)
    assert {k: v[:64] for k, v in digests(root).items()} == kept_now
    assert settle(runs) == before


def test_two_windows_at_once_agree(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    runs = tmp_path / "runs"
    for k in range(3):
        bot(runs, f"b{k}", age=100 - k)
    keep = livery._keep

    def other_window_first(folder: Path, pick: dict[str, Any], over: bool) -> None:
        if folder.name == "b0":
            keep(folder, {**pick, "mark": KEYS[1], "id": "other"}, over=False)
        keep(folder, pick, over)

    monkeypatch.setattr(livery, "_keep", other_window_first)
    found = settle(runs)
    assert [found[f"b{k}"]["mark"] for k in range(3)] == [KEYS[1], KEYS[0], KEYS[2]], "the first one's stays"
    monkeypatch.setattr(livery, "_keep", keep)
    for k in range(3, 20):
        bot(runs, f"b{k}", age=100 - k)
    threads = [threading.Thread(target=settle, args=(runs,)) for _ in range(6)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    assert len({look["mark"] for look in settle(runs).values()}) == 20


def test_the_list_writes_each_once_reads_nothing_again_and_touches_no_settings_or_saves(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    runs = tmp_path / "runs"
    for k in range(4):
        folder = make_bot(runs, f"b{k}", saves=2)
        folder.metrics.write_text("agent_steps,reward_per_step\n1000,0.5\n", encoding="utf-8")
        (folder.root / "running.json").write_text('{"pid": 0}', encoding="utf-8")
    before = {p.name: digests(p) for p in runs.iterdir()}
    api = Api(ROOT, runs)
    first = api.home()["bots"]
    assert len({b["livery"]["mark"] for b in first}) == 4
    api.set_livery("b0", KEYS[9], "#112233", "#DDEEFF")
    api.set_livery("b1", KEYS[9], "#112233", "#DDEEFF")
    api.set_livery("b1", None, None, None)
    first = api.home()["bots"]
    for name, was in before.items():
        now = digests(runs / name)
        added = {livery.AUTO} | ({livery.FILE} if name in ("b0", "b1") else set())
        assert set(now) - set(was) == added and {k: now[k] for k in was} == was, name

    def refused(*args: Any, **kwargs: Any) -> None:
        raise AssertionError("an emblem was read or written again")

    monkeypatch.setattr(livery, "_keep", refused)
    monkeypatch.setattr(livery.json, "loads", refused)
    monkeypatch.setattr(Path, "read_bytes", refused)
    livery.settle(p for p in runs.iterdir())
    assert {p.name: livery.read(p) for p in runs.iterdir() if p.name in before} == {
        b["name"]: b["livery"] for b in first
    }


def test_the_window_calls_answer_the_same_emblem(tmp_path: Path) -> None:
    runs = tmp_path / "runs"
    api = Api(ROOT, runs)
    picked = api.livery_pick("sky-rocket")
    assert [tuple(pair) for pair in picked["palette"]] == list(livery.PALETTE)
    assert picked["livery"]["mark"] == KEYS[0] and picked["livery"]["chosen"] is False
    make_bot(runs, "sky-rocket")
    assert api.bot("sky-rocket")["livery"] == picked["livery"], "before the list was made again"
    assert not (runs / "sky-rocket" / livery.AUTO).exists(), "only the list writes it"
    assert api.home()["bots"][0]["livery"] == picked["livery"] == api.bot("sky-rocket")["livery"]
    assert api.bot_tools("sky-rocket")["liveries"] == picked["palette"]
    assert api.check_livery(KEYS[2], "#0f6b3e", "#FFD60A") == {
        "livery": {"mark": KEYS[2], "main": "#0F6B3E", "contrast": "#FFD60A", "flip": False, "chosen": True}
    }
    chosen = api.set_livery("sky-rocket", KEYS[2], "#0F6B3E", "#FFD60A")["livery"]
    api.home()
    assert api.rename_bot("sky-rocket", "moon-rocket") == {"renamed": "moon-rocket"}
    assert api.home()["bots"][0]["livery"] == chosen, "a rename keeps the choice"
    made = api.livery_pick("other")["livery"]
    assert made["mark"] == KEYS[1]
    (runs / "moon-rocket" / "run.json").write_text("{", encoding="utf-8")
    assert api.home()["bots"][0]["livery"] == chosen, "also of a bot whose files are damaged"


def test_a_packed_bot_leaves_its_automatic_emblem_here_and_finds_it_again(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    torch = pytest.importorskip("torch")
    here, there = tmp_path / "here", tmp_path / "there"
    make_bot(here, "first")
    folder = make_bot(here, "away", saves=1)
    os.utime(here / "first" / "run.json", (1_600_000_000,) * 2)
    torch.save({"x": 1}, folder.checkpoints / f"{1000:012d}" / "state.pt")
    before = settle(here)
    assert before["away"]["mark"] == KEYS[1]
    packed, _ = pack.pack(folder.root, tmp_path / "a.nitropack.zip", meshes=False)
    pack.unpack(packed, there, project=tmp_path / "project")
    assert not (there / "away" / livery.AUTO).exists() and settle(there)["away"]["mark"] == KEYS[0]
    pack.unpack(packed, here, name="twin", project=tmp_path / "project")
    beside = settle(here)
    assert beside["twin"]["mark"] == KEYS[2] and {n: beside[n] for n in before} == before
    home, _ = pack.pack(there / "away", tmp_path / "b.nitropack.zip", meshes=False)
    pack.unpack(home, here, replace=True, project=tmp_path / "project")
    new_window(monkeypatch)
    assert settle(here) == beside, "home again: the emblem it is known by here"
    livery.write(here / "away", KEYS[20], "#112233", "#DDEEFF")
    again, _ = pack.pack(here / "away", tmp_path / "c.nitropack.zip", meshes=False)
    pack.unpack(again, tmp_path / "third", project=tmp_path / "project")
    assert settle(tmp_path / "third")["away"]["mark"] == KEYS[20], "the owner's choice travels"


def test_a_pack_put_over_a_bot_keeps_the_emblem_it_has_here(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    torch = pytest.importorskip("torch")
    here, project = tmp_path / "here", tmp_path / "project"
    for n, name in enumerate(("air", "b", "c")):
        folder = make_bot(here, name, saves=1)
        os.utime(folder.info, (1_600_000_000 + n,) * 2)
        torch.save({"x": 1}, folder.checkpoints / f"{1000:012d}" / "state.pt")
    before = settle(here)
    own, _ = pack.pack(here / "air", tmp_path / "a.nitropack.zip", meshes=False)
    pack.unpack(own, here, replace=True, project=project)
    new_window(monkeypatch)
    assert settle(here) == before, "replaced by its own pack"
