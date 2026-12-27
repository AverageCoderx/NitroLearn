"""What is in a folder of replays (`nitro.replay_look`), and from there to a bot that copies them (Resources,
Teach a bot with replays). The replay files here are made by the test: a header with the right checksums and
noise for a game, no real one, so no player's name."""

from __future__ import annotations

import json
import struct
import threading
import time
from pathlib import Path
from typing import Any

import pytest

from browser import open_chromium, playwright_or_skip
from nitro import replay_look, replays
from nitro.config.loader import load_toml
from nitro.config.schema import NitroConfig
from nitro.dashboard import machine, replay_page
from nitro.dashboard.api import Api
from test_dashboard import ROOT, make_bot
from test_dashboard_settings import opened


def text(value: str) -> bytes:
    try:
        raw = value.encode("ascii") + b"\0"
        return struct.pack("<i", len(raw)) + raw
    except UnicodeEncodeError:
        raw = value.encode("utf-16-le") + b"\0\0"
        return struct.pack("<i", -len(raw) // 2) + raw


def named(name: str, value: Any) -> bytes:
    if isinstance(value, bool):
        return text(name) + text("BoolProperty") + struct.pack("<QB", 0, value)
    if isinstance(value, int):
        return text(name) + text("IntProperty") + struct.pack("<Qi", 4, value)
    if isinstance(value, float):
        return text(name) + text("FloatProperty") + struct.pack("<Qf", 4, value)
    raw = text(value)
    return text(name) + text("StrProperty") + struct.pack("<Q", len(raw)) + raw


def a_replay(size: int = 1, game: str = "A", body: bytes = bytes(range(256)) * 8, **more: Any) -> bytes:
    """A whole replay file: `size` players a team, a game id, four minutes long."""
    values = {"TeamSize": size, "bForfeit": True, "PlayerName": "Bj\u00f6rn \u6b21", "Id": game}
    values |= {"NumFrames": 7200, "RecordFPS": 30.0, "MapName": "cs_p", "Date": "2024-05-08 19-47-58"} | more
    head = struct.pack("<III", 868, 32, 10) + text("TAGame.Replay_Soccar_TA")
    head += b"".join(named(name, value) for name, value in values.items())
    # What it skips: a list of goals and a value of a kind of its own.
    head += text("Goals") + text("ArrayProperty") + struct.pack("<QI", 13, 1) + text("None")
    head += text("Platform") + text("ByteProperty") + struct.pack("<Q", 4) + text("Online") + text("Steam")
    head += named("Last", 1) + text("None")
    out = b""
    for part in (head, body):
        out += struct.pack("<II", len(part), replay_look.checksum(part)) + part
    return out


@pytest.fixture
def folder(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """A folder as people have them: five good 1v1s, two 2v2s, and one of everything that cannot be used."""
    monkeypatch.setattr(replays, "OUT", tmp_path / "out")
    monkeypatch.setattr(replays, "documents", lambda: tmp_path / "documents")
    place = tmp_path / "Bj\u00f6rn's replays 2024"
    (place / "old season").mkdir(parents=True)
    whole = a_replay(1, "X")
    files = {f"one{i}": a_replay(1, f"1-{i}") for i in range(5)}
    files |= {f"two{i}": a_replay(2, f"2-{i}") for i in range(2)}
    changed = bytearray(whole)
    changed[-100] ^= 1
    header_changed = bytearray(whole)
    header_changed[60] ^= 1
    files |= {
        **{"empty": b"", "cut": whole[:-50], "cut in its header": whole[:100], "changed": bytes(changed)},
        **{"header changed": bytes(header_changed), "zeros": bytes(5000), "a photo": b"\x89PNG" + whole},
        **{"hoops": a_replay(2, "h", MapName="HoopsStadium_P"), "four": a_replay(4, "4")},
        **{"short": a_replay(1, "s", NumFrames=300), "one0 again": a_replay(1, "1-0")},
    }
    for name, data in files.items():
        (place / f"{name}.replay").write_bytes(data)
    (place / "notes.txt").write_text("no replay", encoding="utf-8")
    (place / "old season" / "more.replay").write_bytes(a_replay(1, "more"))
    return place


def looked(place: Path) -> dict[str, str]:
    return {file.stem: replay_look.look_at(file).why for file in place.glob("*.replay")}


def test_every_kind_of_file_is_told_apart(folder: Path) -> None:
    assert looked(folder) == {
        **dict.fromkeys((*(f"one{i}" for i in range(5)), "two0", "two1", "one0 again"), ""),
        **{"empty": "empty", "cut": "cut", "cut in its header": "cut", "changed": "damaged"},
        **{"header changed": "damaged", "zeros": "damaged", "a photo": "not_replay"},
        **{"hoops": "mode", "four": "uneven", "short": "short"},
    }
    look = replay_look.look_at(folder / "two0.replay")
    assert (look.size, look.game, look.date, look.seconds) == (2, "2-0", "2024-05-08", 240.0)
    front = replay_look.look_at(folder / "changed.replay", whole=False)
    assert front.why == "" and front.size == 1, (
        "the header alone says the size, not whether the game is whole"
    )
    assert replay_look.look_at(folder / "cut.replay", whole=False).why == "cut"


def test_a_folder_is_summed_up_and_read_once(folder: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    files = sorted(folder.glob("*.replay"))
    looks = replay_look.look_through(files, replay_look.seen())
    found = replay_look.summary(looks)
    assert found["sizes"] == {"1v1": 5, "2v2": 2} and (found["found"], found["good"]) == (18, 7)
    assert {bad["why"]: bad["count"] for bad in found["bad"]} == {
        **{"damaged": 3, "cut": 2, "empty": 1, "not_replay": 1, "mode": 1, "uneven": 1, "short": 1, "copy": 1}
    }
    kept = [json.loads(line) for line in (replays.OUT / "looked.jsonl").read_text().splitlines()]
    assert all(len(entry) == 9 for entry in kept) and "\u6b21" not in json.dumps(kept, ensure_ascii=False), (
        "nothing of a player is kept"
    )

    def never(*_: Any) -> Any:
        raise AssertionError("read again")

    monkeypatch.setattr(replay_look, "look_at", never)
    assert replay_look.look_through(files, replay_look.seen()) == looks
    monkeypatch.undo()
    monkeypatch.setattr(replays, "OUT", folder.parent / "out")
    monkeypatch.setattr(replay_look, "RULES", 99)
    assert not replay_look.seen().known, "what older rules said of a file is not believed"
    monkeypatch.undo()
    monkeypatch.setattr(replays, "OUT", folder.parent / "out")
    time.sleep(0.01)
    (folder / "cut.replay").write_bytes(a_replay(3, "mended"))
    again = replay_look.look_through([folder / "cut.replay"], replay_look.seen())
    assert (again[0].why, again[0].size) == ("", 3), "a file that changed is read again"


def test_what_a_copy_leaves_out_without_converting_it(folder: Path) -> None:
    files = replays.newest_replays([folder])
    names = {file.stem for file in files}
    out = {file.stem for file in replay_look.unusable(files, [2], replay_look.seen())}
    assert {"one0", "one1"} < out and not {"two0", "two1"} & out
    out = {file.stem for file in replay_look.unusable(files, [1], replay_look.seen())}
    assert len({"one0", "one0 again"} - out) == 1 and not {"one1", "one2", "one3", "one4"} & out
    assert not {"changed", "a photo", "empty"} & out, "never looked through: the converter has the last word"
    replay_look.look_through(files, replay_look.seen())
    out = {file.stem for file in replay_look.unusable(files, [2], replay_look.seen())}
    assert names - out == {"two0", "two1"}, "looked through: broken ones are known"


def wait(api: Api) -> dict[str, Any]:
    for _ in range(200):
        out = api.replays_looking()
        if out["state"] != "looking":
            return out
        time.sleep(0.02)
    raise AssertionError("the look never ended")


def test_from_the_folder_to_a_bot(folder: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(machine, "graphics_card", lambda: False)
    api = Api(ROOT, tmp_path / "runs")
    assert api.replays_looking() == {"state": "none"} and api.replays_own() == {
        "folders": [],
        "downloaded": [],
    }
    assert "error" in api.replays_look([str(tmp_path / "gone")])
    store = replays.store_folder(True) / "1v1"
    store.mkdir(parents=True)
    for name in ("one1", "one2"):
        (store / f"{name}{replays.STORED}").write_bytes(b"x")
    api.replays_look([str(folder)])
    out = wait(api)
    assert out["sizes"] == {"1v1": 5, "2v2": 2} and out["ready"]["1v1"] == 2 and out["ready"]["2v2"] == 0
    assert [(inside["name"], inside["replays"]) for inside in out["nested"]] == [("old season", 1)]
    monkeypatch.setattr(replays, "converter_built", lambda: True)
    few, many = api.teach_plan("1v1", 5), api.teach_plan("1v1", 1000)
    assert few["slow"] and few["passes"] > many["passes"] == 2 and many["minutes"] > few["minutes"] > 0
    monkeypatch.setattr(machine, "graphics_card", lambda: True)
    assert api.teach_plan("1v1", 1000)["minutes"] < many["minutes"], "a card learns beside the converting"

    made = api.teach_new_bot("copycat", "2v2", [str(folder)], 2)
    assert made["made"] == "copycat"
    config = load_toml(tmp_path / "runs" / "copycat" / "settings.toml", NitroConfig)
    assert config.pretrain.enabled and config.env.team_size == 2 and config.pretrain.limit == 2
    assert [Path(p) for p in config.pretrain.replays] == [folder] and config.pretrain.batch_replays == 100
    assert api.bot("copycat")["status"] == "stopped", "made, not started"
    assert "error" in api.teach_new_bot("copycat", "2v2", [str(folder)], 2), "the name is taken"
    assert "error" in api.teach_new_bot("other", "5v5", [str(folder)], 2)
    assert api.teach_new_bot("small", "1v1", [str(folder)], 2, [256, 256, 256])["made"] == "small"
    small = api._folder("small").load_settings().model
    assert small.policy == small.value == (256, 256, 256), "the size this PC suits"
    monkeypatch.setattr(replays, "converter_built", lambda: False)
    slower = api.teach_plan("1v1", 5)
    assert slower["building"] and slower["minutes"] > few["minutes"], "the first use builds the converter"

    # A folder a download of converted games filled: nothing to look through, all of it ready.
    api.replays_look([str(store)])
    ready = wait(api)
    assert ready["sizes"] == {"1v1": 2} == ready["ready"] and api.teach_plan("1v1", 2)["guess"] is False


def test_the_copy_says_how_long_its_learning_takes(monkeypatch: pytest.MonkeyPatch) -> None:
    from nitro import pretrain

    now = [0.0]
    monkeypatch.setattr(pretrain.time, "perf_counter", lambda: now[0])
    counts = [0, 0, 0]
    pace = pretrain._Pace(lambda _: None, 24, 100, lambda: tuple(counts))  # type: ignore[arg-type,return-value]
    pace.usable, now[0] = 24, 60.0  # 24 made ready in a minute, none learned from yet
    pace.learns(24)
    now[0] = 160.0
    pace.step(0.1)  # a tenth of the round took 100 s
    assert pace.left() == pytest.approx(900.0), "the rest of the round, no replay made ready a second time"


def test_a_game_with_power_ups_is_another_mode(tmp_path: Path) -> None:
    file = tmp_path / "rumble.replay"
    file.write_bytes(a_replay(3, "r", body=b"Archetypes.SpecialPickups.SpecialPickup_Tornado" + bytes(3000)))
    assert replay_look.look_at(file).why == "mode"


def test_a_stop_ends_the_converters_build_at_once() -> None:
    import _thread
    import signal
    import sys

    timer = threading.Timer(0.5, _thread.interrupt_main, (signal.SIGINT,))
    before = signal.signal(signal.SIGINT, signal.default_int_handler)
    began = time.monotonic()
    timer.start()
    try:
        with pytest.raises(KeyboardInterrupt):
            replays._run_stoppable([sys.executable, "-c", "import time; time.sleep(20)"])
    finally:
        signal.signal(signal.SIGINT, before)
    assert time.monotonic() - began < 5


def test_the_page_from_a_folder_to_a_bot(
    folder: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    sync_api = playwright_or_skip()
    monkeypatch.setattr(machine, "graphics_card", lambda: False)
    runs = tmp_path / "runs"
    make_bot(runs, "old", saves=1)
    api = Api(ROOT, runs)
    monkeypatch.setattr(api, "choose_replay_folder", lambda: {"folder": str(folder)})
    errors: list[str] = []
    with sync_api.sync_playwright() as p:
        browser = open_chromium(p)
        try:
            tab = opened(browser, api, errors, viewport={"width": 1440, "height": 920})
            tab.click(".nav [data-go=resources]")
            tab.click("[data-act=tr-add]")
            tab.wait_for_selector("#teach >> text=11 of 18 are left out.")
            tab.click("[data-trbad=mode]")
            tab.wait_for_selector(".tr-files >> text=hoops.replay")
            tab.click("[data-act=tr-inside]")
            tab.wait_for_selector("#teach >> text=11 of 19 are left out.")
            tab.wait_for_selector("#tr-wait >> text=The copying takes about")
            tab.click("#teach [data-v=old]")
            tab.wait_for_selector("[data-act=tr-old]")
            assert api.bot("old")["pending"] == {}, "looking changes no bot"
            tab.click("#teach [data-v=new]")
            tab.fill("#tr-name", "copycat")
            tab.click("[data-act=tr-make]")
            tab.wait_for_selector("#modal >> text=copycat is made")
            assert not any(job for job in api._jobs._jobs if "copycat" in str(job)), (
                "started by a press alone"
            )
        finally:
            browser.close()
    assert errors == []
    assert replay_page.nested([folder])[0]["replays"] == 1
