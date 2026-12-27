"""Training packs as starts (`nitro.training_packs`): the game's file, the list of known packs, the
moments a pack becomes, and the page. The files are made here, laid out as the game's are."""

from __future__ import annotations

import gzip
import io
import json
import math
import struct
import tarfile
import urllib.error
from pathlib import Path
from typing import Any

import pytest

from browser import open_bot
from nitro import practice, training_packs
from nitro.dashboard.api import Api
from nitro.envs import EnvPool, probe_config
from test_dashboard_reward_folders import dashboard, make_bot
from test_watch import NEEDS_MESHES

ROOT = Path(__file__).parents[1]
CODE = "A503-264C-A7EB-E282"
KICKOFF = '[[state_setters]]\nname = "kickoff"\nweight = 9\n'


def text(value: str) -> bytes:
    return struct.pack("<i", len(value) + 1) + value.encode() + b"\0"


def prop(name: str, kind: str, payload: bytes) -> bytes:
    return text(name) + text(kind) + struct.pack("<ii", len(payload), 0) + payload


def shot(ball: tuple[float, ...], yaw: int, car_z: float = 25.5) -> bytes:
    things = [
        {
            "ObjectArchetype": "Archetypes.Ball.Ball_GameEditor",
            **dict(zip(("StartLocationX", "StartLocationY", "StartLocationZ"), ball, strict=True)),
            "VelocityStartSpeed": 1000.0,
            "VelocityStartRotationP": 16384,  # straight up
            "VelocityStartRotationY": 0,
        },
        {
            "ObjectArchetype": "Archetypes.GameEditor.DynamicSpawnPointMesh",
            "LocationX": 100.0,
            "LocationY": -2000.0,
            "LocationZ": car_z,
            "RotationP": 0,
            "RotationY": yaw,
            "RotationR": 0,
        },
    ]
    return prop("TimeLimit", "FloatProperty", struct.pack("<f", 10)) + b"".join(
        text(json.dumps(thing)) for thing in things
    )


def pack_file(file: Path, *shots: bytes, code: str = CODE) -> Path:
    plain = (
        prop("Code", "StrProperty", text(code))
        + prop("TM_Name", "StrProperty", text("Easy shots"))
        + prop("Type", "ByteProperty", text("ETrainingType") + text("Training_Striker"))
        + b"".join(shots)
    )
    plain += b"\0" * (-len(plain) % 16)
    file.parent.mkdir(parents=True, exist_ok=True)
    file.write_bytes(struct.pack("<II", len(plain), 0) + plain)
    return file


@pytest.fixture
def plain_files(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> Path:
    """Files written without the game's cipher (tested below), and a Documents folder of the test's."""
    monkeypatch.setattr(training_packs, "decrypt", lambda data: data)
    monkeypatch.setattr(training_packs.replays, "documents", lambda: tmp_path / "Documents")
    return tmp_path / "Documents" / "My Games" / "Rocket League" / "TAGame" / "Training" / "1" / "Favorities"


def test_the_cipher_gives_the_standards_own_example() -> None:
    block = bytes.fromhex("8ea2b7ca516745bfeafc49904b496089")  # FIPS 197, C.3
    plain = bytes.fromhex("00112233445566778899aabbccddeeff")
    assert training_packs.decrypt(block * 3, bytes(range(32))) == plain * 3


def test_codes_as_people_type_them() -> None:
    assert training_packs.code_of(" a503 264c-a7ebe282\n") == CODE
    for wrong in ("", "A503", "A503-264C-A7EB-D28G"):
        with pytest.raises(training_packs.PackError, match="16 letters and digits"):
            training_packs.code_of(wrong)


def test_a_file_of_the_game_becomes_moments(plain_files: Path, tmp_path: Path) -> None:
    pack_file(
        plain_files / "x.Tem", shot((0, 1000, 92), 16384), shot((9000, 0, 100), 0), shot((5, 6, 700), 0, 900)
    )
    pack = training_packs.here()[0]
    assert (pack.code, pack.title, pack.kind, len(pack.shots)) == (CODE, "Easy shots", "Striker", 3)
    folder = make_bot(tmp_path, "b", KICKOFF)
    name, shots = training_packs.save(folder, pack)
    assert shots == 2 and name.endswith(f"training_pack_{CODE}.csv"), "the ball outside the field is left out"
    moments = practice.read_moments((folder.root / f"training_pack_{CODE}.csv").read_text(encoding="utf-8"))
    ground, air = (dict(zip(practice.COLUMNS[1:], values, strict=True)) for _, values in moments)
    assert (ground["cz"], ground["onGround"], ground["boost"]) == (17, 1, 100)
    assert (ground["fx"], ground["fy"], ground["uz"]) == pytest.approx((0, 1, 1), abs=1e-6), (
        "it faces their goal"
    )
    assert (ground["rx"], ground["ry"]) == pytest.approx((-1, 0), abs=1e-6)
    assert ground["bvz"] == pytest.approx(1000) and ground["bz"] == pytest.approx(93.15)
    assert (air["cz"], air["onGround"]) == (900, 0)


def test_files_that_are_no_packs_are_refused_in_words(plain_files: Path, tmp_path: Path) -> None:
    file = tmp_path / "x.Tem"
    for data in (b"", b"hello", struct.pack("<II", 1 << 20, 0) + b"\0" * 64):
        file.write_bytes(data)
        with pytest.raises(training_packs.PackError, match="is not a training pack"):
            training_packs.read(file)
    file.write_bytes(struct.pack("<II", 64, 0) + b"\0" * 64)
    with pytest.raises(training_packs.PackError, match="holds no shot"):
        training_packs.read(file)


def the_list() -> bytes:
    line = {
        "metadata": {"title": "ETrainingType", "code": CODE, "type": "Goalie"},
        "shots": [
            {
                "ball": {"position": [0, 0, 500], "linear_velocity": [0, -2000, 0]},
                "car": {"position": [0, -4000, 17], "euler_angles": [0, math.pi / 2, 0]},
            }
        ],
    }
    data = gzip.compress((json.dumps(line) + "\n").encode())
    out = io.BytesIO()
    with tarfile.open(fileobj=out, mode="w:gz") as archive:
        inside = tarfile.TarInfo("rlgym_tools-2.6.5/x/training_pack_states.jsonl.gz")
        inside.size = len(data)
        archive.addfile(inside, io.BytesIO(data))
    return out.getvalue()


def test_the_list_is_fetched_only_when_asked_for(
    plain_files: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import hashlib

    make_bot(tmp_path, "b", KICKOFF)
    api = Api(tmp_path, tmp_path / "runs")
    asked: list[str] = []

    def offline(request: Any, seconds: float) -> Any:
        asked.append(request.full_url)
        raise urllib.error.URLError("no network")

    data = the_list()
    monkeypatch.setattr(training_packs.fetch_list, "__defaults__", (offline,))
    assert api.training_pack("b", CODE) == {"ask": True, "code": CODE} and asked == []
    assert "on the internet" in api.training_pack("b", CODE, "", True)["error"] and len(asked) == 1
    monkeypatch.setattr(
        training_packs.fetch_list, "__defaults__", (lambda request, seconds: io.BytesIO(data),)
    )
    assert "did not arrive whole" in api.training_pack("b", CODE, "", True)["error"]
    monkeypatch.setattr(training_packs, "LIST_SHA256", hashlib.sha256(data).hexdigest())
    found = api.training_pack("b", CODE, "", True)
    assert (found["title"], found["kind"], found["shots"]) == ("", "Goalie", 1)
    monkeypatch.setattr(training_packs.fetch_list, "__defaults__", (offline,))
    assert api.training_pack("b", CODE)["shots"] == 1, "kept: no second download"
    assert "not in the list" in api.training_pack("b", "0" * 16)["error"]


def test_a_pack_is_added_in_the_page_and_games_begin_from_it(plain_files: Path, tmp_path: Path) -> None:
    pack_file(plain_files / "x.Tem", shot((0, 1000, 92), 16384))
    folder = make_bot(tmp_path, "b", KICKOFF)
    api = Api(ROOT, tmp_path / "runs")
    with dashboard(api) as (tab, errors, _):
        open_bot(tab, "b")
        tab.click("[data-tab=practice]")
        tab.click("#practice [data-tab=starts]")
        tab.click("[data-act=st-add]")
        tab.click("[data-act=st-pack]")
        tab.fill("#st-pack-code", "A503")
        tab.press("#st-pack-code", "Enter")
        tab.wait_for_selector("#st-pack-say >> text=16 letters and digits")
        tab.click(f"[data-stpack='{CODE}']")
        tab.wait_for_selector(".toast >> text=Easy shots added: 1 shot.")
        tab.locator("[data-start='1']").scroll_into_view_if_needed()  # out of sight it is not laid out
        card = tab.inner_text("[data-start='1']")
        assert f"Training pack {CODE}" in card and ".csv" not in card
        tab.click("#pending [data-act=apply]")
        assert f"Training pack {CODE}: added, 10% of games" in tab.inner_text(".modal")
        tab.click("[data-act=apply-go]")
        tab.wait_for_selector("#pending", state="hidden")
    assert errors == []
    pack = folder.load_settings().state_setters[1]
    assert pack.name == "snapshots" and pack.file.is_file()


@NEEDS_MESHES
def test_the_simulator_begins_at_the_shot(plain_files: Path, tmp_path: Path) -> None:
    from nitro.viewer import recording

    folder = make_bot(tmp_path, "b", KICKOFF)
    path, _ = training_packs.save(
        folder, training_packs.read(pack_file(tmp_path / "x.Tem", shot((0, 1000, 92), 16384)))
    )
    text_ = folder.settings.read_text(encoding="utf-8").replace(KICKOFF, "")
    folder.settings.write_text(
        text_ + f'\n[[state_setters]]\nname = "snapshots"\nfile = "{path}"\n', encoding="utf-8"
    )
    games = EnvPool(probe_config(folder.load_settings(), 1), pin_memory=False)
    games.start_capture(0, 1)
    frame = games.take_capture(0)
    car = frame[recording.HEAD : recording.HEAD + recording.CAR]
    assert frame[1:4] == pytest.approx([0, 1000, 93.15], abs=1)
    assert car[1:3] == pytest.approx([100, -2000], abs=1) and car[7:9] == pytest.approx([0, 1], abs=0.01)
