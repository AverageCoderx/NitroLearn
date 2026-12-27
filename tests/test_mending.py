"""What a power cut, a full disk or a program holding a file does to a bot's folder, and what a start puts
right by itself (nitro.mending, nitro.runs)."""

from __future__ import annotations

import errno
import json
import zipfile
from collections import namedtuple
from pathlib import Path
from typing import Any

import pytest
import torch

from nitro import cli, mending, runs
from nitro.config.loader import ConfigError
from nitro.config.schema import NitroConfig
from nitro.dashboard.api import Api
from nitro.runs import RunFolder, UnreadableSave, all_settings, fixed_settings

SETTINGS = '[run]\ndevice = "cpu"\ncheckpoint_minutes = 7\n[[rewards]]\nname = "goal"\nweight = 321\n'


def bot(tmp_path: Path, saves: tuple[int, ...] = (300, 700), name: str = "my-bot") -> RunFolder:
    settings = tmp_path / "bot.toml"
    settings.write_text(SETTINGS, encoding="utf-8")
    folder = RunFolder.create(tmp_path / "runs", name, settings)
    for steps in saves:
        folder.save_checkpoint(state(folder.load_settings(), steps), steps, keep=5, milestone_steps=0)
    return folder


def state(config: NitroConfig, steps: int) -> dict[str, Any]:
    # torch's own values only, as a save holds them
    saved = json.loads(json.dumps(all_settings(config)))
    return {
        "agent_steps": steps,
        "settings": fixed_settings(config),
        "all_settings": saved,
        "learner": {"w": torch.arange(4096.0)},
    }


def started_with(monkeypatch: pytest.MonkeyPatch) -> list[NitroConfig]:
    begun: list[NitroConfig] = []

    def run(config: NitroConfig, *args: object, **options: object) -> int:
        begun.append(config)
        return 0

    monkeypatch.setattr(cli, "_run", run)
    return begun


def weights(config: NitroConfig) -> list[tuple[str, float]]:
    return [(r.name, r.weight) for r in config.rewards]


@pytest.mark.parametrize("left", ["", "\0" * 90, None])
def test_an_empty_or_missing_settings_file_comes_back_from_the_newest_save(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str], left: str | None
) -> None:
    """It trained on with every setting at its default, its rewards gone, without a word."""
    folder = bot(tmp_path)
    folder.settings.unlink()
    if left is not None:
        folder.settings.write_text(left, encoding="utf-8")
    begun = started_with(monkeypatch)
    assert cli.main(["resume", "my-bot", "--runs", str(folder.root.parent)]) == 0
    assert weights(begun[0]) == [("goal", 321)] and begun[0].run.checkpoint_minutes == 7
    assert (
        "its settings and rewards were put back as they were at its save at 700 steps"
        in capsys.readouterr().out
    )
    assert weights(folder.load_settings()) == [("goal", 321)], "written back into the file too"


def test_an_empty_settings_file_never_reads_as_the_defaults(tmp_path: Path) -> None:
    folder = bot(tmp_path, saves=())
    folder.settings.write_bytes(b"")
    with pytest.raises(ConfigError, match="the settings file is empty"):
        folder.load_settings()
    assert mending.mend(folder) == [], "no save to take them from: said, not guessed"
    # A bot made from an empty file (every setting at its default) stays as it was made.
    (tmp_path / "empty.toml").write_text("", encoding="utf-8")
    assert RunFolder.create(tmp_path / "runs", "plain", tmp_path / "empty.toml").load_settings() is not None


def test_a_mistake_somebody_typed_is_never_put_back(tmp_path: Path) -> None:
    folder = bot(tmp_path)
    folder.settings.write_text(SETTINGS + "[run\n", encoding="utf-8")
    assert mending.mend(folder) == []
    assert folder.settings.read_text(encoding="utf-8") == SETTINGS + "[run\n"


@pytest.mark.parametrize("left", [b"", b"\0" * 40, b'{"settings_dir": "/ho', b"\xff\xfe\xad", b"[]", None])
def test_a_damaged_or_missing_run_json_is_written_anew(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, left: bytes | None
) -> None:
    folder = bot(tmp_path)
    folder.info.unlink()
    if left is not None:
        folder.info.write_bytes(left)
    begun = started_with(monkeypatch)
    assert cli.main(["resume", "my-bot", "--runs", str(folder.root.parent)]) == 0
    assert weights(begun[0]) == [("goal", 321)]
    kept = [p.read_bytes() for p in folder.root.glob("run-damaged-*.json")]
    assert kept == ([left] if left else [])


def test_a_bot_without_its_run_json_is_in_the_list_again(tmp_path: Path) -> None:
    folder = bot(tmp_path)
    folder.info.unlink()
    (tmp_path / "runs" / "notes").mkdir()  # no bot: left alone
    api = Api(tmp_path, tmp_path / "runs")
    assert api.find_lost_bots() == ["my-bot"] and api.find_lost_bots() == []
    assert folder.info.is_file() and not (tmp_path / "runs" / "notes" / "run.json").exists()


def test_a_bot_cut_short_while_it_was_made_leaves_its_name_free(tmp_path: Path) -> None:
    folder = bot(tmp_path, saves=())
    folder.info.unlink()  # written last
    again = bot(tmp_path, saves=())
    assert again.info.is_file() and again.load_settings() is not None
    with pytest.raises(FileExistsError):
        bot(tmp_path, saves=())
    folder.info.unlink()
    (folder.root / "mine.txt").write_text("a user's file", encoding="utf-8")
    with pytest.raises(FileExistsError):
        bot(tmp_path, saves=())


# ---------- a full disk ----------
def fill(monkeypatch: pytest.MonkeyPatch, folder: RunFolder, room: int) -> None:
    """The disk has room for `room` saves."""
    real = runs.os.fsync
    usage = namedtuple("usage", "total used free")

    def fsync(handle: int) -> None:
        if len(list(folder.checkpoints.iterdir())) > room:
            raise OSError(errno.ENOSPC, "No space left on device")
        real(handle)

    monkeypatch.setattr(runs.os, "fsync", fsync)
    monkeypatch.setattr(runs.shutil, "disk_usage", lambda path: usage(0, 0, 0))


def steps_of(folder: RunFolder) -> list[int]:
    return [int(p.name) for p in folder.complete_checkpoints()]


def test_a_full_disk_takes_the_old_saves_the_new_one_replaces_first(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    folder = bot(tmp_path, saves=(100, 200, 300))
    config = folder.load_settings()
    fill(monkeypatch, folder, room=3)
    folder.save_checkpoint(state(config, 400), 400, keep=3, milestone_steps=0)
    assert steps_of(folder) == [200, 300, 400]
    with pytest.raises(OSError):  # nothing to spare: the save fails as before
        folder.save_checkpoint(state(config, 500), 500, keep=5, milestone_steps=0)
    assert steps_of(folder) == [200, 300, 400] and not list(folder.checkpoints.glob("*.partial"))


@pytest.mark.parametrize(
    ("saves", "keep", "milestones", "spoil"),
    [
        ((100,), 1, 0, "nothing"),  # the only save
        ((100, 1100), 1, 1000, "nothing"),  # milestones
        ((100, 200), 1, 0, "kept"),  # one the user keeps, and the newest
        ((100, 200), 2, 0, "newest"),  # the newest is damaged: the one before is the last that reads
        ((100, 200), 2, 0, "one byte"),  # the same, with only its networks spoilt
        ((100, 200, 300), 2, 0, "small"),  # deleting it would still not make the room
    ],
)
def test_a_full_disk_never_costs_a_save_that_must_stay(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    saves: tuple[int, ...],
    keep: int,
    milestones: int,
    spoil: str,
) -> None:
    folder = bot(tmp_path, saves)
    config, before = folder.load_settings(), folder.complete_checkpoints()
    if spoil == "kept":
        (before[0] / "kept").write_text("", encoding="utf-8")
    if spoil == "newest":
        (before[-1] / "state.pt").write_bytes((before[-1] / "state.pt").read_bytes()[:200])
    if spoil == "one byte":
        file = before[-1] / "state.pt"
        with zipfile.ZipFile(file) as archive:
            tensor = next(i for i in archive.infolist() if "/data/" in i.filename)
        data = bytearray(file.read_bytes())
        data[tensor.header_offset + tensor.compress_size + 40] ^= 0xFF
        file.write_bytes(data)
    if spoil == "small":
        (before[-1] / "ballast").write_bytes(b"x" * 10**6)
    fill(monkeypatch, folder, room=len(saves))
    with pytest.raises(OSError):
        folder.save_checkpoint(state(config, 2100), 2100, keep=keep, milestone_steps=milestones)
    assert steps_of(folder) == list(saves)


# ---------- a save another program holds ----------
def test_training_waits_for_a_held_save_and_never_goes_on_from_an_older_one(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    folder = bot(tmp_path)
    real, tries = RunFolder._load, []

    def held(self: RunFolder, path: Path) -> dict[str, Any]:
        if path.name.endswith("700") and (tries.append(1) or len(tries) <= free_after):
            raise PermissionError(errno.EACCES, "used by another process", str(path))
        return real(self, path)

    monkeypatch.setattr(RunFolder, "_load", held)
    free_after = 2
    found = folder.load_latest(training=True)
    assert found is not None and found["agent_steps"] == 700
    monkeypatch.setattr(runs, "_HELD_SECONDS", 0.0)
    free_after = 10**9
    with pytest.raises(UnreadableSave) as told:
        folder.load_latest(training=True)
    assert told.value.locked and "Close programs that may use" in str(told.value)
    assert "beginning" not in str(told.value), "nothing is damaged: never advise to move the saves"
    said: list[str] = []
    looked = folder.load_latest(said.append)  # only looking: the one before will do
    assert looked is not None and looked["agent_steps"] == 300
