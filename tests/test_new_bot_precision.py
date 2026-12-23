"""A new bot's precision follows this PC's card; bots there are, and files of one's own, keep theirs."""

from __future__ import annotations

import subprocess
from pathlib import Path
from typing import Any

import pytest

from nitro.cli import main
from nitro.config import NitroConfig
from nitro.config.loader import load_toml
from nitro.dashboard import machine
from nitro.dashboard.api import Api
from nitro.runs import RunFolder

ROOT = Path(__file__).parents[1]
STARTER = ROOT / "configs" / "presets" / "1v1_starter.toml"
RTX_CARD = machine.rtx_card  # before conftest.py takes it away


@pytest.mark.parametrize(
    ("names", "rtx"),
    [
        ("NVIDIA GeForce RTX 3070\n", True),
        ("NVIDIA GeForce GTX 1660 Ti\n", False),
        ("NVIDIA GeForce RTX 3070\nNVIDIA GeForce GTX 1080\n", False),
        ("", False),
    ],
)
def test_only_rtx_cards_count(names: str, rtx: bool, monkeypatch: pytest.MonkeyPatch) -> None:
    def smi(*_: Any, **__: Any) -> subprocess.CompletedProcess[str]:
        return subprocess.CompletedProcess([], 0, stdout=names, stderr="")

    monkeypatch.setattr(machine, "graphics_card", lambda: True)
    monkeypatch.setattr(machine.nvidia_smi, "find", lambda: "nvidia-smi")
    monkeypatch.setattr(machine.subprocess, "run", smi)
    RTX_CARD.cache_clear()
    assert RTX_CARD() is rtx
    monkeypatch.setattr(machine, "graphics_card", lambda: False)  # PyTorch for the processor
    RTX_CARD.cache_clear()
    assert RTX_CARD() is False
    RTX_CARD.cache_clear()


def precision(runs: Path, name: str) -> str:
    return RunFolder(runs / name).load_settings().run.precision


def test_a_new_bot_uses_fp16_on_an_rtx_card_only(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    runs = tmp_path / "runs"
    api = Api(ROOT, runs)
    api.create_bot("no-card", "1v1_starter", {})
    assert main(["new", str(STARTER), "--name", "no-card-2", "--runs", str(runs)]) == 0
    monkeypatch.setattr(machine, "rtx_card", lambda: True)
    made = api.create_bot("rtx", "1v1_starter", {})
    assert any("RTX" in note for note in made["adjusted"])
    assert main(["new", str(STARTER), "--name", "rtx-2", "--runs", str(runs)]) == 0
    api.create_bot("small", "1v1_starter", {"model.policy": "256, 256", "model.value": "256, 256"})
    api.create_bot("asked", "1v1_starter", {"run.precision": "fp32"})
    own = tmp_path / "own.toml"
    own.write_text(STARTER.read_text(encoding="utf-8"), encoding="utf-8")
    assert main(["new", str(own), "--name", "own", "--runs", str(runs)]) == 0
    api.copy_bot("no-card", "copied", False)
    found = {file.parent.name: precision(runs, file.parent.name) for file in runs.glob("*/run.json")}
    assert found.pop("rtx") == found.pop("rtx-2") == "fp16"
    assert set(found) == {"no-card", "no-card-2", "small", "asked", "own", "copied"}
    assert set(found.values()) == {"fp32"}
    assert RunFolder(runs / "rtx-2").refresh_settings() is None, "its first start keeps it"
    assert precision(runs, "rtx-2") == "fp16"


def test_the_starters_themselves_work_on_every_pc() -> None:
    for file in STARTER.parent.glob("?v?_starter.toml"):
        assert load_toml(file, NitroConfig).run.precision == "fp32"
