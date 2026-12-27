"""Recording a game against an RLBot v5 bot (`nitro watch --vs-bot`): its own program plays Orange."""

from __future__ import annotations

import shutil
from pathlib import Path

import pytest

from nitro.cli import main
from nitro.export import export_run
from nitro.runs import RunFolder
from nitro.viewer import recording
from test_dashboard_watch import NEEDS_MESHES, playing_bot
from test_opponents import BUILT, PROGRAM


@NEEDS_MESHES
@pytest.mark.skipif(BUILT is None, reason="no nitro_bot program (cargo build --release -p nitro_bot)")
def test_an_rlbot_bot_drives_orange_in_a_recorded_game(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    folder: RunFolder = playing_bot(tmp_path, 500)
    bot = tmp_path / "bots" / "Racer"
    export_run(folder, bot, name="Racer", build=False)
    assert BUILT is not None
    shutil.copy2(BUILT, bot / PROGRAM)
    asked = ["watch", folder.root.name, "--runs", str(folder.root.parent), "--no-open", "--seconds", "3"]
    assert main([*asked, "--kickoffs", "--vs-bot", str(bot)]) == 0, capsys.readouterr().err
    data = recording.load(folder.root / "watch.nlrec")
    assert data["names"] == [folder.root.name, "Racer"]
    assert "Racer (an outside RLBot bot) Orange" in data["subtitle"]
    assert main([*asked, "--vs-bot", str(tmp_path / "none")]) == 1
    assert "no RLBot bot at" in capsys.readouterr().err
