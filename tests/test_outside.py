"""An RLBot v5 bot as an opponent in some games (`[opponents] games`, `nitro.outside`): reading its bot
folder, starting its programs as RLBot would, the settings, and the games' place beside self-play."""

from __future__ import annotations

import contextlib
import os
import signal
import sys
import time
from pathlib import Path
from typing import Any

import pytest

from nitro import _core, outside
from nitro.config.loader import ConfigError, parse_toml
from nitro.config.schema import NitroConfig


def bot_folder(tmp_path: Path, command: str = "", name: str = "Outside", hivemind: bool = False) -> Path:
    folder = tmp_path / "bot"
    folder.mkdir()
    (folder / "bot.toml").write_text(
        f'[settings]\nname = "{name}"\nagent_id = "someone/outside"\nrun_command = "bot.exe"\n'
        f"run_command_linux = {command!r}\nhivemind = {str(hivemind).lower()}\n",
        encoding="utf-8",
    )
    return folder


def test_a_bot_folder_gives_its_name_and_command(tmp_path: Path) -> None:
    folder = bot_folder(tmp_path, "./bot --fast")
    program = outside.read_bot(folder)
    assert program.name == "Outside" and program.folder == folder.resolve()
    assert program.command == ("bot.exe" if sys.platform == "win32" else "./bot --fast")
    assert not program.hivemind, "RLBot's default: one program per car"
    assert outside.read_bot(folder / "bot.toml") == program
    with pytest.raises(outside.OutsideBotError, match="no RLBot bot"):
        outside.read_bot(tmp_path / "missing")
    (tmp_path / "empty.toml").write_text("[settings]\nname = 'x'\n", encoding="utf-8")
    with pytest.raises(outside.OutsideBotError, match="nothing to start"):
        outside.read_bot(tmp_path / "empty.toml")


def test_a_program_in_the_bot_folder_is_started_by_its_full_path(tmp_path: Path) -> None:
    folder = bot_folder(tmp_path, "nitro_bot policy.nwt --fast")
    assert outside.in_folder("nitro_bot policy.nwt", folder) == "nitro_bot policy.nwt", (
        "not there: as written"
    )
    (folder / ("nitro_bot.exe" if sys.platform == "win32" else "nitro_bot")).write_text("", encoding="utf-8")
    command = outside.in_folder("nitro_bot policy.nwt --fast", folder)
    assert command.endswith(" policy.nwt --fast") and str(folder) in command
    assert outside.in_folder('"nitro_bot" policy.nwt', folder) == '"nitro_bot" policy.nwt', (
        "quoted: left alone"
    )
    assert outside.records_matches("nitro_bot.exe policy.nwt --record recordings --log match3.csv")
    assert not outside.records_matches("nitro_bot.exe policy.nwt")


def settings(text: str, tmp_path: Path) -> NitroConfig:
    return parse_toml(text, NitroConfig, file=tmp_path / "s.toml", base_dir=tmp_path)


def test_the_settings_refuse_what_cannot_work(tmp_path: Path) -> None:
    assert settings("", tmp_path).opponents.games == 0
    with pytest.raises(ConfigError, match="opposing team"):
        settings("[env]\nopponents = false\n[opponents]\ngames = 1\n", tmp_path)
    with pytest.raises(ConfigError, match="no games for the bot against itself"):
        settings("[env]\nnum_arenas = 4\n[opponents]\ngames = 4\n", tmp_path)
    with pytest.raises(ConfigError, match="several game sizes"):
        settings(
            "[env]\nteam_size = 2\nteam_sizes = [1, 2]\nobs_team_size = 2\n[opponents]\ngames = 1\n", tmp_path
        )
    config = settings('[opponents]\ngames = 2\nbot = "bots/nexto"\n', tmp_path)
    assert config.opponents.bot == (tmp_path / "bots" / "nexto").resolve()


def test_the_bots_games_sit_beside_self_plays_past_versions(tmp_path: Path) -> None:
    """From the end: the past versions' games, your bots' (or the exploiters'), then the RLBot bot's; the
    bot plays itself in the rest. Self-play and an RLBot bot work together."""
    plain = settings("[env]\nnum_arenas = 100\n[opponents]\ngames = 4\n", tmp_path)
    assert plain.opponent_arenas() == ((96, 100), (100, 100))
    both = settings(
        "[env]\nnum_arenas = 100\n[selfplay]\nenabled = true\npast_share = 0.2\n[opponents]\ngames = 4\n"
        'my_bots = ["racer", "flicker@500_000_000"]\nmy_bots_share = 0.1\n',
        tmp_path,
    )
    assert both.opponent_arenas() == ((66, 70), (70, 80))
    assert outside.outside_arenas(both) == [66, 67, 68, 69]
    with pytest.raises(ConfigError, match="exploiters"):
        settings('[exploiters]\nenabled = true\n[opponents]\nmy_bots = ["racer"]\n', tmp_path)
    with pytest.raises(ConfigError, match="not a bot name"):
        settings('[opponents]\nmy_bots = ["runs/racer"]\n', tmp_path)
    with pytest.raises(ConfigError, match="are needed"):
        settings('[env]\nnum_arenas = 8\ngroups = 4\n[opponents]\nmy_bots = ["a", "b"]\n', tmp_path)


class FakeBots:
    """Stands in for `_core.OutsideBots`: `accept` waits for every started program to have written the
    environment it was given."""

    port = 4321

    def __init__(self, count: int, folder: Path) -> None:
        self.ids = [f"nitro-outside-{k}" for k in range(count)]
        self.folder = folder
        self.closed = False

    def accept(self, timeout_s: float) -> None:
        deadline = time.monotonic() + timeout_s
        while not all((self.folder / f"{i}.txt").exists() for i in self.ids):
            if time.monotonic() > deadline:
                raise RuntimeError("1 of the outside bots did not connect within 1 s (nitro-outside-1)")
            time.sleep(0.05)

    def status(self) -> list[tuple[str, int, int, int]]:
        return [("playing", 80, 2, 10) for _ in self.ids]

    def close(self) -> None:
        self.closed = True


class Envs:
    """Records what `OutsideGames.attach` gives the games."""

    def __init__(self, attached: list[Any]) -> None:
        self.attached = attached

    def attach_outside(self, *args: Any) -> None:
        self.attached.append(args)


@pytest.mark.skipif(sys.platform == "win32", reason="the stand-in bot is a POSIX shell command")
def test_each_game_starts_its_own_bot_program_told_the_port_and_its_id(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    out = tmp_path / "seen"
    out.mkdir()
    command = f'echo "$RLBOT_SERVER_IP $RLBOT_SERVER_PORT $(pwd)" > {out}/"$RLBOT_AGENT_ID".txt; sleep 60'
    folder = bot_folder(tmp_path, command, hivemind=True)
    monkeypatch.setattr(_core, "OutsideBots", lambda count: FakeBots(count, out))
    config = settings(
        f'[env]\nnum_arenas = 8\ngroups = 2\n[opponents]\ngames = 2\nbot = "{folder}"\n', tmp_path
    )
    games = outside.OutsideGames(config)
    assert games.arenas == [6, 7]
    games.start()
    try:
        seen = sorted(p.read_text().split() for p in out.iterdir())
        assert seen == [["127.0.0.1", "4321", str(folder.resolve())]] * 2
        assert {p.stem for p in out.iterdir()} == {"nitro-outside-0", "nitro-outside-1"}

        attached: list[Any] = []
        games.attach(Envs(attached))
        assert attached == [
            (6, games.bots, [0], "Outside", 50, 120, 1),
            (7, games.bots, [1], "Outside", 50, 120, 1),
        ]
        assert games.status()[0] == "nitro-outside-0: playing, 80 ticks, 10 packets, 2 answered late"
    finally:
        processes = list(games.processes)
        games.stop()
    assert games.bots.closed and all(p.poll() is not None for p in processes), "the programs are ended"
    games.stop()  # twice is harmless


@pytest.mark.skipif(sys.platform == "win32", reason="the stand-in bot is a POSIX shell command")
def test_a_bot_that_is_not_a_hivemind_runs_one_program_per_car_with_one_thread_if_asked(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """As RLBot starts it, a 2v2 bot that is not a hivemind gets a program per car, each given its own
    car; `one_thread` tells each program's maths libraries to use one thread, unless already set."""
    out = tmp_path / "seen"
    out.mkdir()
    command = f'echo "$OMP_NUM_THREADS $MKL_NUM_THREADS" > {out}/"$RLBOT_AGENT_ID".txt; sleep 60'
    folder = bot_folder(tmp_path, command)
    monkeypatch.setattr(_core, "OutsideBots", lambda count: FakeBots(count, out))
    monkeypatch.setenv("MKL_NUM_THREADS", "3")
    monkeypatch.delenv("OMP_NUM_THREADS", raising=False)
    config = settings(
        f"[env]\nteam_size = 2\nnum_arenas = 8\ngroups = 2\n[opponents]\ngames = 2\nbot = '{folder}'\n"
        "one_thread = true\nticks_per_packet = 8\n",
        tmp_path,
    )
    games = outside.OutsideGames(config)
    assert games.bots.ids == [f"nitro-outside-{k}" for k in range(4)]
    games.start()
    try:
        assert sorted(p.read_text().split() for p in out.iterdir()) == [["1", "3"]] * 4
        attached: list[Any] = []
        games.attach(Envs(attached))
        assert attached == [
            (6, games.bots, [0, 1], "Outside", 50, 120, 8),
            (7, games.bots, [2, 3], "Outside", 50, 120, 8),
        ]
    finally:
        games.stop()


@pytest.mark.skipif(sys.platform == "win32", reason="the stand-in bot is a POSIX shell command")
def test_a_bot_that_never_connects_stops_the_run_with_what_to_check(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    folder = bot_folder(tmp_path, "exit 3")
    monkeypatch.setattr(_core, "OutsideBots", lambda count: FakeBots(count, tmp_path))
    config = settings(f'[opponents]\ngames = 1\nbot = "{folder}"\nstart_seconds = 1\n', tmp_path)
    games = outside.OutsideGames(config)
    with pytest.raises(
        outside.OutsideBotError, match=r"did not connect.*already exited.*working RLBot v5 bot"
    ):
        games.start()
    assert games.processes == []


def _running(pid: int) -> bool:
    """Whether process `pid` still runs (a zombie waiting for its parent to read it does not)."""
    try:
        state = Path(f"/proc/{pid}/stat").read_text().rsplit(")", 1)[1].split()[0]
    except (OSError, IndexError):
        return False
    return state not in ("Z", "X")


@pytest.mark.skipif(not sys.platform.startswith("linux"), reason="reads the process table in /proc")
def test_a_bot_program_that_ignores_the_polite_stop_is_ended_with_everything_it_started(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A bot that ignores SIGTERM: after the wait, the whole program (not only its shell) is ended."""
    out = tmp_path / "seen"
    out.mkdir()
    command = (
        f'echo up > {out}/"$RLBOT_AGENT_ID".txt; trap "" TERM; sleep 60 & echo $! > {out}/child.pid; wait'
    )
    folder = bot_folder(tmp_path, command, hivemind=True)
    monkeypatch.setattr(_core, "OutsideBots", lambda count: FakeBots(count, out))
    monkeypatch.setattr(outside, "STOP_SECONDS", 0.5)
    config = settings(
        f'[env]\nnum_arenas = 2\ngroups = 1\n[opponents]\ngames = 1\nbot = "{folder}"\n', tmp_path
    )
    games = outside.OutsideGames(config)
    games.start()
    deadline = time.monotonic() + 10
    while not (out / "child.pid").is_file() or not (out / "child.pid").read_text().strip():
        assert time.monotonic() < deadline, "the stand-in bot did not start"
        time.sleep(0.05)
    child = int((out / "child.pid").read_text())
    try:
        assert _running(child)
        games.stop()
        deadline = time.monotonic() + 5
        while _running(child) and time.monotonic() < deadline:
            time.sleep(0.05)
        assert not _running(child), "the bot program outlived the run"
    finally:
        with contextlib.suppress(ProcessLookupError):
            os.kill(child, signal.SIGKILL)


def test_the_core_listener_belongs_to_this_pc_only() -> None:
    bots = _core.OutsideBots(1)
    assert 0 < bots.port < 65536 and bots.ids == ["nitro-outside-0"]
    with pytest.raises(RuntimeError, match="did not connect within"):
        bots.accept(0.05)
    with pytest.raises(ValueError, match="at least one"):
        _core.OutsideBots(0)
